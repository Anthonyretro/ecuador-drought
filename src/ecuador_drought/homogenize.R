# Fill and homogenize one monthly station matrix using the archived protocol.
# Arguments are the monthly parquet, station metadata, run directory and variable.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop("Expected monthly parquet, station metadata, output directory and variable.")
}
input_path <- normalizePath(args[1], mustWork = TRUE)
metadata_path <- normalizePath(args[2], mustWork = TRUE)
run_dir <- normalizePath(args[3], mustWork = TRUE)
variable <- args[4]
lib <- Sys.getenv("ECUADOR_DROUGHT_R_LIB")
if (nzchar(lib)) .libPaths(c(lib, .libPaths()))
for (package in c("arrow", "missForest", "climatol")) {
  if (!requireNamespace(package, quietly = TRUE)) stop("Missing R package: ", package)
}

is_rain <- startsWith(variable, "rain_")
climate_code <- switch(variable,
  rain_spi = "pcpspi", rain_spei = "pcpspei", mean_temperature = "tavg",
  max_temperature = "tmax", min_temperature = "tmin",
  stop("Unknown monthly variable: ", variable)
)

monthly <- as.data.frame(arrow::read_parquet(input_path), check.names = FALSE)
# Monthly labels are calendar dates stored at midnight. Extract them without a local-time conversion.
months <- as.Date(monthly$month, tz = "UTC")
if (!length(months) || anyNA(months)) stop("The monthly calendar is missing or invalid.")
start_year <- as.integer(format(min(months), "%Y"))
end_year <- as.integer(format(max(months), "%Y"))
expected <- seq(as.Date(paste0(start_year, "-01-01")),
                as.Date(paste0(end_year, "-12-01")), by = "month")
if (!identical(months, expected)) {
  stop("The input must contain consecutive month starts for complete calendar years.")
}
stations <- setdiff(names(monthly), "month")
source <- read.csv(metadata_path, stringsAsFactors = FALSE, check.names = FALSE)
coords <- c("longitud", "latitud", "altitud")
for (coord in coords) source[[coord]] <- suppressWarnings(as.numeric(source[[coord]]))

metadata <- do.call(rbind, lapply(stations, function(name) {
  rows <- source[source$codigo == name, , drop = FALSE]
  if (!nrow(rows)) return(NULL)
  name_options <- rows$punto_obs[!is.na(rows$punto_obs) & nzchar(rows$punto_obs)]
  title <- if (length(name_options)) name_options[1] else name
  data.frame(
    X = mean(rows$longitud, na.rm = TRUE), Y = mean(rows$latitud, na.rm = TRUE),
    Z = mean(rows$altitud, na.rm = TRUE), Code = name,
    Name = gsub("[^A-Za-z0-9_]+", "_", title), stringsAsFactors = FALSE
  )
}))
valid <- is.finite(metadata$X) & is.finite(metadata$Y) & is.finite(metadata$Z)
metadata <- metadata[valid, , drop = FALSE]
values <- as.matrix(monthly[, metadata$Code, drop = FALSE])
storage.mode(values) <- "double"
available <- colSums(!is.na(values)) > 0
values <- values[, available, drop = FALSE]
metadata <- metadata[available, , drop = FALSE]
if (!ncol(values)) stop("No stations with usable coordinates and data.")
message(variable, ": ", ncol(values), " stations retained, ", length(stations) - ncol(values), " excluded.")

fill_rain <- function(values) {
  if (!anyNA(values)) return(values)
  values[values < 0] <- NA_real_
  filled <- missForest::missForest(
    xmis = as.data.frame(log1p(values), check.names = FALSE),
    maxiter = 6, ntree = 200, verbose = FALSE
  )$ximp
  result <- expm1(as.matrix(filled))
  result[result < 0] <- 0
  colnames(result) <- colnames(values)
  result
}

fill_temperature <- function(values) {
  if (!anyNA(values)) return(values)
  result <- values
  means <- colMeans(values, na.rm = TRUE)
  scales <- apply(values, 2, stats::sd, na.rm = TRUE)
  scales[!is.finite(scales) | scales == 0] <- 1
  scaled <- sweep(sweep(values, 2, means, "-"), 2, scales, "/")
  cells <- which(is.na(values), arr.ind = TRUE)
  for (i in seq_len(nrow(cells))) {
    row <- cells[i, 1]
    col <- cells[i, 2]
    candidates <- which(!is.na(result[, col]) & seq_len(nrow(values)) != row)
    other <- setdiff(seq_len(ncol(values)), col)
    distances <- rep(Inf, length(candidates))
    for (j in seq_along(candidates)) {
      a <- scaled[row, other]
      b <- scaled[candidates[j], other]
      valid <- is.finite(a) & is.finite(b)
      if (sum(valid) >= 3) distances[j] <- sqrt(mean((a[valid] - b[valid])^2))
    }
    n_neighbours <- min(5L, sum(is.finite(distances)))
    if (n_neighbours) {
      donors <- candidates[order(distances)][seq_len(n_neighbours)]
      result[row, col] <- mean(result[donors, col], na.rm = TRUE)
    } else {
      result[row, col] <- means[col]
    }
  }
  result
}

impute <- if (is_rain) fill_rain else fill_temperature
validation <- list()
observed <- which(!is.na(values))
for (repetition in 1:3) {
  # Reproduce the original seed sequence, including the state consumed before the final fit.
  set.seed(20260513 + repetition)
  mask <- sample(observed, max(1, floor(length(observed) * 0.10)))
  masked <- values
  masked[mask] <- NA_real_
  measured <- system.time(estimate <- impute(masked)[mask])
  error <- estimate - values[mask]
  validation[[repetition]] <- data.frame(
    repetition = repetition, withheld = length(mask), mae = mean(abs(error)),
    rmse = sqrt(mean(error^2)), bias = mean(error),
    correlation = stats::cor(values[mask], estimate), seconds = unname(measured["elapsed"])
  )
  message(variable, ": validation ", repetition, " took ", unname(measured["elapsed"]), " s")
}
write.csv(do.call(rbind, validation), file.path(run_dir, "imputation_validation.csv"), row.names = FALSE)
filled <- impute(values)
if (anyNA(filled)) stop("The imputed series still contain gaps.")
arrow::write_parquet(data.frame(month = months, filled, check.names = FALSE), file.path(run_dir, "imputed.parquet"))

setwd(run_dir)
stem <- paste0(climate_code, "_", start_year, "-", end_year)
write(as.vector(filled), file = paste0(stem, ".dat"), ncolumns = 12)
write.table(metadata, file = paste0(stem, ".est"), row.names = FALSE, col.names = FALSE, quote = FALSE)
options <- list(
  varcli = climate_code, anyi = start_year, anyf = end_year, std = if (is_rain) 2 else 3,
  dz.max = if (is_rain) c(6, 8) else c(5, 7), inht = if (is_rain) c(35, 30) else 25,
  maxite = 150, ndec = if (is_rain) 1 else 2, annual = if (is_rain) "sum" else "mean",
  graphics = TRUE, verb = FALSE, logf = TRUE, na.strings = "NA",
  uni = if (is_rain) "mm" else "grados C"
)
if (is_rain) options$vmin <- 0
rda <- paste0(stem, ".rda")
allowed <- names(formals(climatol::homogen))
if (file.exists(rda)) stop("Use an empty working directory for a fresh homogenization.")
tryCatch(do.call(climatol::homogen, options[names(options) %in% allowed]), error = function(error) {
  if (!file.exists(rda)) stop(error)
  message("Climatol reported an error after saving the homogenized series: ", conditionMessage(error))
})

series <- paste0(stem, "_series.csv")
exported <- tryCatch({
  climatol::dahstat(climate_code, start_year, end_year, stat = "series")
  file.exists(series)
}, error = function(error) FALSE)
if (exported) {
  table <- read.csv(series, stringsAsFactors = FALSE, check.names = FALSE)
  saved <- intersect(colnames(filled), names(table))
  adjusted <- as.matrix(table[, saved, drop = FALSE])
} else {
  objects <- new.env(parent = emptyenv())
  load(rda, envir = objects)
  columns <- match(colnames(filled), as.character(objects$est.c$Code))
  saved <- colnames(filled)[!is.na(columns)]
  adjusted <- as.matrix(objects$dah[, columns[!is.na(columns)], drop = FALSE])
  colnames(adjusted) <- saved
}
if (nrow(adjusted) != length(months) || !length(saved)) stop("Climatol returned invalid coverage.")
arrow::write_parquet(data.frame(month = months, adjusted, check.names = FALSE), "homogenized.parquet")
message(variable, ": ", length(saved), " homogenized station series.")
