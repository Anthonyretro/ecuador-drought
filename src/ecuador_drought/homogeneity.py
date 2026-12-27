"""Run the archived monthly homogenization and apply the recorded curation."""

import os
import subprocess
from pathlib import Path
from shutil import copyfile
from tempfile import mkdtemp

import pandas as pd

from .observations import read_monthly_checkpoint


DATASET_NAMES = {
    "rain_spi": "precipitacion_spi",
    "rain_spei": "precipitacion_spei_hargreaves",
    "mean_temperature": "temperatura_media_spei_hargreaves",
    "max_temperature": "temperatura_maxima_spei_hargreaves",
    "min_temperature": "temperatura_minima_spei_hargreaves",
}


def homogenize(monthly_path, metadata_path, output, name):
    """Impute and homogenize one monthly matrix in an isolated directory."""
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="run-", dir=output))
    rscript = os.environ.get("ECUADOR_DROUGHT_RSCRIPT", "Rscript")
    code = run_dir / "homogenize.R"
    copyfile(Path(__file__).with_name(code.name), code)
    report = run_dir / "homogenization.log"
    with report.open("w", encoding="utf-8") as log:
        try:
            subprocess.run(
                [rscript, "--vanilla", str(code.resolve()), str(monthly_path.resolve()), str(metadata_path.resolve()),
                 str(run_dir.resolve()), name],
                stdout=log, stderr=subprocess.STDOUT, check=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Homogenization failed for {name}. See {report}.") from error
    return read_monthly_checkpoint(run_dir / "homogenized.parquet"), run_dir


def curate(monthly, name, context_path):
    """Restore archived observations when the recorded review called for it."""
    context = pd.read_csv(context_path, usecols=[
        "conjunto", "codigo", "fecha", "observado", "recomendacion_preliminar",
    ])
    context = context.loc[context["conjunto"].eq(DATASET_NAMES[name])].copy()
    context["fecha"] = pd.to_datetime(context["fecha"]).dt.to_period("M").dt.to_timestamp()
    context["observado"] = pd.to_numeric(context["observado"], errors="coerce")
    result = monthly.copy()
    actions = []
    for row in context.itertuples(index=False):
        rec = str(row.recomendacion_preliminar).strip().lower()
        station, month, observed = row.codigo, row.fecha, row.observado
        if station not in monthly or month not in monthly.index:
            status = "outside_matrix"
        elif rec.startswith("aceptar"):
            status = "kept_homogenized"
        elif pd.isna(observed):
            status = "original_missing"
        else:
            result.at[month, station] = observed
            status = "restored_with_evidence" if "no eliminar" in rec else "restored_as_precaution"
        actions.append({"station": station, "month": month, "action": status})
    return result, pd.DataFrame(actions, columns=["station", "month", "action"])
