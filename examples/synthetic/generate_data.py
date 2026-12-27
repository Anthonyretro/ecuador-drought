"""Write the synthetic monthly data used by the example, or check the stored copy with --check.

The stations do not exist. Every value is drawn from the distributions defined below with a fixed seed,
so this script reads no observation. The results of the example have no scientific value.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy import stats

FOLDER = Path(__file__).resolve().parent
sys.path.insert(0, str(FOLDER.parents[1] / "src"))

from ecuador_drought.drought_indices import compute_station_indices
from ecuador_drought.observations import reference_evapotranspiration
from ecuador_drought.regionalization import rebuild_membership
from ecuador_drought.workspace import read_study


NOTICE = (
    "Synthetic data. The stations do not exist. The results have no scientific value "
    "and do not reproduce the article."
)
SEED = 2026
MONTHS = pd.date_range("1985-01-01", "2015-12-01", freq="MS", name="month")

# Three invented zones give the regionalization a pattern to find. All values are round choices.
ZONES = pd.DataFrame({
    "longitude": [-80.0, -78.5, -77.0],
    "elevation": [100, 2500, 400],
    "monthly_rain": [100, 80, 120],
    "seasonal_share": [0.8, 0.5, 0.2],
    "wettest_month": [3, 4, 6],
})
STATIONS_PER_ZONE = 6

# Round values that describe a whole network, never one station.
GAMMA_SHAPE = 2.0
DRY_MONTH_SCALE = 20.0
RAIN_MEMORY = 0.2
RAIN_SHARES = (0.15, 0.40, 0.45)
SEA_LEVEL_TEMPERATURE = 26.0
COOLING_PER_KM = 5.5
TEMPERATURE_SEASON = 0.8
TEMPERATURE_SPREAD = 0.5
TEMPERATURE_MEMORY = 0.6
TEMPERATURE_SHARES = (0.40, 0.20, 0.40)
DAILY_RANGE = 10.0
DAILY_RANGE_SPREAD = 1.0


def autoregressive(rng, memory, columns):
    """Draw standard normal series that keep a fraction of the previous month."""
    noise = rng.standard_normal((len(MONTHS), columns))
    series = noise.copy()
    for step in range(1, len(MONTHS)):
        series[step] = memory * series[step - 1] + np.sqrt(1 - memory**2) * noise[step]
    return series


def station_field(rng, memory, shares, zone):
    """Add a part common to all stations, a part common to each zone and a part of each station."""
    common, regional, local = np.sqrt(shares)
    return (
        common * autoregressive(rng, memory, 1)
        + regional * autoregressive(rng, memory, len(ZONES))[:, zone]
        + local * autoregressive(rng, memory, len(zone))
    )


def make_stations():
    """Place the stations of each zone on a regular grid of invented coordinates."""
    rows = []
    for zone, values in ZONES.iterrows():
        for place in range(STATIONS_PER_ZONE):
            rows.append({
                "codigo": f"SYN{len(rows) + 1:03d}", "punto_obs": f"Synthetic station {len(rows) + 1}",
                "latitud": -0.5 - (place // 2), "longitud": values["longitude"] + 0.25 * (-1) ** place,
                "altitud": int(values["elevation"]) + 50 * (place % 3), "tipo_estacion": "Synthetic", "zone": zone,
            })
    return pd.DataFrame(rows)


def make_rain(rng, stations):
    """Draw gamma rainfall with an annual cycle and more dry months where little rain is expected."""
    zone = stations["zone"].to_numpy()
    chosen = ZONES.loc[zone]
    month = MONTHS.month.to_numpy()[:, None]
    cycle = 1 + chosen["seasonal_share"].to_numpy() * np.cos(2 * np.pi * (month - chosen["wettest_month"].to_numpy()) / 12)
    expected = chosen["monthly_rain"].to_numpy() * cycle
    dry = np.exp(-expected / DRY_MONTH_SCALE)
    probability = stats.norm.cdf(station_field(rng, RAIN_MEMORY, RAIN_SHARES, zone))
    wet = np.clip((probability - dry) / (1 - dry), 0, 1)
    rain = stats.gamma.ppf(wet, GAMMA_SHAPE, scale=expected / (1 - dry) / GAMMA_SHAPE)
    return pd.DataFrame(rain.round(1), index=MONTHS, columns=stations["codigo"].to_list())


def make_temperature(rng, stations):
    """Draw the mean temperature and the daily range, then derive the two extremes."""
    zone = stations["zone"].to_numpy()
    level = SEA_LEVEL_TEMPERATURE - COOLING_PER_KM * stations["altitud"].to_numpy() / 1000
    season = TEMPERATURE_SEASON * np.cos(2 * np.pi * (MONTHS.month.to_numpy()[:, None] - 3) / 12)
    mean = level + season + TEMPERATURE_SPREAD * station_field(rng, TEMPERATURE_MEMORY, TEMPERATURE_SHARES, zone)
    span = DAILY_RANGE + DAILY_RANGE_SPREAD * station_field(rng, TEMPERATURE_MEMORY, TEMPERATURE_SHARES, zone)
    names = stations["codigo"].to_list()
    return {
        "mean_temperature": pd.DataFrame(mean.round(1), index=MONTHS, columns=names),
        "max_temperature": pd.DataFrame((mean + span / 2).round(1), index=MONTHS, columns=names),
        "min_temperature": pd.DataFrame((mean - span / 2).round(1), index=MONTHS, columns=names),
    }


def make_climate(rng):
    """Draw stand-ins for the climate indices. They are independent of the synthetic rainfall."""
    pacific = autoregressive(rng, 0.95, 1)[:, 0]
    noise = autoregressive(rng, 0.5, 4)
    others = autoregressive(rng, 0.9, 3)
    table = pd.DataFrame({
        "fecha": MONTHS, "oni": 0.9 * pacific, "nino12_ersstv5": 0.9 * pacific + 0.5 * noise[:, 0],
        "nino34_ersstv5": 0.9 * pacific + 0.2 * noise[:, 1], "soi": -noise[:, 2] - pacific,
        "mei_v2": pacific + 0.2 * noise[:, 3], "pdo": others[:, 0], "dmi": 0.3 * others[:, 1], "tna": 0.4 * others[:, 2],
    })
    return table.round(2)


def make_membership(matrices, metadata_path, config):
    """Group the stations with the functions of the study."""
    rain = matrices["rain_spei"]
    eto = reference_evapotranspiration(
        rain, matrices["mean_temperature"], matrices["max_temperature"], matrices["min_temperature"], metadata_path,
    )
    scales = config["features"]["index_scales"]
    values = [
        compute_station_indices(table, name, scales, config["indices"])[0]
        for name, table in (("SPI", matrices["rain_spi"]), ("SPEI", rain - eto))
    ]
    return rebuild_membership(matrices, pd.concat(values, ignore_index=True), metadata_path, config)["membership"]


def write_tables(data):
    """Draw every table, write it to a folder and return the layout and checksum of each file."""
    rng = np.random.default_rng(SEED)
    stations = make_stations()
    # The evapotranspiration network is smaller, as in the study: every second station also has temperature.
    thermal = stations.iloc[::2].reset_index(drop=True)
    rain = make_rain(rng, stations)
    matrices = {"rain_spi": rain, "rain_spei": rain[thermal["codigo"]], **make_temperature(rng, thermal)}
    climate = make_climate(rng)

    inputs = {}

    def save(key, name, table, units):
        path = data / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".csv":
            table.to_csv(path, index=False, lineterminator="\n")
        else:
            table.to_parquet(path, index=False)
        inputs[key] = {
            "path": name, "format": path.suffix[1:], "source": NOTICE, "units": units, "rows": len(table),
            "columns": list(table.columns), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        return path

    for name, table in matrices.items():
        units = "mm/month" if name.startswith("rain") else "Degrees Celsius"
        save(f"corrected_curated_{name}", f"corrected/curated_{name}.parquet", table.reset_index(), units)
    save("climate_indices", "indices/climate_indices.parquet", climate, "Index units")
    metadata = save("station_metadata", "observations/station_metadata.csv", stations.drop(columns="zone"), "Degrees and meters")
    membership = make_membership(matrices, metadata, read_study(FOLDER))
    save("corrected_station_regions", "corrected/station_regions.parquet", membership, "Degrees and meters")
    return inputs


def write_example():
    """Write the data folder and the manifest that lists it."""
    inputs = write_tables(FOLDER / "data")
    monthly = [key for key in inputs if key.startswith("corrected_curated_")]
    manifest = {
        "notice": NOTICE, "license": "CC BY 4.0", "seed": SEED,
        "routes": {
            "corrected_curated_checkpoint": [*monthly, "station_metadata"],
            "corrected_regional_context": ["corrected_station_regions", "climate_indices"],
        },
        "inputs": inputs,
    }
    path = FOLDER / "data/input_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(inputs)} files written to examples/synthetic/data.")


def check_example():
    """Draw the data again in a temporary folder and compare the values with the stored files."""
    with TemporaryDirectory() as temporary:
        for entry in write_tables(Path(temporary)).values():
            read = pd.read_csv if entry["format"] == "csv" else pd.read_parquet
            pd.testing.assert_frame_equal(read(FOLDER / "data" / entry["path"]), read(Path(temporary) / entry["path"]), rtol=1e-4)
            print(f"{entry['path']}: same values")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="compare the stored files with a new draw")
    if parser.parse_args().check:
        check_example()
    else:
        write_example()
    print(NOTICE)
