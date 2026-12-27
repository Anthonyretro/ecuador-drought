"""Run notebooks 00 to 03 and a short forecast on the synthetic example. The results have no scientific value."""

import json
import os
from tempfile import TemporaryDirectory

from regenerate_article import ROOT, prepare_kernel, run


EXAMPLE = ROOT / "examples/synthetic"
PLAN = [
    "notebooks/00_check_inputs.ipynb",
    "notebooks/01_prepare_observations.ipynb",
    "notebooks/02_indices_and_regions.ipynb",
    "notebooks/03_forecast_inputs.ipynb",
    "examples/synthetic/short_forecast.ipynb",
]
SETTINGS = {
    "ECUADOR_DROUGHT_INPUT_ROUTE": "corrected_curated_checkpoint",
    "ECUADOR_DROUGHT_INDEX_SOURCE": "recomputed",
    "ECUADOR_DROUGHT_REGION_SOURCE": "recomputed",
}


def main():
    # Study folders set in this shell must not reach the example.
    for name in [name for name in os.environ if name.startswith("ECUADOR_DROUGHT_")]:
        del os.environ[name]
    os.environ.update(SETTINGS)
    notice = json.loads((EXAMPLE / "data/input_manifest.json").read_text(encoding="utf-8"))["notice"]
    print(notice)
    with TemporaryDirectory(prefix="example-kernel-", ignore_cleanup_errors=True) as temporary:
        prepare_kernel(temporary)
        for path in PLAN:
            run(path, folder=EXAMPLE)
    print("Results: examples/synthetic/outputs/corrected")
    print(notice)


if __name__ == "__main__":
    main()
