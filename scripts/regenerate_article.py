"""Run the article notebooks from a terminal, each one in a new kernel."""

import argparse
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
from jupyter_client import KernelManager
from nbclient import NotebookClient


ROOT = Path(__file__).resolve().parents[1]
FIGURES = "notebooks/99_article_figures_tables.ipynb"
OVERLAP = "notebooks/09_observed_fraction_analysis.ipynb"
NUMBERS = ["notebooks/98_article_numbers.ipynb", "notebooks/10_observed_months_reference.ipynb"]


def prepare_kernel(folder):
    """Set the package path, the threads of each library and a temporary folder for the new kernels."""
    # Windows cannot write some characters of the captions to a file without this line.
    sys.stdout.reconfigure(encoding="utf-8")
    # The kernel finds the package in src, so the script also works without installing it.
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")]))
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[setting] = "2"
    # pandas uses numexpr when it is installed, and numexpr returned wrong values with several threads.
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["JUPYTER_RUNTIME_DIR"] = os.environ["MPLCONFIGDIR"] = str(folder)


def run(path, folder=ROOT):
    """Execute one notebook from a folder without changing its file and print what its cells print."""
    started = time.perf_counter()
    notebook = nbformat.read(ROOT / path, as_version=4)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv[0] = sys.executable
    client = NotebookClient(notebook, km=manager, timeout=420, resources={"metadata": {"path": str(folder)}})
    client.execute(cleanup_kc=True)
    for cell in notebook.cells:
        for output in cell.get("outputs", []):
            if output["output_type"] == "stream":
                print(output["text"], end="")
    print(f"{Path(path).name}: {time.perf_counter() - started:.0f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--with-overlap-analysis", action="store_true",
                        help="run notebook 09 first; it needs the stored forecasts and the prepared series")
    choice.add_argument("--numbers-only", action="store_true",
                        help="run notebooks 98 and 10 instead of the figures; they need the stored forecasts")
    options = parser.parse_args()
    plan = NUMBERS if options.numbers_only else [OVERLAP, FIGURES] if options.with_overlap_analysis else [FIGURES]

    with TemporaryDirectory(prefix="article-kernel-", ignore_cleanup_errors=True) as temporary:
        prepare_kernel(temporary)
        for path in plan:
            run(path)


if __name__ == "__main__":
    main()
