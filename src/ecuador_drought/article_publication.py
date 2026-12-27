"""Draw the article figures and write the supplementary tables from the published results."""

import io
import json
import tomllib
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from .article_figures import ARTICLE_FIGURES, network_figure, open_country_map
from .checkpoints import file_digest
from .figure_style import CVD_MATRICES, publication_style, read_figure_profile, simulate_srgb
from .graphical_abstract import (
    HEIGHT as ABSTRACT_HEIGHT_MM, WIDTH as ABSTRACT_WIDTH_MM, abstract_panels, abstract_style,
    graphical_abstract_figure, resolve_font,
)
from .inputs import input_path
from .overlap_figures import framework_figure, observed_fraction_figure, skill_budget_figure
from .relief import read_relief
from .results import read_result, results_index
from .supplement_figures import SUPPLEMENT_FIGURES
from .supplement_tables import export_tables
from .workspace import article_output


PRODUCER = "notebooks/99_article_figures_tables.ipynb"
REGISTER = "config/article_figures.csv"
RENDER = ARTICLE_FIGURES | SUPPLEMENT_FIGURES | {
    "framework": framework_figure, "budget": skill_budget_figure,
    "observed_fraction": observed_fraction_figure, "abstract": graphical_abstract_figure,
}
CONTROLS = "analysis/corrected_values.csv"
DECOMPOSITION = "analysis/skill_decomposition.csv"
ABLATION = "analysis/ablation_inference.csv"
OVERLAP = {"contrasts": "observed_fraction/contrasts.csv", "curve": "observed_fraction/memory_curve.csv"}
MAPPED_FIGURES = ("fig01", "fig08", "figs01")


def read_register(root):
    """Read the figure list and check its numbering: Fig. 1 to 9, Fig. S1 to S17 and the graphical abstract."""
    register = pd.read_csv(root / REGISTER, keep_default_na=False)
    expected = {
        "main": [f"Fig. {number}" for number in range(1, 10)],
        "supplement": [f"Fig. S{number}" for number in range(1, 18)],
        "graphical_abstract": ["Graphical abstract"],
    }
    labels = {place: rows["label"].tolist() for place, rows in register.groupby("placement")}
    abstract = register.loc[register["placement"].eq("graphical_abstract"), "width_mm"].tolist()
    if labels != expected or register["file"].duplicated().any() or abstract != [ABSTRACT_WIDTH_MM]:
        raise ValueError(f"The figure list {REGISTER} does not follow the numbering of the article.")
    return register


def published_panels(root, register):
    """Load the tables behind each figure and list the published files they come from."""
    controls = read_result(root, CONTROLS)
    if len(controls) != 13 or controls["quantity"].duplicated().any() or not controls["matches"].eq(True).all():
        raise ValueError("The published results must include the 13 verified control quantities.")

    files = list(results_index(root))
    panels, sources = {}, {}
    for key in register["panel"]:
        names = [name for name in files if name.startswith(f"figure_data/{key}_")]
        if names:
            panels[key] = {Path(name).stem.split("_", 1)[1]: read_result(root, name) for name in names}
            sources[key] = names

    # The skill budget compares seven forecasts in each window regime.
    budget = read_result(root, DECOMPOSITION)
    if budget.duplicated(["regime", "model"]).any() or not budget.groupby("regime").size().eq(7).all():
        raise ValueError("The skill budget needs the seven forecasts of each window regime.")
    panels["budget"], sources["budget"] = {"decomposition": budget}, [DECOMPOSITION]

    # The study design fixes this example window. No result plays a role in its choice.
    windows = panels["fig02"]["windows"]
    example = windows.query("scale == 6 and lead == 3")
    if len(example) != 1 or example["observed_fraction"].iat[0] != 0.5:
        raise ValueError("The example window must belong to the study design.")
    panels["framework"], sources["framework"] = {"window": example}, ["figure_data/fig02_windows.csv"]

    contrasts, curve = (read_result(root, name) for name in OVERLAP.values())
    contrasts = contrasts.query("family == 'main' and block_months == 12")
    if (len(contrasts) != 12 or contrasts.duplicated(["period", "level"]).any()
            or len(curve) != 72 or curve.duplicated(["index", "scale", "lead"]).any()):
        raise ValueError("The analysis by observed fraction does not cover the expected levels and leads.")
    panels["observed_fraction"] = {"contrasts": contrasts, "curve": curve}
    sources["observed_fraction"] = list(OVERLAP.values())

    # The graphical abstract combines tables of Figures 3, 4 and S4 with the climate ablation tests.
    panels["abstract"] = abstract_panels(windows, budget, panels["fig04"]["scores"], read_result(root, ABLATION))
    sources["abstract"] = ["figure_data/fig02_windows.csv", DECOMPOSITION, "figure_data/fig04_scores.csv", ABLATION]
    return panels, sources


def map_input(root, key):
    """Return the path of a public map and the entry that describes the copy used in the article."""
    entry = json.loads((root / "data/input_manifest.json").read_text(encoding="utf-8"))["inputs"][key]
    return input_path(root, key), entry


def country_boundaries(root):
    """Locate the boundary file and report whether it is the copy used in the article."""
    path, expected = map_input(root, "country_boundaries")
    if not path.is_file():
        raise FileNotFoundError(f"The maps need the country boundaries. data/README.md explains how to place {expected['path']}.")
    digest = file_digest(path)
    maps = {"file": expected["path"], "sha256": digest, "status": "verified" if digest == expected["sha256"] else "unverified"}
    if maps["status"] == "unverified":
        print("Warning: the boundary file is not the copy used in the article. The maps may differ slightly.", flush=True)
    return path, maps


def shaded_relief(root, country):
    """Shade the elevation raster and report whether it is the copy used in the article."""
    record = json.loads((root / "data/copernicus_relief.json").read_text(encoding="utf-8"))
    path, expected = map_input(root, record["input"])
    relief = {name: record[name] for name in ("identifier", "doi", "attribution", "legal_notice")}
    relief |= {"file": expected["path"], "sha256": None, "status": "missing"}
    if not path.is_file():
        print(f"Relief not found. Figure 2 becomes a preview. Expected file: {expected['path']}", flush=True)
        return None, relief
    relief["sha256"] = file_digest(path)
    relief["status"] = "verified" if relief["sha256"] == expected["sha256"] else "unverified"
    if relief["status"] == "unverified":
        print("Warning: the relief file is not the copy used in the article. Figure 2 may differ slightly.", flush=True)
    return read_relief(path, country, record), relief


def _file_record(path, parent, rows=None):
    record = {"file": path.relative_to(parent).as_posix(), "sha256": file_digest(path)}
    return record if rows is None else record | {"rows": rows}


def _render_panels(blocks, profile):
    """Apply the paper's R1–R8 region labels to display copies."""
    regions = {f"R{number:02d}": f"R{number}" for number in range(1, len(profile["regions"]) + 1)}
    return {name: panel.replace(regions) for name, panel in blocks.items()}


def _simulate(raster, dest, limit=1496):
    """Create print-proportioned review copies with redundant encodings visible."""
    with Image.open(raster) as original:
        review = original.convert("RGB")
    review.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    encoded = np.asarray(review) / 255.0
    dest.mkdir(parents=True)
    paths = []
    for mode in ("grayscale", *CVD_MATRICES):
        rendered = np.rint(255 * simulate_srgb(encoded, mode)).astype(np.uint8)
        path = dest / f"{mode}.png"
        Image.fromarray(rendered).save(path, compress_level=4)
        paths.append(path)
    return paths


def _save_tiff(fig, path, dpi):
    """Write an RGB TIFF with lossless compression and the resolution tag, without an alpha channel."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi)
    buffer.seek(0)
    with Image.open(buffer) as image:
        image.convert("RGB").save(path, format="TIFF", compression="tiff_lzw", dpi=(dpi, dpi))


def _save_figure(fig, stage, directory, name, profile, options=None):
    """Export a PDF with embedded fonts and a 300 dpi PNG, or the formats and resolution in options."""
    assets = []
    options = options or profile["export"]
    for axis in fig.axes:
        for collection in axis.collections:
            collection.set_rasterized(False)
            if axis.get_label() == "<colorbar>":
                collection.set_edgecolor("face")
    for extension in options["formats"]:
        path = stage / directory / f"{name}.{extension}"
        if extension == "tiff":
            _save_tiff(fig, path, options["dpi"])
        else:
            metadata = {"CreationDate": None, "ModDate": None} if extension == "pdf" else {}
            fig.savefig(path, dpi=options["dpi"], metadata=metadata)
        assets.append(path)
    return assets


def _draw(row, blocks, profile, world, terrain, stage):
    """Draw one registered figure and return its folder, file name and image files."""
    abstract = row.placement == "graphical_abstract"
    preview = row.panel == "fig01" and terrain is None
    folder = "graphical_abstract" if abstract else "previews" if preview else "figures"
    name = f"{row.file}_without_relief" if preview else row.file
    sized = profile | {"export": profile["export"] | {"double_column_mm": row.width_mm}}
    display = blocks if abstract else _render_panels(blocks, profile)
    # The graphical abstract sets its own typography, so its style stays active until it is saved.
    with abstract_style() if abstract else nullcontext():
        if row.panel == "fig01":
            fig = network_figure(display, sized, world, terrain=terrain)
        else:
            fig = RENDER[row.panel](display, sized, world)
        try:
            files = _save_figure(fig, stage, folder, name, profile, profile["graphical_abstract"] if abstract else None)
        finally:
            plt.close(fig)
    return folder, name, files


def export_article(root):
    """Write every figure, table, caption and checksum. The manifest is moved last."""
    output = article_output(root, "article")
    register = read_register(root)
    panels, sources = published_panels(root, register)
    profile = read_figure_profile(root)
    with (root / "config/study.toml").open("rb") as file:
        profile["panels"]["equivalence_margin"] = tomllib.load(file)["confirmatory"]["equivalence_margin"]
    boundaries, maps = country_boundaries(root)
    world = open_country_map(boundaries)
    terrain, relief = shaded_relief(root, world.loc[world["ADMIN"].eq("Ecuador")])

    output.mkdir(parents=True, exist_ok=True)
    assets, captions = [], ["# Figure captions"]
    with TemporaryDirectory(dir=output, prefix=".article-") as working, publication_style(profile):
        stage = Path(working)
        for folder in ("figures", "figure_data", "previews", "graphical_abstract", "tables"):
            (stage / folder).mkdir()
        for row in register.itertuples(index=False):
            abstract = row.placement == "graphical_abstract"
            data_files = []
            for key, frame in panels[row.panel].items():
                path = stage / "figure_data" / f"{row.file}_{key}.csv"
                frame.to_csv(path, index=False, lineterminator="\n")
                data_files.append(_file_record(path, stage, len(frame)))
            folder, name, files = _draw(row, panels[row.panel], profile, world, terrain, stage)
            raster = next(path for path in files if path.suffix in {".png", ".tiff"})
            views = _simulate(raster, stage / "accessibility" / name, 3072 if abstract else 1496)
            used = [f"results/{source}" for source in sources[row.panel]]
            if row.panel in MAPPED_FIGURES:
                used.append(maps["file"])
            status = "complete"
            if row.panel == "fig01":
                status = {"verified": "complete", "unverified": "unverified relief", "missing": "without relief"}[relief["status"]]
                if terrain is not None:
                    used.append(relief["file"])
            asset = {
                "label": row.label, "file": row.file, "placement": row.placement, "status": status,
                "width_mm": row.width_mm, "caption": row.caption, "sources": used, "panel_data": data_files,
                "files": [_file_record(path, stage) for path in files],
                "accessibility": [_file_record(path, stage) for path in views],
            }
            if abstract:
                asset |= {
                    "height_mm": ABSTRACT_HEIGHT_MM, "dpi": profile["graphical_abstract"]["dpi"],
                    "font": resolve_font(), "method": "Drawn with Matplotlib from the published results.",
                }
                captions.extend(["", "## Graphical abstract", "", f"Alternative text: {row.caption}"])
            else:
                note = " Preview without terrain shading." if folder == "previews" else ""
                captions.extend(["", f"![{row.label}]({folder}/{name}.png)", "", f"*{row.label}. {row.caption}{note}*"])
            assets.append(asset)
            print(f"{row.label}: {status}", flush=True)

        tables = [_file_record(path, stage, rows) for path, rows in export_tables(root, stage / "tables")]
        if terrain is not None:
            # The licence of the elevation model requires this notice next to the figure.
            notice = [f"Terrain shading was {relief['attribution']}", relief["legal_notice"]]
            captions.extend(["", "## Terrain notice", "", " ".join(notice)])
            (stage / "relief_notice.txt").write_text("\n".join(notice) + "\n", encoding="utf-8", newline="\n")
        (stage / "captions.md").write_text("\n".join(captions) + "\n", encoding="utf-8", newline="\n")
        documents = [_file_record(item, stage) for item in sorted(stage.iterdir()) if item.is_file()]
        configuration = [root / name for name in (REGISTER, "config/article_figure_profile.toml", "config/study.toml")]
        status = "complete" if maps["status"] == "verified" else "unverified boundaries"
        if relief["status"] != "verified":
            status = f"{relief['status']} relief"
        record = {
            "study_version": "corrected", "producer": PRODUCER, "status": status,
            "inputs": {
                "results": {name: entry["sha256"] for name, entry in results_index(root).items()},
                "configuration": [_file_record(item, root) for item in configuration],
                "country_boundaries": maps, "relief": relief,
            },
            "figures": assets, "tables": tables, "documents": documents,
        }
        manifest = stage / "manifest.json"
        manifest.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        for item in sorted(stage.rglob("*")):
            if item.is_file() and item != manifest:
                target = article_output(root, Path("article") / item.relative_to(stage))
                target.parent.mkdir(parents=True, exist_ok=True)
                item.replace(target)
        manifest.replace(output / manifest.name)
    return record
