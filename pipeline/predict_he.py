"""One H&E slide in, one GeoJSON out: carcinoma, healthy epithelium, necrosis, stroma, alveolar tissue, ...

    python pipeline/predict_he.py slide.ndpi --out predictions
    python pipeline/predict_he.py slide.ndpi --out predictions --crop <registration>/he_crop/<slide>_autocrop.json

1. IGNITE segments the tissue.
2. NuLite finds the nuclei.
3. CytoFormer scores every nucleus as tumour, healthy epithelium or other.
4. Epithelium is what the nuclei or IGNITE outline as epithelium. The nuclei decide whether it is tumour or healthy
   (cell_mask.py). Everything else keeps the IGNITE class.
   Tumour or healthy depends on --tumour-cut (default: TUMOUR_CUT in that file): important, read the note there before
   using a new cohort, and keep one value for all slides of a cohort.

--weights takes all three models from one folder, without internet. `check_setup.py --weights <folder> --download` fills it.
Without it: Hugging Face cache and data/ignite.
--crop predicts only the part of the slide that the mIF covers (box saved by the registration, level-0 pixels).
--fast (not the default, misses more healthy epithelium) uses only IGNITE's outline and scores one nucleus per 30 µm inside it.

Output in --out:
  <slide>.geojson       QuPath annotations in level-0 pixels of the whole H&E slide, also with --crop
  <slide>_nuclei.csv    position and CytoFormer probabilities of every scored nucleus
  <slide>_ignite.npz    IGNITE's label map
  <slide>_summary.json  settings, mm² per class, minutes per step
The nuclei and the IGNITE map are the slow part. If they are there, only the regions are drawn again, in seconds and
without a GPU and without weights: this is how a new --tumour-cut is applied to finished slides. --redo starts from zero.
If they were made with another --crop or --fast, the script stops: use another --out, or --redo.
"""

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

import cytoformer
import numpy as np
import pandas as pd
from cell_mask import IGNITE_EPITHELIUM, TUMOUR_CUT, broaden, cartilage, combine, label_epithelium, outline_from_nuclei
from ignite_model import default_device, load_models
from ignite_slide import segment
from nuclei import NULITE_CLASSES, STEP, cells_in_tiles, load_nulite
from slide import MAP_MPP, NAMES, OUTPUT_NAME, Slide, for_export, write_geojson
from weights import HUB, hub_file, missing

ROOT = Path(__file__).resolve().parents[1]
FAST_UM = 30


def share(text):
    """A number between 0 and 1, without the two ends."""
    if not 0 < float(text) < 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return float(text)


def positive(text):
    if int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text} is not 1 or more")
    return int(text)


def write(path, save):
    """A half-written file never has the final name."""
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as f:
        save(f)
    temporary.replace(path)


def need_models(weights):
    """Stops if a model is missing. Without --weights, CytoFormer and NuLite are loaded into the Hugging Face cache here."""
    folder = weights or ROOT / "data"
    command = shlex.join(["python", str(Path(__file__).with_name("check_setup.py")), *(["--weights", str(weights)] if weights else []), "--download"])
    absent = [file for file in missing(folder) if weights or file.startswith("ignite/")]
    if absent:
        sys.exit(f"not in {folder}: {', '.join(absent)}\ndownload with: {command}")
    for name in () if weights else HUB:
        try:
            hub_file(name)
        except Exception as error:
            sys.exit(f"{name} is not in the Hugging Face cache and was not downloaded ({type(error).__name__}: {error})\ndownload with: {command}")


def tiles_with(mask):
    """Tiles (row, col of the 112 µm grid) that contain a True pixel."""
    rows, cols = np.nonzero(mask)
    return np.unique(np.c_[rows // STEP, cols // STEP], axis=0)


def score_nuclei(slide, where, area, fast, device, readers, batch_size, weights):
    """CytoFormer probabilities of the nuclei in all tiles that touch `where`."""
    model = load_nulite(weights)
    model.model.to(device)
    cells, _ = cells_in_tiles(slide, tiles_with(where), model, NULITE_CLASSES, 512, device, batch_size=max(1, batch_size // 4))
    cells["row"], cells["col"] = (cells["y"] / slide.scale).astype(int), (cells["x"] / slide.scale).astype(int)
    cells = cells[(cells["row"] < area.shape[0]) & (cells["col"] < area.shape[1])]
    cells = cells[(where if fast else area)[cells["row"], cells["col"]]]
    if fast:
        cells = cells.groupby([cells["row"] * MAP_MPP // FAST_UM, cells["col"] * MAP_MPP // FAST_UM]).head(1)
    print(f"{len(cells)} nuclei to score", flush=True)
    if cells.empty:
        return cells.assign(p_tumor=[], p_Epithelium=[], p_Chondrocyte=[])
    model = cytoformer.load_cytoformer(weights)
    model = (model if device == "cpu" else model.half()).to(device)
    scores = cytoformer.run(slide, cells.assign(annotation=""), model, batch_size=batch_size, readers=readers)
    return pd.concat([cells[["x", "y", "row", "col"]].reset_index(drop=True), scores.filter(like="p_")], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slide", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="folder with the weights of all three models, see above")
    parser.add_argument("--tumour-cut", type=share, default=TUMOUR_CUT, help="tumour if p_tumor / (p_tumor + p_Epithelium) is above it, default %(default)s")
    parser.add_argument("--crop", type=Path, help="JSON with x0, y0, w, h of the part to predict")
    parser.add_argument("--fast", action="store_true", help="not the default, see above")
    parser.add_argument("--redo", action="store_true", help="do not reuse the saved nuclei and IGNITE map")
    parser.add_argument("--readers", type=int, default=4, help="threads that read the slide")
    parser.add_argument("--batch-size", type=positive, help="nuclei per CytoFormer batch, NuLite gets a quarter of it; default 64 on CUDA, otherwise 16")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    batch_size = args.batch_size or (64 if args.device == "cuda" else 16)

    file = lambda ending: args.out / f"{args.slide.stem}{ending}"
    box = json.loads(args.crop.read_text()) if args.crop else None
    # saved results only count for the same part of the slide and the same mode
    mode = json.dumps({"crop": box and [box[k] for k in ("x0", "y0", "w", "h")], "fast": args.fast})
    saved = None if args.redo or not file("_ignite.npz").exists() else np.load(file("_ignite.npz"))
    same = saved is not None and str(saved["mode"]) == mode
    if not (args.redo or same) and (saved is not None or any(file(e).exists() for e in ("_nuclei.csv", ".geojson", "_summary.json"))):
        why = f"with another --crop or --fast (there: {saved['mode']}, now: {mode})" if saved is not None else "but no IGNITE map, so their --crop and --fast are not known"
        sys.exit(f"{args.out} has saved results of this slide {why}. Nothing was changed.\nUse another --out, or --redo to replace them")
    if not (same and file("_nuclei.csv").exists()):
        need_models(args.weights)
    args.out.mkdir(parents=True, exist_ok=True)

    slide = Slide({"slide_path": args.slide})
    area, minutes, start = np.ones(slide.shape, bool), {}, time.time()
    if box:
        x0, y0, x1, y1 = (round(v / slide.scale) for v in (box["x0"], box["y0"], box["x0"] + box["w"], box["y0"] + box["h"]))
        area[:] = False
        area[max(y0, 0):y1, max(x0, 0):x1] = True
        slide.tissue = slide.tissue & area  # every step below only looks at tissue
    print(f"{slide.name}: {slide.tissue.sum() * MAP_MPP ** 2 / 1e6:.1f} mm² tissue, tumour cut-off {args.tumour_cut}", flush=True)

    def finished(step):
        nonlocal start
        minutes[step], start = round((time.time() - start) / 60, 1), time.time()

    if same:
        ignite = saved["labels"]
        print("IGNITE map reused", flush=True)
    else:
        models = load_models((args.weights or ROOT / "data") / "ignite", device=args.device)
        ignite = segment(slide, [m if args.device == "cpu" else m.half() for m in models], tuned=True)
        del models
        file("_nuclei.csv").unlink(missing_ok=True)  # not earlier, a run that fails keeps the old results; not later, a new map never lies next to old nuclei
        write(file("_ignite.npz"), lambda f: np.savez_compressed(f, labels=ignite, mode=mode))
        finished("ignite")
    ignite_epithelium = np.isin(ignite, IGNITE_EPITHELIUM) & slide.tissue
    if file("_nuclei.csv").exists():
        print("scored nuclei reused", flush=True)
    else:
        cells = score_nuclei(slide, ignite_epithelium if args.fast else slide.tissue, area, args.fast, args.device, args.readers, batch_size, args.weights)
        write(file("_nuclei.csv"), lambda f: cells.round(6).to_csv(f, index=False))
        finished("nuclei")
    cells = pd.read_csv(file("_nuclei.csv"))  # always from the file, so that drawing again gives the same regions

    outline = ignite_epithelium & ~cartilage(cells, slide.shape)
    if not args.fast:
        outline = outline | outline_from_nuclei(cells, slide.shape, slide.tissue)  # each finds epithelium that the other misses
    labels = for_export(slide, broaden(combine(ignite, label_epithelium(outline, cells, args.tumour_cut))))
    count = write_geojson(file(".geojson"), labels, slide)
    finished("regions")
    mm2 = np.bincount(labels[slide.tissue], minlength=len(NAMES)) * MAP_MPP ** 2 / 1e6
    if len(minutes) == 1 and file("_summary.json").exists():  # only drawn again: keep the times of the slow steps
        minutes = {**json.loads(file("_summary.json").read_text())["minutes"], **minutes}
    summary = {"slide": slide.name, "tumour_cut": args.tumour_cut, **json.loads(mode), "tissue_mm2": round(float(slide.tissue.sum()) * MAP_MPP ** 2 / 1e6, 2), "nuclei": len(cells),
               "annotations": count, "minutes": minutes, "mm2": {OUTPUT_NAME.get(n, n): round(float(a), 3) for n, a in zip(NAMES, mm2) if a > 0 and n != "none"}}
    write(file("_summary.json"), lambda f: f.write(json.dumps(summary, indent=1).encode()))
    print(f"{count} annotations -> {file('.geojson')}, minutes: {minutes}")


if __name__ == "__main__":
    main()
