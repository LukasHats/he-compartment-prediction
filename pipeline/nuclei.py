"""Every nucleus in 112 µm tiles of a slide, found by NuLite (or another lazyslide segmentation model)."""

import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.ndimage import find_objects
from slide import MAP_MPP
from weights import hub_file

TILE_UM = 112
MPP = 0.25  # µm/px the nucleus models were trained at
TILE = int(TILE_UM / MPP)
STEP = int(TILE_UM / MAP_MPP)
NULITE_CLASSES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]


def load_nulite(folder=None):
    """lazyslide's NuLite without its __init__, which always downloads the newest weights. folder: see weights.py."""
    from lazyslide_models import MODEL_REGISTRY
    nulite = MODEL_REGISTRY["nulite"]
    model = nulite.__new__(nulite)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="The given buffer is not writable")  # harmless, lazyslide hides it too
        model.model, model.magnification = torch.export.load(hub_file("nulite", folder)).module(), "40x"
    return model


def read_window(slide, x, y, size):
    """RGB window with its top left corner at (x, y), both in 0.25 µm pixels."""
    f = MPP / slide.mpp
    n = int(round(size * f))
    region = np.asarray(slide.osr.read_region((int(round(x * f)), int(round(y * f))), 0, (n, n)))
    image = np.where(region[..., 3:] > 0, region[..., :3], 255).astype(np.uint8)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA if f > 1 else cv2.INTER_CUBIC)


def nuclei(instances, probabilities):
    """Centre, area, mean class probabilities and outline of every nucleus whose centre is not in the margin."""
    found, size = [], instances.shape[0]
    margin = (size - TILE) / 2
    for i, box in enumerate(find_objects(instances.astype(int)), 1):
        if box is None:
            continue
        mask = instances[box] == i
        rows, cols = np.nonzero(mask)
        x, y = cols.mean() + box[1].start, rows.mean() + box[0].start
        if not (margin <= x < size - margin and margin <= y < size - margin):
            continue  # belongs to the next tile
        contour = max(cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=len)[:, 0]
        if len(contour) < 3:
            continue
        p = probabilities[1:, box[0], box[1]][:, mask].mean(1)
        found.append((x, y, mask.sum() * MPP ** 2, p / p.sum(), contour + [box[1].start, box[0].start]))
    return found


def cells_in_tiles(slide, tiles, model, classes, window, device, batch_size=4):
    """Every nucleus in these tiles (row, col of the 112 µm grid), and its outline. model: a lazyslide segmentation model with classes = background + `classes`."""
    margin = (window - TILE) / 2
    corners = [(c * TILE - margin, r * TILE - margin) for r, c in tiles]
    transform, f, rows, outlines = model.get_transform(), MPP / slide.mpp, [], []
    load = lambda batch: torch.stack([transform(read_window(slide, *xy, window)) for xy in batch])
    batches = [corners[i:i + batch_size] for i in range(0, len(corners), batch_size)]
    with ThreadPoolExecutor(1) as pool:
        upcoming = pool.submit(load, batches[0]) if batches else None
        for i, batch in enumerate(batches):
            images = upcoming.result()
            if i + 1 < len(batches):
                upcoming = pool.submit(load, batches[i + 1])
            output = model.segment(images.to(device))
            for (x0, y0), instances, probabilities in zip(batch, output.instance_map, output.probability_map):
                for x, y, area, p, outline in nuclei(instances, probabilities):
                    rows.append([slide.name, (x0 + x) * f, (y0 + y) * f, area, classes[p.argmax()], *p])
                    outlines.append((outline + [x0, y0]) * f)
    return pd.DataFrame(rows, columns=["slide", "x", "y", "area_um2", "cell_class", *[f"p_{c}" for c in classes]]), outlines
