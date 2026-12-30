"""IGNITE on a whole slide: reads it in windows and gives a label map with the shared class names."""

import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from ignite_model import CLASSES, MPP
from slide import INDEX, MAP_MPP

WINDOW, MARGIN = 1536, 128  # pixels at 0.5 µm/px; the margin is only context and is thrown away
CORE = WINDOW - 2 * MARGIN
FACTOR = int(MAP_MPP / MPP)
SHARED_NAME = {
    "Tumor epithelium": "tumor", "Reactive epithelium": "healthy_reactive", "Stroma": "stroma", "Inflammation": "lymphatic_stroma",
    "Alveolar tissue": "healthy_alveolar", "Fatty tissue": "adipose_tissue", "Necrotic tissue": "necrosis", "Erythrocytes": "blood",
    "Bronchial epithelium": "healthy_epithelial", "Mucus/Plasma/Fluids": "mucus", "Cartilage/Bone": "cartilage",
    "Macrophages": "macrophages", "Muscle": "muscle", "Liver": "liver", "Keratinization": "keratin",
}
TO_SHARED = np.array([INDEX[SHARED_NAME.get(c, "none")] for c in CLASSES], np.uint8)

# Adjustments for our slides (tuned=True, used by pipeline/, tests in the README)
ALVEOLAR, NECROSIS, BLOOD = (CLASSES.index(c) for c in ("Alveolar tissue", "Necrotic tissue", "Erythrocytes"))
ALVEOLAR_WEIGHT = 10  # IGNITE misses much alveolar tissue, but what it calls alveolar nearly always is
CLOT_SHARE, CLOT_UM = 0.03, 50  # necrosis becomes blood where p_blood / (p_blood + p_necrosis), averaged over this sigma, is higher


def read(slide, x, y, size):
    """RGB window at 0.5 µm/px; x, y = top left corner in 0.5 µm pixels."""
    f = MPP / slide.mpp
    level = slide.osr.get_best_level_for_downsample(f)
    n = int(round(size * f / slide.osr.level_downsamples[level]))
    region = np.asarray(slide.osr.read_region((int(round(x * f)), int(round(y * f))), level, (n, n)).convert("RGB"))
    return cv2.resize(region, (size, size), interpolation=cv2.INTER_AREA)


def clot_to_blood(labels, blood, necrosis):
    """Blood clot looks like necrosis to IGNITE, but only there p_blood is not zero. blood, necrosis: probabilities at 1/4 of the map resolution."""
    blur = lambda p: cv2.GaussianBlur(p, (0, 0), CLOT_UM / MAP_MPP / 4)
    clot = blur(blood) / (blur(blood + necrosis) + 1e-6) > CLOT_SHARE
    rows, cols = np.nonzero(labels == INDEX["necrosis"])
    here = clot[rows // 4, cols // 4]
    labels[rows[here], cols[here]] = INDEX["blood"]
    return labels


@torch.inference_mode()
def segment(slide, models, adjust=None, batch_size=2, tuned=False):
    """Label map of the slide. adjust: changes the colours of every window (approach 2). tuned: with the adjustments for our slides above, otherwise as released."""
    device = next(models[0].parameters()).device
    dtype = next(models[0].parameters()).dtype
    step = CORE // FACTOR
    h, w = slide.shape
    labels = np.zeros((h + step, w + step), np.uint8)
    dead = np.zeros((2, h // 4 + step, w // 4 + step), np.float32) if tuned else None
    windows = [(r, c) for r in range(0, h, step) for c in range(0, w, step) if slide.tissue[r:r + step, c:c + step].mean() > 0.001]

    def load(rc):
        image = read(slide, rc[1] * FACTOR - MARGIN, rc[0] * FACTOR - MARGIN, WINDOW)
        return torch.from_numpy(adjust(image) if adjust else image.copy())

    start = time.time()
    batches = [windows[i:i + batch_size] for i in range(0, len(windows), batch_size)]
    with ThreadPoolExecutor(1) as pool:  # openslide reads the next batch while the GPU works
        upcoming = pool.submit(lambda b: torch.stack([load(rc) for rc in b]), batches[0]) if batches else None
        for i, batch in enumerate(batches):
            images = upcoming.result()
            if i + 1 < len(batches):
                upcoming = pool.submit(lambda b: torch.stack([load(rc) for rc in b]), batches[i + 1])
            x = images.permute(0, 3, 1, 2).to(device, dtype) / 255
            probs = sum(m(x).float().softmax(1) for m in models)[:, :, MARGIN:-MARGIN, MARGIN:-MARGIN]
            probs = torch.nn.functional.avg_pool2d(probs, FACTOR) / len(models)
            if tuned:
                coarse = torch.nn.functional.avg_pool2d(probs[:, [BLOOD, NECROSIS]], 4).cpu().numpy()
                for (r, c), p in zip(batch, coarse):
                    dead[:, r // 4:(r + step) // 4, c // 4:(c + step) // 4] = p
                probs[:, ALVEOLAR] *= ALVEOLAR_WEIGHT
            found = probs.argmax(1).cpu().numpy()
            for (r, c), p in zip(batch, found):
                labels[r:r + step, c:c + step] = TO_SHARED[p]
            if (i + 1) % 10 == 0 or i + 1 == len(batches):
                print(f"  {slide.name}: {i + 1}/{len(batches)} batches, {(time.time() - start) / 60:.1f} min", flush=True)
    labels = labels[:h, :w]
    return clot_to_blood(labels, *dead) if tuned else labels
