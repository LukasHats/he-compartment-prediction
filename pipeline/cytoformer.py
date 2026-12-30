"""CytoFormer (lung head): 8 cell types for given nuclei, with separate classes for tumour and epithelium.

The model looks at a 56 µm square around one nucleus and is large (ViT-giant).

Weights: https://huggingface.co/zhihuanglab/CytoFormer (Penn Academic Software License: non-commercial research only,
access has to be requested there). Network definition: https://github.com/zhihuanglab/CytoFormer
"""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from weights import hub_file

FIELD_UM, SIZE = 56, 224
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
LUNG = 9  # position of lung in the model's list of 16 organs
CLASSES = ["Chondrocyte", "Endothelium", "Epithelium", "Lymphocyte", "Macrophage", "Plasma_cell", "Stroma", "tumor"]


class CytoFormerLung(nn.Module):
    """Image encoder (same architecture as UNI2-h) and the linear layer for lung."""

    def __init__(self):
        import timm  # only here, drawing the regions again works without it
        super().__init__()
        self.uni_encoder = timm.create_model("vit_giant_patch14_224", pretrained=False, img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5,
                                             embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                                             act_layer=nn.SiLU, reg_tokens=8, dynamic_img_size=True)
        self.feat_norm = nn.LayerNorm(1536)
        self.head = nn.Linear(1536, len(CLASSES))

    def forward(self, patches):
        """uint8 patches (n, 224, 224, 3) -> class scores (n, 8)."""
        p = self.head.weight
        x = patches.to(p.device).permute(0, 3, 1, 2).to(p.dtype) / 255
        x = (x - x.new_tensor(MEAN)[:, None, None]) / x.new_tensor(STD)[:, None, None]
        return self.head(self.feat_norm(self.uni_encoder(x)))


def load_cytoformer(folder=None):
    """folder: see weights.py."""
    weights = torch.load(hub_file("cytoformer", folder), map_location="cpu", weights_only=True, mmap=True)
    weights = weights.get("state_dict", weights.get("model", weights))
    lung = {k.replace(f"head.heads.{LUNG}.", "head."): v for k, v in weights.items() if not k.startswith("head.") or k.startswith(f"head.heads.{LUNG}.")}
    with torch.device("meta"):
        model = CytoFormerLung()
    model.load_state_dict(lung, strict=True, assign=True)  # every weight has its place
    return model.eval()


def read_patch(slide, x, y):
    """56 µm around the nucleus as 224 px, white outside the slide."""
    n = 2 * max(8, int(round(0.5 * FIELD_UM / slide.mpp)))
    region = np.asarray(slide.osr.read_region((int(round(x)) - n // 2, int(round(y)) - n // 2), 0, (n, n)))
    image = np.where(region[..., 3:] > 0, region[..., :3], 255).astype(np.uint8)
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


@torch.inference_mode()
def run(slide, cells, model, batch_size=16, readers=4):
    load = lambda part: torch.from_numpy(np.stack(list(reader.map(lambda p: read_patch(slide, *p), part))))
    xy = cells[["x", "y"]].to_numpy()
    batches, scores = [xy[i:i + batch_size] for i in range(0, len(xy), batch_size)], []
    with ThreadPoolExecutor(1) as pool, ThreadPoolExecutor(readers) as reader:  # several patches are read at once, or a fast GPU has to wait
        upcoming = pool.submit(load, batches[0])
        for i in range(len(batches)):
            patches = upcoming.result()
            if i + 1 < len(batches):
                upcoming = pool.submit(load, batches[i + 1])
            scores.append(model(patches).float().softmax(1).cpu().numpy())
    scores = np.concatenate(scores)
    cells = cells.rename(columns={"cell_class": "nulite_class"})[["slide", "x", "y", "area_um2", "nulite_class", "annotation"]].reset_index(drop=True)
    cells.insert(3, "cell_class", np.array(CLASSES)[scores.argmax(1)])
    return pd.concat([cells, pd.DataFrame(scores, columns=[f"p_{c}" for c in CLASSES])], axis=1)
