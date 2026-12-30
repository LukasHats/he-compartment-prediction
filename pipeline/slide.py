"""A slide at the resolution of the label maps, the class names, and the QuPath file.

Class names and colours are shared by all approaches (CLASSES).
"""

import json
import uuid
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import openslide
from geometry import valid_geometry
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Polygon, mapping, shape

MAP_MPP = 2.0  # µm per pixel of the label maps
MIN_REGION_UM2 = 200  # smaller regions get the class around them in the GeoJSON (the numbers use the full map)

# Index in the label map = position in this list; 0 = no prediction / glass.
# The names are those of the TSPC annotations, because annotation_utils.py of the mIF pipeline works by name:
# 'healthy...' relabels panCK+ cells as healthy, 'necrosis', 'adipose', 'mucus' and 'cartilage' become compartments.
CLASSES = {
    "none": "#ffffff", "tumor": "#e41a1c", "healthy_epithelial": "#1a9641", "healthy_reactive": "#ff9900",
    "healthy": "#66bd63", "healthy_alveolar": "#db7dea", "stroma": "#6495ed", "lymphatic_stroma": "#17becf",
    "macrophages": "#5e3c99", "necrosis": "#6b3e14", "blood": "#99004c", "mucus": "#40e0d0", "adipose_tissue": "#ffd700",
    "cartilage": "#333333", "muscle": "#e6c88c", "liver": "#808000", "keratin": "#ff69b4",
}
NAMES = list(CLASSES)
INDEX = {name: i for i, name in enumerate(NAMES)}
OUTPUT_NAME = {"tumor": "carcinoma"}  # called tumor in the code, carcinoma in GeoJSON files and legends, like the hand-drawn annotations
RGB = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in CLASSES.values()], np.uint8)

# Other names used in annotation files
ROI_ALIAS = {"carcinoma": "tumor", "tumor_core": "tumor", "normal_epithelium": "healthy_epithelial", "normal_alveolar": "healthy_alveolar"}


class Slide:
    """A slide at the resolution of the label maps, with its ROIs."""

    def __init__(self, entry):
        self.path = Path(entry["slide_path"])
        self.name = self.path.stem
        self.osr = openslide.OpenSlide(str(self.path))
        self.mpp = float(self.osr.properties["openslide.mpp-x"])
        self.scale = MAP_MPP / self.mpp  # level-0 pixels per map pixel
        w, h = self.osr.dimensions
        self.shape = int(np.ceil(h / self.scale)), int(np.ceil(w / self.scale))
        self.rois = []
        if entry.get("rois_geojson"):
            data = json.loads(Path(entry["rois_geojson"]).read_text())
            for i, f in enumerate(data["features"] if isinstance(data, dict) else data):
                props = f["properties"]
                name = props.get("name") or (props.get("classification") or {}).get("name") or f"roi_{i}"
                name = ROI_ALIAS.get(name.lower(), name.lower())
                if f["geometry"]["type"] in ("Polygon", "MultiPolygon"):
                    self.rois.append((i, name, shape(f["geometry"])))

    @cached_property
    def image(self):
        """RGB image of the whole slide at MAP_MPP."""
        level = self.osr.get_best_level_for_downsample(self.scale)
        full = np.asarray(self.osr.read_region((0, 0), level, self.osr.level_dimensions[level]).convert("RGB"))
        return cv2.resize(full, self.shape[::-1], interpolation=cv2.INTER_AREA)

    @cached_property
    def glass(self):
        """Colour of empty glass: the most common bright, colourless value. It differs between scans (about 200 or 250)."""
        pixels = self.image[::4, ::4].reshape(-1, 3)
        pixels = pixels[(pixels.min(1) > 150) & (np.ptp(pixels, axis=1) < 15)]
        return np.array([np.bincount(c, minlength=256).argmax() for c in pixels.T]) if len(pixels) else np.full(3, 255)

    @cached_property
    def tissue(self):
        """True where there is tissue: at least 5% darker than this slide's glass in one colour, and not the black area outside the scan."""
        smooth = cv2.GaussianBlur(self.image, (0, 0), 1.5)  # 3 µm, against noise in pale areas
        return (smooth < 0.95 * self.glass).any(-1) & (self.image.max(-1) > 30)

    def roi_mask(self, geometry):
        mask = np.zeros(self.shape, np.uint8)
        for polygon in getattr(geometry, "geoms", [geometry]):
            cv2.fillPoly(mask, [np.round(np.array(polygon.exterior.coords) / self.scale).astype(np.int32)], 1)
            for hole in polygon.interiors:
                cv2.fillPoly(mask, [np.round(np.array(hole.coords) / self.scale).astype(np.int32)], 0)
        return mask.astype(bool)


def _polygons(labels, scale):
    """(class index, polygon rings in level-0 pixels, area in map pixels) for every connected region."""
    for index in np.unique(labels[labels > 0]):
        # double the resolution so that regions one pixel wide keep an area
        mask = cv2.resize((labels == index).astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for i, contour in enumerate(contours):
            if tree[0][i][3] != -1 or len(contour) < 3:
                continue  # a hole, handled with its outer ring
            rings, area, child = [contour], cv2.contourArea(contour), tree[0][i][2]
            while child != -1:
                hole = cv2.contourArea(contours[child])
                if hole * MAP_MPP ** 2 / 4 >= MIN_REGION_UM2 / 2:
                    rings.append(contours[child])
                    area -= hole
                child = tree[0][child][0]
            if area * MAP_MPP ** 2 / 4 < MIN_REGION_UM2:
                continue
            rings = [cv2.approxPolyDP(r, 1.0, True)[:, 0] for r in rings]
            yield index, [np.round((r + 0.5) / 2 * scale, 1) for r in rings if len(r) >= 3], area / 4


def for_export(slide, labels):
    """Label map for the polygons: tissue plus 10 µm around it, so that cells at pale spots and edges are inside one too.

    Regions below MIN_REGION_UM2 and pixels without a class get the nearest class (up to 30 µm away) instead of a gap.
    """
    near = cv2.dilate(slide.tissue.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
    labels = np.where(near, labels, 0).astype(np.uint8)
    for index in np.unique(labels[labels > 0]):
        _, parts, stats, _ = cv2.connectedComponentsWithStats((labels == index).astype(np.uint8), connectivity=8)
        small = stats[:, cv2.CC_STAT_AREA] * MAP_MPP ** 2 < MIN_REGION_UM2
        small[0] = False
        labels[small[parts]] = 0
    distance, nearest = distance_transform_edt(labels == 0, return_indices=True)
    fill = near & (labels == 0) & (distance * MAP_MPP <= 30)
    labels[fill] = labels[nearest[0][fill], nearest[1][fill]]
    return labels


def write_geojson(path, labels, slide):
    """One annotation per region, for QuPath and for the mIF pipeline. Coordinates: level-0 pixels of the H&E slide.

    The pipeline reads the label from properties.name and tests whether a cell lies inside a polygon.
    """
    features = []
    for index, rings, area in _polygons(labels, slide.scale):
        if len(rings) == 0 or len(rings[0]) < 3:
            continue
        geometry = valid_geometry(Polygon(rings[0], rings[1:]))
        if geometry is None:
            continue
        name = OUTPUT_NAME.get(NAMES[index], NAMES[index])
        features.append({"type": "Feature", "id": str(uuid.uuid4()), "geometry": mapping(geometry),
                         "properties": {"objectType": "annotation", "name": name, "classification": {"name": name, "color": RGB[index].tolist()},
                                        "measurements": {"Area um2": round(float(area) * MAP_MPP ** 2, 1)}}})
    temporary = path.with_suffix(".tmp")  # a half-written file never has the final name
    temporary.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    temporary.replace(path)
    return len(features)
