"""Class values, colours, and file names of the published tiles."""
import re
from pathlib import Path

import numpy as np
from PIL import Image

# Pixel values in the published masks.
SOIL, OTHER_PLANT, CANOLA = 0, 1, 2
CLASS_NAMES = ["soil", "other_plant", "canola"]
CLASS_COLOURS = ["#000000", "#72ccd1", "#ff7d00"]

DATASETS = ["York_Canola", "T1_Miling_ARG", "T2_Miling_ARG"]

# Holdout tiles shown in Figure 5. They must never be used for training.
FIGURE5_TILES = {
    "T1 Miling": ["B7t1_image_8", "C4t1_image_10", "F5t1_image_0"],
    "T2 Miling": ["D6t2_image_2", "E10t2_image_7", "F3t2_image_8"],
    "York Canola 1": ["YC_IMG_106_image_2", "YC_IMG_114_image_13", "YC_IMG_172_image_3"],
    "York Canola 2": ["YC_IMG_142_image_6", "YC_IMG_151_image_10", "YC_IMG_59_image_12"],
}


def photo_of(tile):
    """'YC_IMG_35_image_4.png' -> 'YC_IMG_35' (the photo that the tile was cut from)."""
    return re.sub(r"_(image|mask|prediction)_\d+$", "", Path(tile).stem)


def dataset_of(tile):
    photo = photo_of(tile)
    if photo.startswith("YC_"):
        return "York_Canola"
    if photo.endswith("t1"):
        return "T1_Miling_ARG"
    if photo.endswith("t2"):
        return "T2_Miling_ARG"
    raise ValueError(f"Unknown dataset for tile {tile}")


def mask_path(image_path):
    p = Path(image_path)
    return p.with_name(p.name.replace("_image_", "_mask_"))


def list_tiles(folder):
    """Sorted paths of all image tiles in a folder."""
    tiles = sorted(Path(folder).glob("*_image_*.png"))
    if not tiles:
        raise SystemExit(f"No *_image_*.png files in {folder}")
    return tiles


def load(path):
    return np.array(Image.open(path))


def stitch(folder, photo, kind="image", columns=5):
    """Join the tiles of one photo. York photos are 5 tiles wide, Miling photos 3."""
    n = len(list(Path(folder).glob(f"{photo}_{kind}_*.png")))
    if n == 0 or n % columns:
        raise ValueError(f"{photo}: {n} {kind} tiles cannot fill rows of {columns}")
    tiles = [load(Path(folder) / f"{photo}_{kind}_{i}.png") for i in range(n)]
    return np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, n, columns)])
