"""Step 2 (section 2.5): full-size photos and masks -> tiles. Was resize_images.ipynb.

Photos and masks are reduced to 50%, then cut into tiles, row by row. A partial tile at the
right or bottom edge is kept (and padded with 0) only if it is more than half a tile.
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
import cv2
import numpy as np
from PIL import Image

from canola_seg.data import load


def cut(array, size):
    """Yield tiles of size x size in row order."""
    counts = [max(1, n // size + (n / size - n // size > 0.5)) for n in array.shape[:2]]
    for r in range(counts[0]):
        for c in range(counts[1]):
            tile = array[r * size:(r + 1) * size, c * size:(c + 1) * size]
            pad = [(0, size - tile.shape[0]), (0, size - tile.shape[1])] + [(0, 0)] * (array.ndim - 2)
            yield np.pad(tile, pad)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--masks", type=Path, required=True, help="output folder of 01_make_masks.py")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--size", type=int, default=500)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--as-published", action="store_true",
                   help="average the mask values when masks are reduced, as the original code did "
                        "(this labels canola edges as other plant)")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    mask_method = cv2.INTER_AREA if a.as_published else cv2.INTER_NEAREST

    n = 0
    for image_file in sorted(a.masks.glob("*_image.png")):
        photo = image_file.name[:-len("_image.png")]
        for kind, method in (("image", cv2.INTER_AREA), ("mask", mask_method)):
            array = load(a.masks / f"{photo}_{kind}.png")
            size = (int(array.shape[1] * a.scale), int(array.shape[0] * a.scale))
            for i, tile in enumerate(cut(cv2.resize(array, size, interpolation=method), a.size)):
                Image.fromarray(tile).save(a.out / f"{photo}_{kind}_{i}.png")
                n += kind == "image"
    print(f"{n} tiles written to {a.out}")


if __name__ == "__main__":
    main()
