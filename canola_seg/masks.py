"""Make soil / other plant / canola masks from RGB photos and COCO polygons (paper section 2.4)."""
import cv2
import numpy as np
from PIL import Image, ImageDraw

from .data import CANOLA, OTHER_PLANT


def cive(rgb):
    """Colour Index of Vegetation Extraction (paper equation 1). Plants have negative values."""
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    return 0.441 * r - 0.881 * g + 0.385 * b + 18.78745


def plant_mask(rgb):
    """1 = plant, 0 = soil.

    The original code converted CIVE to uint8. On x86 processors negative values wrap to
    high values (-41 -> 215), so plants are the bright class for the Otsu threshold.
    Other processors can clip negative values to 0, which gives a wrong mask. The wrap is
    calculated explicitly here so that the result is the same on all processors.
    """
    wrapped = (np.trunc(cive(rgb)).astype(np.int64) % 256).astype(np.uint8)
    threshold, mask = cv2.threshold(wrapped, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask, threshold


def polygon_mask(shape, coco, image_id):
    """True inside the canola polygons that belong to image_id."""
    canvas = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(canvas)
    for ann in coco["annotations"]:
        if ann["image_id"] == image_id:
            xy = ann["segmentation"][0]
            draw.polygon(list(zip(xy[0::2], xy[1::2])), outline=1, fill=1)
    return np.array(canvas, dtype=bool)


def class_mask(plants, canola_area):
    """Plant pixels inside a canola polygon are canola. All other plant pixels are other plants."""
    out = np.where(plants == 1, OTHER_PLANT, 0).astype(np.uint8)
    out[(plants == 1) & canola_area] = CANOLA
    return out
