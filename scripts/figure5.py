"""Figure 5: RGB image, ground truth and ResNet-34 prediction for 12 holdout tiles.

The trained models and predictions of the paper were not published. Without --predictions only
the first two rows of each panel are drawn. To make the third row, run 04_train.py for
resnet34, then give runs/resnet34/fold0/predictions.
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb

from canola_seg.data import CLASS_COLOURS, FIGURE5_TILES, SOIL, load

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tiles", type=Path, required=True)
p.add_argument("--predictions", type=Path)
p.add_argument("--out", type=Path, default=Path("figures/figure5.png"))
a = p.parse_args()

palette = np.array([to_rgb(c) for c in CLASS_COLOURS])


def overlay(rgb, mask):
    """Class colour over the photo at 50%, soil in black."""
    out = 0.5 * rgb / 255 + 0.5 * palette[mask]
    out[mask == SOIL] = 0
    return out


rows = ["RGB image", "Ground truth"] + (["Prediction"] if a.predictions else [])
fig = plt.figure(figsize=(14, 4.8 * len(rows)), layout="constrained")
for sub, (title, tiles) in zip(fig.subfigures(2, 2, wspace=0.04, hspace=0.03).flat, FIGURE5_TILES.items()):
    sub.suptitle(title.rstrip(" 12") if title.startswith("York") else title, fontsize=16)
    axs = sub.subplots(len(rows), 3)
    for col, tile in enumerate(tiles):
        rgb = load(a.tiles / f"{tile}.png")
        panels = [rgb, overlay(rgb, load(a.tiles / f"{tile.replace('_image_', '_mask_')}.png"))]
        if a.predictions:
            panels.append(overlay(rgb, load(a.predictions / f"{tile.replace('_image_', '_prediction_')}.png")))
        for row, panel in enumerate(panels):
            axs[row, col].imshow(panel)
            axs[row, col].set(xticks=[], yticks=[])
        axs[0, col].set_title("ABC"[col])
    for row, label in enumerate(rows):
        axs[row, 0].set_ylabel(label, fontsize=12)
a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=200)
print(a.out)
