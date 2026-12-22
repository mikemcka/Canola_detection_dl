"""Figure 2: photos YC_IMG_35 and YC_IMG_123 with their soil / other plant / canola masks.

The photos are joined from the published 500 px tiles, so the right and bottom edges that the
tiles do not cover (92 and 228 px of 2592 x 1728) are missing.
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from canola_seg.data import CLASS_COLOURS, stitch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tiles", type=Path, required=True)
p.add_argument("--out", type=Path, default=Path("figures/figure2.png"))
a = p.parse_args()

fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
for col, photo in enumerate(["YC_IMG_35", "YC_IMG_123"]):
    axs[0, col].imshow(stitch(a.tiles, photo, "image"))
    axs[0, col].set_title(f"{photo}_image")
    axs[1, col].imshow(stitch(a.tiles, photo, "mask"), cmap=ListedColormap(CLASS_COLOURS),
                       vmin=0, vmax=2, interpolation="nearest")
    axs[1, col].set_title(f"{photo}_soil_crop_mask")
for ax in axs.flat:
    ax.axis("off")
a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=200)
print(a.out)
