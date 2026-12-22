"""Figures 6, 7 and 8: feature maps of ResNet-34 and VGG-16. Was Feature_extraction.ipynb.

The networks have ImageNet weights, not the weights trained on canola (section 2.11). The maps
are the outputs of the first layer: 'layer1' of ResNet-34 (125 x 125 px) and 'features.0' of
VGG-16 (500 x 500 px).
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
import matplotlib.pyplot as plt
import torch
from torchvision.models import ResNet34_Weights, VGG16_Weights, resnet34, vgg16
from torchvision.models.feature_extraction import create_feature_extractor

from canola_seg.data import load

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--tiles", type=Path, required=True)
p.add_argument("--out", type=Path, default=Path("figures"))
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)


def extractor(model, layer):
    # The original notebook did not call .eval(). ResNet-34 was therefore in training mode and its
    # batch normalisation used the statistics of the tile. train() keeps that behaviour.
    net = create_feature_extractor(model.train(), return_nodes={layer: "maps"})

    def run(tile):
        rgb = load(a.tiles / f"{tile}.png")
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            return rgb, net(x)["maps"][0].numpy()
    return run


resnet = extractor(resnet34(weights=ResNet34_Weights.IMAGENET1K_V1), "layer1")
vgg = extractor(vgg16(weights=VGG16_Weights.IMAGENET1K_V1), "features.0")


def draw(ax, image, title=None):
    ax.imshow(image, cmap="viridis")
    ax.set(xticks=[], yticks=[])
    if title:
        ax.set_title(title, fontsize=10)


def first_twenty(rgb, maps, out):
    """The tile, then feature maps 1 to 20 in four rows of five."""
    fig, axs = plt.subplots(4, 6, figsize=(25, 15))
    for r in range(4):
        draw(axs[r, 0], rgb, "Base Image" if r == 0 else None)
        for c in range(5):
            i = r * 5 + c
            draw(axs[r, c + 1], maps[i], f"Index: {i + 1}/{len(maps)}")
    fig.savefig(out, dpi=100, bbox_inches="tight")
    print(out)


first_twenty(*resnet("YC_IMG_33_image_2"), a.out / "figure6.png")
first_twenty(*vgg("YC_IMG_114_image_13"), a.out / "figure7.png")

# Figure 8: tile and the VGG-16 feature maps (numbered from 1) that were selected by eye.
SELECTED = [("A8t1_image_11", [17, 29, 49]), ("B7t1_image_8", [17, 29, 49]),
            ("YC_IMG_114_image_13", [29, 39, 49]), ("YC_IMG_33_image_2", [29, 39, 49])]
fig, axs = plt.subplots(4, 4, figsize=(20, 21))
for r, (tile, indices) in enumerate(SELECTED):
    rgb, maps = vgg(tile)
    draw(axs[r, 0], rgb, "Base Image" if r == 0 else None)
    for c, i in enumerate(indices):
        draw(axs[r, c + 1], maps[i - 1], f"Features.0:(500x500), {i}/{len(maps)}")
fig.savefig(a.out / "figure8.png", dpi=100, bbox_inches="tight")
print(a.out / "figure8.png")
