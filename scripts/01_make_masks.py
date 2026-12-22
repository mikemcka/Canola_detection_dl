"""Step 1 (section 2.4): photos + COCO polygons -> full-size masks. Was improcessing.ipynb.

Needs the full-size photos and the makesense.ai COCO files, which are not in the figshare dataset.
"""
import argparse
import json
from pathlib import Path

import _path  # noqa: F401
import pandas as pd
from PIL import Image

from canola_seg.data import load
from canola_seg.masks import class_mask, plant_mask, polygon_mask

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--photos", type=Path, required=True, help="folder of RGB photos")
p.add_argument("--labels", type=Path, required=True, help="COCO JSON file with canola polygons")
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

coco = json.loads(a.labels.read_text())
rows = []
for item in coco["images"]:
    photo = a.photos / item["file_name"]
    if not photo.exists():
        print(f"missing photo: {photo}")
        continue
    rgb = load(photo)[..., :3]
    plants, threshold = plant_mask(rgb)
    mask = class_mask(plants, polygon_mask(rgb.shape[:2], coco, item["id"]))
    Image.fromarray(rgb).save(a.out / f"{photo.stem}_image.png")
    Image.fromarray(mask).save(a.out / f"{photo.stem}_mask.png")
    rows.append({"photo": photo.stem, "otsu_threshold": threshold})
pd.DataFrame(rows).to_csv(a.out / "otsu_threshold.csv", index=False)
print(f"{len(rows)} masks written to {a.out}")
