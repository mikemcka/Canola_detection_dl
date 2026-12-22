"""Table 1: combine the per-model CSV files. Default input: the values used in the paper."""
import argparse
from pathlib import Path

import _path
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--results", type=Path, default=_path.REPO / "results/paper")
p.add_argument("--out", type=Path, help="CSV file to write (default: print only)")
a = p.parse_args()

models = {"ResNet-18": "resnet18", "ResNet-34": "resnet34", "VGG-16": "vgg16"}
short = {"precision": "Prec", "recall": "Rec", "jaccard": "IoU", "macrof1": "F1"}
table = pd.concat({name: pd.read_csv(a.results / f"{stem}.csv", index_col=0).rename(columns=short)
                   for name, stem in models.items()}, axis=1)
average = table.T.groupby(level=1, sort=False).mean().T
average.columns = pd.MultiIndex.from_product([["Models' average"], average.columns])
table = pd.concat([table, average], axis=1)
table.loc["Metrics average"] = table.mean()
print(table.round(2).to_string())
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(a.out)
