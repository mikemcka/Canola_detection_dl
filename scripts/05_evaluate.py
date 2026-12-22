"""Step 5 (section 2.9): score the holdout predictions of all folds. Was Metrics_plots.ipynb.

Writes <out>/<model>.csv with the Table 1 metrics (mean of the three classes) and
<out>/<model>_per_class.csv with the same metrics for each class.
"""
import argparse
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import pandas as pd

from canola_seg.data import CLASS_NAMES, DATASETS, dataset_of, load
from canola_seg.metrics import METRICS, per_class_scores, resize_labels, table1_scores

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", required=True)
p.add_argument("--tiles", type=Path, required=True)
p.add_argument("--runs", type=Path, default=Path("runs"))
p.add_argument("--out", type=Path, default=Path("results/new"))
p.add_argument("--as-published", action="store_true",
               help="resize labels with Lanczos, as the original code did (changes VGG-16 only)")
a = p.parse_args()

scores = {d: [] for d in DATASETS}
files = sorted((a.runs / a.model).glob("fold*/predictions/*.png"))
if not files:
    raise SystemExit(f"No predictions in {a.runs / a.model}")
for f in files:
    pred = load(f)
    truth = load(a.tiles / f.name.replace("_prediction_", "_mask_"))
    scores[dataset_of(f.name)].append(
        per_class_scores(resize_labels(truth, pred.shape, a.as_published), pred))
scores = {d: np.array(s) for d, s in scores.items() if s}

a.out.mkdir(parents=True, exist_ok=True)
table = pd.DataFrame({d: table1_scores(s) for d, s in scores.items()}).T
table.to_csv(a.out / f"{a.model}.csv")
rows = [{"dataset": d, "class": c, **dict(zip(METRICS, s.mean(axis=0)[:, k]))}
        for d, s in scores.items() for k, c in enumerate(CLASS_NAMES)]
pd.DataFrame(rows).to_csv(a.out / f"{a.model}_per_class.csv", index=False)
print(f"{len(files)} predictions scored\n{table.round(3)}")
