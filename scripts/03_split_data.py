"""Step 3 (section 2.6): 10% holdout and five folds. Was Holdout_training_split.ipynb.

Writes a JSON file with the holdout tiles and five folds that do not overlap. The original
split had no random seed and was not published, so this is a new split. The 12 tiles of
Figure 5 are always put in the holdout set.
"""
import argparse
import json
import random
from pathlib import Path

import _path  # noqa: F401

from canola_seg.data import FIGURE5_TILES, list_tiles, photo_of


def split(names, by_photo=False, holdout_fraction=0.1, n_folds=5, seed=33):
    """Return (holdout, folds). With by_photo, all tiles of one photo stay in the same set."""
    group = photo_of if by_photo else (lambda n: n)
    rng = random.Random(seed)
    groups = {}
    for n in sorted(names):
        groups.setdefault(group(n), []).append(n)

    fixed = {group(f"{t}.png") for tiles in FIGURE5_TILES.values() for t in tiles} & set(groups)
    rest = sorted(set(groups) - fixed)
    rng.shuffle(rest)
    target = int(len(names) * holdout_fraction)
    holdout = [n for g in sorted(fixed) for n in groups[g]]
    while len(holdout) < target:
        holdout += groups[rest.pop()]
    folds = [[] for _ in range(n_folds)]
    for g in rest:                       # put each group in the smallest fold
        min(folds, key=len).extend(groups[g])
    return sorted(holdout), [sorted(f) for f in folds]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiles", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("data/splits.json"))
    p.add_argument("--seed", type=int, default=33)
    p.add_argument("--by-photo", action="store_true",
                   help="keep all tiles of a photo in one set (recommended for new work; "
                        "the paper split single tiles)")
    a = p.parse_args()
    holdout, folds = split([t.name for t in list_tiles(a.tiles)], a.by_photo, seed=a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"seed": a.seed, "by_photo": a.by_photo,
                                 "holdout": holdout, "folds": folds}, indent=1))
    print(f"holdout {len(holdout)}, training {sum(map(len, folds))}, "
          f"folds {[len(f) for f in folds]} -> {a.out}")


if __name__ == "__main__":
    main()
