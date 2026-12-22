"""Tests on synthetic data. Run from the repository root: python -m pytest"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score, jaccard_score, precision_score, recall_score

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

from canola_seg.data import FIGURE5_TILES, dataset_of, mask_path, photo_of  # noqa: E402
from canola_seg.masks import class_mask, plant_mask, polygon_mask  # noqa: E402
from canola_seg.metrics import per_class_scores, resize_labels, table1_scores  # noqa: E402

split = importlib.import_module("03_split_data").split
cut = importlib.import_module("02_cut_tiles").cut


def test_names():
    assert photo_of("YC_IMG_35_image_4.png") == "YC_IMG_35"
    assert dataset_of("A8t1_prediction_11.png") == "T1_Miling_ARG"
    assert mask_path("x/E10t2_image_7.png").name == "E10t2_mask_7.png"


def test_scores_match_scikit_learn():
    rng = np.random.default_rng(0)
    truth, pred = rng.integers(0, 3, (2, 50, 50))
    pred[pred == 2] = 0  # one class is never predicted
    expected = [f(truth.ravel(), pred.ravel(), average=None, zero_division=0, labels=range(3))
                for f in (precision_score, recall_score, jaccard_score, f1_score)]
    assert np.allclose(per_class_scores(truth, pred), expected)


def test_table1_mean_counts_absent_class_as_zero():
    soil_only = np.zeros((10, 10), int)
    assert table1_scores([per_class_scores(soil_only, soil_only)])["jaccard"] == pytest.approx(1 / 3)


def test_plants_and_canola():
    rgb = np.full((20, 20, 3), (120, 100, 80), np.uint8)
    rgb[5:15, 5:15] = (60, 140, 50)
    plants, _ = plant_mask(rgb)
    assert plants[10, 10] == 1 and plants[0, 0] == 0 and plants.sum() == 100
    coco = {"annotations": [{"image_id": 1, "segmentation": [[0, 0, 9, 0, 9, 19, 0, 19]]}]}
    mask = class_mask(plants, polygon_mask((20, 20), coco, 1))
    assert (mask[10, 7], mask[10, 12], mask[0, 0]) == (2, 1, 0)


def test_cut_order_and_padding():
    a = np.arange(1, 5).repeat(2).reshape(1, 8).repeat(5, axis=0)  # 5 x 8
    tiles = list(cut(a, 3))
    assert len(tiles) == 2 * 3 and all(t.shape == (3, 3) for t in tiles)
    assert (tiles[1] == a[:3, 3:6]).all() and tiles[-1][2].sum() == 0


@pytest.mark.parametrize("by_photo", [False, True])
def test_split_has_no_overlap(by_photo):
    names = [f"YC_IMG_{p}_image_{t}.png" for p in range(100, 180) for t in range(15)]
    holdout, folds = split(names, by_photo)
    assert sorted(holdout + sum(folds, [])) == sorted(names)
    fig5 = {f"{t}.png" for v in FIGURE5_TILES.values() for t in v} & set(names)
    assert fig5 and fig5 <= set(holdout)
    if by_photo:
        sets = [{photo_of(n) for n in s} for s in [holdout, *folds]]
        assert sum(map(len, sets)) == len(set.union(*sets))


def test_nearest_resize_makes_no_new_class():
    mask = np.zeros((500, 500), np.uint8)
    mask[100:333, 77:401] = 2
    assert set(np.unique(resize_labels(mask, (224, 224)))) == {0, 2}
    assert 1 in resize_labels(mask, (224, 224), as_published=True)
