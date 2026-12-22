"""Segmentation metrics (paper section 2.9 and Table 1)."""
import numpy as np
from PIL import Image

METRICS = ["precision", "recall", "jaccard", "macrof1"]


def per_class_scores(truth, pred, n_classes=3):
    """Array (metric, class) for one tile. A score with a zero denominator is 0."""
    cm = np.bincount(truth.ravel().astype(int) * n_classes + pred.ravel().astype(int),
                     minlength=n_classes ** 2).reshape(n_classes, n_classes)
    tp, true_n, pred_n = np.diag(cm), cm.sum(1), cm.sum(0)

    def ratio(a, b):
        return np.divide(a, b, out=np.zeros(n_classes), where=b > 0)

    return np.stack([ratio(tp, pred_n), ratio(tp, true_n),
                     ratio(tp, true_n + pred_n - tp), ratio(2 * tp, true_n + pred_n)])


def table1_scores(scores):
    """Table 1 value: mean over all tiles and all three classes.

    scores has the shape (tile, metric, class). As in the original code, a tile is left out
    of a metric only if all three classes score 0.
    """
    scores = np.asarray(scores)
    out = {}
    for i, name in enumerate(METRICS):
        s = scores[:, i]
        s = s[(s != 0).any(axis=1)]
        out[name] = float(s.mean()) if len(s) else 0.0
    return out


def resize_labels(mask, size, as_published=False):
    """Resize a label mask. The original code used Lanczos, which mixes class values at edges."""
    if mask.shape == size:
        return mask
    method = Image.LANCZOS if as_published else Image.NEAREST
    return np.array(Image.fromarray(mask).resize((size[1], size[0]), method))
