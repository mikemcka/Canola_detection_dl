"""Step 4 (sections 2.7, 2.8, 2.10): train one model on one fold, then predict the holdout tiles.

Was unet18_topaz.py, unet34_topaz.py and unetvgg_topaz.py. Run it for folds 0 to 4.
"""
import argparse
import json
import time
from pathlib import Path

import _path  # noqa: F401
import numpy as np
import torch
from fastai.callback.all import CSVLogger, EarlyStoppingCallback, SaveModelCallback
from fastai.vision.all import (Adam, DataBlock, DiceLoss, DiceMulti, ImageBlock, IndexSplitter,
                               JaccardCoeffMulti, MaskBlock, aug_transforms, set_seed, unet_learner)
from PIL import Image
from torchvision.models import resnet18, resnet34, vgg16_bn

from canola_seg.data import CLASS_NAMES, mask_path

# Values from the original training scripts: (encoder, input size, batch size)
MODELS = {"resnet18": (resnet18, 500, 5), "resnet34": (resnet34, 500, 5), "vgg16": (vgg16_bn, 224, 2)}

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", choices=MODELS, required=True)
p.add_argument("--fold", type=int, choices=range(5), required=True, help="validation fold")
p.add_argument("--tiles", type=Path, required=True)
p.add_argument("--splits", type=Path, default=Path("data/splits.json"))
p.add_argument("--out", type=Path, default=Path("runs"))
p.add_argument("--epochs", type=int, default=200, help="maximum; early stopping usually ends sooner")
p.add_argument("--patience", type=int, default=5)
p.add_argument("--batch-size", type=int)
p.add_argument("--workers", type=int, default=4)
p.add_argument("--seed", type=int, default=33)
p.add_argument("--limit", type=int, help="use only this many tiles per set (quick test)")
p.add_argument("--as-published", action="store_true",
               help="use every training tile four times for training and once for validation, "
                    "as the fold lists of the original split notebook do")
a = p.parse_args()

encoder, size, batch_size = MODELS[a.model]
splits = json.loads(a.splits.read_text())
paths = [[a.tiles / n for n in fold][:a.limit] for fold in splits["folds"]]
holdout = [a.tiles / n for n in splits["holdout"]][:a.limit]
if a.as_published:
    everything = sum(paths, [])
    train, valid = everything * 4, everything
else:
    train, valid = sum((f for i, f in enumerate(paths) if i != a.fold), []), paths[a.fold]

run = a.out / a.model / f"fold{a.fold}"
(run / "predictions").mkdir(parents=True, exist_ok=True)
set_seed(a.seed)
start = time.time()

dls = DataBlock(
    blocks=(ImageBlock, MaskBlock(CLASS_NAMES)),
    get_y=mask_path,
    splitter=IndexSplitter(range(len(train), len(train) + len(valid))),
    batch_tfms=aug_transforms(do_flip=True, flip_vert=True, max_rotate=30.0, min_zoom=1.0,
                              max_zoom=1.5, max_lighting=0.5, max_warp=0.2, p_affine=0.75,
                              p_lighting=0.75, size=size, mode="bilinear", pad_mode="reflection",
                              align_corners=True, batch=False, min_scale=1.0),
).dataloaders(train + valid, path=run, bs=a.batch_size or batch_size, num_workers=a.workers)
print(f"{a.model} fold {a.fold}: {len(dls.train_ds)} training and {len(dls.valid_ds)} validation tiles, "
      f"device {dls.device}")

learn = unet_learner(dls, encoder, n_out=3, self_attention=True, normalize=True, pretrained=True,
                     loss_func=DiceLoss(), opt_func=Adam, metrics=[DiceMulti(), JaccardCoeffMulti()],
                     path=run, model_dir=".")
with learn.no_bar():
    learn.fine_tune(a.epochs, base_lr=0.001, cbs=[
        CSVLogger(fname="history.csv"),
        EarlyStoppingCallback(monitor="dice_multi", min_delta=0.001, patience=a.patience),
        SaveModelCallback(monitor="valid_loss", fname="best")])
print(f"trained in {(time.time() - start) / 60:.1f} min")

# SaveModelCallback has loaded the best weights again. Predict the holdout tiles.
learn.model.eval()
dl = dls.test_dl(holdout)
i = 0
with torch.no_grad():
    for (x,) in dl:
        for pred in learn.model(x).argmax(dim=1).cpu().numpy().astype(np.uint8):
            name = holdout[i].name.replace("_image_", "_prediction_")
            Image.fromarray(np.asarray(pred)).save(run / "predictions" / name)
            i += 1
assert i == len(holdout)
print(f"{i} predictions written to {run / 'predictions'}")
