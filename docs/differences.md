# Differences between the original code, the published data and the paper

Measured on the published dataset (4,221 tiles) and the original code (commit `5be06fc`).

## Published masks

**Class values.** Section 2.6 of the paper and the original `codes.txt` give canola = 1 and weeds = 2. In the
published masks, canola = 2 and other plants = 1, as in Figures 2 and 5. The names were not used in training or
scoring, so this does not change the results of the paper.

**Canola edges.** The masks appear to have been reduced to 50% by averaging pixel values (`cv2.INTER_AREA` in
`resize_images.ipynb`). The average of soil (0) and canola (2) is 1, the value for other plants. The published masks have the
pattern that this causes: in a random sample of 400 tiles, 54% of the pixels that touch canola have the value 1,
and 53% in a simulated mask that had no other plants before averaging. About 12% of all pixels with the value 1 in the
sample are thin lines along canola edges. All models were trained and scored with these masks.
`02_cut_tiles.py` uses nearest-neighbour reduction, which does not mix classes.

## Training

**Holdout set.** 3,799 images (abstract) is the size of the training set: 4,221 tiles minus a 10% holdout of 422.
Single tiles were assigned at random, so tiles of the same photo are in both the training set and the holdout set.
The scores therefore do not show how a model performs on new photos. `03_split_data.py --by-photo` keeps all tiles
of a photo in one set.

**Folds.** The paper describes five separate folds. The script that made the folds for the models in the paper was not
kept, so the tiles in each fold are not known. The repository had two other versions of the split:

- `Holdout_training_split.ipynb` makes five lists for the 224 px tiles.
- `unet_testing.ipynb` copies an earlier set of tiles into five folders (`kfold/0` to `kfold/4`).

In both versions, each fold contains the training part and the validation part, that is, every tile. With such lists, the
training scripts use each tile four times for training and also use all tiles for validation, so early stopping and the
choice of the best epoch are based on tiles that the model was trained on. `unet_testing.ipynb` also reads a later set
of folders (`split/split_0` to `split/split_4`); the script that made them was not kept. The holdout tiles were
separated before the folds were made, so this does not put holdout tiles in the training set. `03_split_data.py` makes
five folds that do not overlap. `04_train.py --as-published` uses the lists of the original split notebook.

**Settings.** The paper and the original training scripts give different values. `04_train.py` uses the values of
the scripts.

| Setting | Paper | Original scripts |
|---|---|---|
| Batch size, ResNet-18 and ResNet-34 | 4 | 5 |
| Batch size, VGG-16 | 3 | 2 |
| Early stopping patience | 3 epochs | 5 epochs |

**VGG-16.** The model is a U-Net with a VGG-16 encoder with batch normalisation (`vgg16_bn`). Table 1 has the scores
of the model trained on 500 px tiles that were reduced to 224 px during loading. The scores of a second model,
trained on tiles that were cut at 224 px, are in `results/not_in_paper/`.

## Scores in Table 1

**Mean of three classes.** The caption of Table 1 says that the scores are for the canola class. The original code
calculates the mean of soil, other plant and canola. `05_evaluate.py` writes this mean and also the scores of each
class.

**VGG-16 labels.** For VGG-16, the masks were reduced from 500 to 224 px with Lanczos interpolation, which mixes class
values at edges. With these labels, a prediction equal to the correctly reduced mask gets a mean IoU of only 0.86
(T1), 0.86 (T2) and 0.84 (York), not 1.0. The ResNet scores do not have this limit. Part of the difference between
VGG-16 and ResNet in Table 1 can come from the labels. `05_evaluate.py` uses nearest-neighbour reduction.

**Rounding.** `table1.py` uses the unrounded scores in `results/paper/`. Five cells differ by 0.01 from the printed
table: ResNet-34 T2 Miling IoU (0.77, printed 0.76), and in the bottom row ResNet-18 recall (0.86, printed 0.87),
ResNet-34 recall (0.88, printed 0.87), VGG-16 precision (0.81, printed 0.80) and VGG-16 F1 (0.81, printed 0.80).

**IoU in the training log.** The original scripts used the fastai metric `JaccardCoeff`, which is for two classes and
gives values above 1 with three classes. It was only written to the training log. `04_train.py` uses
`JaccardCoeffMulti`.

## Feature maps (Figures 6 to 8)

The networks have ImageNet weights and were not trained on canola, as section 2.11 of the paper says. The maps are
the outputs of the first layer; they are not the output of a self-attention layer. ResNet-34 was in training mode, so its batch
normalisation used the statistics of the tile. `figures6_7_8.py` keeps this so that Figure 6 is the same as in the paper.

## Vegetation index

The original code converted CIVE to `uint8`. Negative values (plants) wrapped to high values, and the Otsu threshold
separated them from soil. This depends on the processor. `canola_seg/masks.py` calculates the wrap explicitly. On
three photos joined from the published tiles, it gives the same plant / soil label as the published masks for 97% to 99%
of the pixels.
