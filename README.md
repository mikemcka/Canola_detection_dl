# Canola segmentation with deep learning

Code for the paper:

> Mckay M, Danilevicz MF, Ashworth MB, Rocha RL, Upadhyaya SR, Bennamoun M, Edwards D (2024).
> Focus on the Crop Not the Weed: Canola Identification for Precision Weed Management Using Deep Learning.
> *Remote Sensing* 16(11), 2041. https://doi.org/10.3390/rs16112041

U-Net models with ResNet-18, ResNet-34 and VGG-16 encoders label each pixel of an RGB field photo as
soil, canola or other plant.

Dataset: 4,221 image tiles (500 x 500 px) with masks, https://doi.org/10.6084/m9.figshare.24448516

| Mask value | Class | Colour in the figures |
|---|---|---|
| 0 | soil | black |
| 1 | other plant | blue-green |
| 2 | canola | orange |

## Figures and tables

| Paper | Command | Needs |
|---|---|---|
| Table 1 | `python scripts/table1.py` | nothing (uses `results/paper/`) |
| Figure 2 | `python scripts/figure2.py --tiles data/holdout_training_set` | dataset |
| Figure 5 | `python scripts/figure5.py --tiles data/holdout_training_set --predictions runs/resnet34/fold0/predictions` | dataset and a trained model |
| Figures 6, 7, 8 | `python scripts/figures6_7_8.py --tiles data/holdout_training_set` | dataset |

Figures 1, 3 and 4 are drawings and have no code.

The trained models and the holdout list of the paper were not published. Figure 5 and new Table 1 values
therefore need new training, and the results will not be identical to the paper. Without `--predictions`,
`figure5.py` draws the RGB and ground truth rows only.

## Install

Conda:

```bash
conda env create -f env/environment.yml
conda activate canola-seg
```

Or Apptainer:

```bash
apptainer build canola.sif env/canola.def
apptainer exec --nv -B "$PWD" canola.sif python scripts/table1.py
```

`env/requirements.lock.txt` lists the exact version of every package. The package versions used for the paper
were not recorded; these are newer versions that were tested with this code.

## Run

```bash
bash scripts/download_data.sh                                   # 2.4 GB
python scripts/03_split_data.py --tiles data/holdout_training_set
python scripts/04_train.py --model resnet34 --fold 0 --tiles data/holdout_training_set   # GPU; folds 0 to 4
python scripts/05_evaluate.py --model resnet34 --tiles data/holdout_training_set
python scripts/table1.py --results results/new                  # after all three models
```

`slurm/train.sbatch` runs the five folds as a Slurm job array.

| Script | Paper section | Original file |
|---|---|---|
| `01_make_masks.py` | 2.4 | `improcessing.ipynb` |
| `02_cut_tiles.py` | 2.5 | `resize_images.ipynb` |
| `03_split_data.py` | 2.6 | `Holdout_training_split.ipynb` |
| `04_train.py` | 2.7, 2.8, 2.10 | `unet18_topaz.py`, `unet34_topaz.py`, `unetvgg_topaz.py` |
| `05_evaluate.py`, `table1.py`, `figure2.py`, `figure5.py` | 2.9, 3.1, 3.2 | `Metrics_plots.ipynb` |
| `figures6_7_8.py` | 2.11, 3.3 | `Feature_extraction.ipynb` |

Steps 1 and 2 need the full-size photos and the COCO label files, which are not in the figshare dataset.
Start at step 3 to use the published tiles.

The original files are in commit
[`5be06fc`](https://github.com/mikemcka/Canola_detection_dl/tree/5be06fc).

## Corrections

- **Class values:** in the published masks, canola is 2 and other plants are 1. Section 2.6 of the paper gives these
  two values the other way around.
- **Table 1:** the scores are the mean of soil, other plant and canola, not the scores of canola only.
  `05_evaluate.py` also writes the scores of each class.
- **Number of images:** 3,799 is the number of training tiles. The dataset has 4,221 tiles from 310 photos.
- **Holdout set:** single tiles were held out, so tiles of one photo can be in both the training set and the holdout
  set. For new work, use `03_split_data.py --by-photo`.
- **Mask resizing:** the original code averaged class values when it reduced the masks. Some canola edges in the
  published masks are therefore labelled as other plant, and the VGG-16 scores in Table 1 are affected. The scripts now
  use nearest-neighbour resizing.
- **Folds:** the script that made the folds of the paper was not kept. `03_split_data.py` makes five new folds that do
  not overlap.
- **Training settings:** the original scripts used batch sizes of 5 (ResNet) and 2 (VGG-16) and stopped after 5 epochs
  without improvement. `04_train.py` uses these values.

The option `--as-published` of steps 2, 4 and 5 uses the method of the original code.

## Tests

```bash
python -m pytest
```

## Licence

The code has the MIT licence (see [LICENSE](LICENSE)). The licence does not cover the figshare dataset.
