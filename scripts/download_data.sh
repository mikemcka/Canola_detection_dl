#!/bin/bash
# Download the published tiles (2.4 GB) from figshare to data/holdout_training_set.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
zip=data/canola_detection_dataset.zip
curl -L --fail --retry 3 -o "$zip" https://ndownloader.figshare.com/files/42926920
echo "7bcf02f86ba74c3307fe3d644aee77d0  $zip" | md5sum -c -
unzip -q -n "$zip" -d data
echo "$(ls data/holdout_training_set/*_image_*.png | wc -l) image tiles (expected 4221)"
