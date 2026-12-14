#!/usr/bin/env bash
# Download the six SE(3) benchmark graphs (.g2o) from the SE-Sync repository.
#   bash scripts/accel/fetch_datasets.sh [DATA_DIR]      (default: ./data/se_sync)
set -euo pipefail
DATA_DIR="${1:-${DATA_DIR:-data/se_sync}}"
mkdir -p "$DATA_DIR"
BASE=https://raw.githubusercontent.com/david-m-rosen/SE-Sync/master/data
for ds in sphere2500 torus3D grid3D parking-garage cubicle rim; do
  if [[ -s "$DATA_DIR/$ds.g2o" ]]; then echo "have $DATA_DIR/$ds.g2o"; continue; fi
  echo "fetch $ds.g2o"; curl -fsSL "$BASE/$ds.g2o" -o "$DATA_DIR/$ds.g2o"
done
ls -l "$DATA_DIR"
