#!/bin/bash
# Fit a model reconstructed from the (full-resolution) database to the 2 MP images, and colour its points from them.
# usage: bash colmap/make_2mp_model.sh <model_in> <model_out>
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
python "$R/scripts/rescale_model.py" "$1" "$2"
colmap color_extractor --image_path "$R/images_2mp" --input_path "$2" --output_path "$2"
