#!/usr/bin/env python
"""Regenerate portable/train.sh and the helper copies from run_full.sh so that both stay identical in logic."""
import os, re, shutil, sys
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rf = sys.argv[1] if len(sys.argv) > 1 else here + "/run_full.sh"
s = open(rf).read()
a = s.index("ENV=/scratch"); b = s.index("MAX_STEPS=${MAX_STEPS:-30000}")
env_block = '''HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=$(readlink -f "${REPO_DIR:-$HERE/PGSR}")                                  # patched PGSR checkout, see INSTALL.md
[ -f "$SRC/train.py" ] || { echo "PGSR not found at $SRC: set REPO_DIR"; exit 1; }
python -c "import torch, diff_plane_rasterization, simple_knn, pytorch3d, open3d" || { echo "activate the PGSR environment first (INSTALL.md)"; exit 1; }
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg                                      # TORCH_HOME is left as it is (LPIPS weights, INSTALL.md)
export PGSR_LOAD_THREADS=${LOAD_THREADS:-8}
export PGSR_SRC=$SRC                                                          # read by scripts/mesh_export.py

'''
s = s[:a] + env_block + s[b:]
s = s.replace("bash run_full.sh <DS> <OUT>", "bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>")
s = s.replace("usage: bash run_full.sh <DS> <OUT>", "usage: bash train.sh <DATASET_DIR>/train_2mp <OUT_DIR>")
s = s.replace("=== PGSR run_full ", "=== PGSR train.sh ")
s = s.replace("# Env overrides:", "# The Python environment must already be active; REPO_DIR = patched PGSR checkout (default: PGSR/ next to this script).\n# Env overrides:")
assert "/scratch" not in s, [l for l in s.split("\n") if "/scratch" in l]
open(here + "/portable/train.sh", "w").write(s)
for f in ("prep_dataset.py", "mesh_export.py", "export_ply.py", "check_export.py"):
    shutil.copy(here + "/scripts/" + f, here + "/portable/scripts/" + f)
shutil.copy(here + "/local_changes.diff", here + "/portable/local_changes.diff")
print("portable/train.sh written from", rf)
