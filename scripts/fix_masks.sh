#!/bin/bash
# Regenerate all masks after a manual correction of aligned/openings.json; images are not touched.
set -euo pipefail
W=/scratch/htc/skhawari/medtech_or; DS=$W/or_dataset_v1; PY=/scratch/htc/skhawari/envs/medtech/tools/bin/python
export MPLCONFIGDIR=/scratch/htc/skhawari/envs/medtech/tmp_build/mpl
cd $W/scripts; stamp(){ echo "[$(date +%T)] $*"; }
rm -rf $DS/masks $DS/undistorted/masks $DS/train_2mp/masks; mkdir -p $DS/masks
stamp masks;        $PY make_masks.py $DS/aligned $DS/masks $DS/meta/manual_masks.json
stamp "export model"; $PY export_dataset.py $DS/aligned model
stamp "undistorted masks"; $PY export_dataset.py $DS/aligned post
stamp "2 MP model";  $PY export_dataset.py $DS/aligned fit model
stamp "2 MP masks";  $PY - <<'PYEOF'
import os, cv2, numpy as np, pycolmap
DS = "/scratch/htc/skhawari/medtech_or/or_dataset_v1"; U = DS + "/undistorted"; F = DS + "/train_2mp"
und = pycolmap.Reconstruction(U + "/sparse/0"); n = 0
fac = {cid: max(1, int(round(max(c.width, c.height) / 1920.0))) for cid, c in und.cameras.items()}
for im in und.images.values():
    c = und.cameras[im.camera_id]; sz = (int(round(c.width / fac[im.camera_id])), int(round(c.height / fac[im.camera_id])))
    mp = U + "/masks/" + os.path.splitext(im.name)[0] + ".png"
    if not os.path.exists(mp): continue
    op = F + "/masks/" + os.path.splitext(im.name)[0] + ".png"; os.makedirs(os.path.dirname(op), exist_ok=True)
    cv2.imwrite(op, (cv2.resize(cv2.imread(mp, 0), sz, interpolation=cv2.INTER_AREA) > 254).astype(np.uint8) * 255, [cv2.IMWRITE_PNG_BILEVEL, 1]); n += 1
print("train_2mp masks:", n)
PYEOF
stamp "eval pack";  $PY export_eval_pack.py $DS
$PY gate.py $DS glomap | tail -3
stamp done
