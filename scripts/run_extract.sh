#!/bin/bash
cd /scratch/htc/skhawari/medtech_or/scripts
PY=/scratch/htc/skhawari/envs/medtech/tools/bin/python
$PY -c "from common import VIDEOS; print('\n'.join(VIDEOS))" | xargs -P 14 -I{} $PY extract_frames.py {}
