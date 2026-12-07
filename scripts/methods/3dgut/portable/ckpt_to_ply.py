#!/usr/bin/env python
"""Export a 3dgrut checkpoint (ckpt_*.pt) to a standard 3DGS PLY (INRIA layout) without re-training.

usage (GPU node, from the 3dgrut source dir):  python ckpt_to_ply.py <ckpt.pt> <out.ply>
Uses the repo's own PLYExporter (the same code as `export_ply.enabled=true` at the end of training).
"""
import sys

import torch
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l], replace=True)

from threedgrut.model.model import MixtureOfGaussians  # noqa: E402

ckpt_path, ply_path = sys.argv[1], sys.argv[2]
checkpoint = torch.load(ckpt_path, weights_only=False)
conf = checkpoint["config"]
model = MixtureOfGaussians(conf)
model.init_from_checkpoint(checkpoint, setup_optimizer=False)
model.export_ply(ply_path)
print(f"step {checkpoint['global_step']}: wrote {model.num_gaussians} Gaussians to {ply_path}")
