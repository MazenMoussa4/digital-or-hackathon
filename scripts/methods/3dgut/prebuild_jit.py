#!/usr/bin/env python
"""Build the run-time JIT plugins of 3dgrut (lib3dgut_cc for the given config, lib_mcmc_cc) into TORCH_EXTENSIONS_DIR.

Run from the 3dgrut source dir with the environment active. Needs no GPU for compiling; the final import of the plugin
fails without the NVIDIA driver (libcuda.so.1), which is reported and harmless: the build stays cached.
usage: python prebuild_jit.py [hydra overrides ...]
"""
import os
import sys

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l], replace=True)
import threedgrut  # noqa: E402
import threedgrut.utils.misc  # noqa: F401,E402  (registers the div/eq resolvers)

src = os.path.abspath(os.path.join(os.path.dirname(threedgrut.__file__), ".."))  # the 3dgrut checkout
with initialize_config_dir(config_dir=os.path.join(src, "configs"), version_base=None):
    conf = compose(config_name="apps/colmap_3dgut_mcmc.yaml", overrides=["path=/nonexistent"] + sys.argv[1:])

for name, build in (
    ("lib3dgut_cc", lambda: __import__("threedgut_tracer.setup_3dgut", fromlist=["x"]).setup_3dgut(conf)),
    ("lib_mcmc_cc", lambda: __import__("threedgrut.strategy.src.setup_mcmc", fromlist=["x"]).setup_mcmc()),
):
    try:
        build()
        print(f"[prebuild] {name}: built and loaded")
    except ImportError as e:
        print(f"[prebuild] {name}: built, load failed (expected without GPU driver): {e}")
