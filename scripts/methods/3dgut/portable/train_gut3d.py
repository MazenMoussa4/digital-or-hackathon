#!/usr/bin/env python
"""Driver for 3DGUT + MCMC training (3dgrut) with validation log, best checkpoint, early stopping and PLY export.

Called by run_full.sh; run from the 3dgrut source directory:
    python train_gut3d.py <DS> <OUT> [extra hydra overrides ...]

It uses the unmodified upstream trainer (config apps/colmap_3dgut_mcmc.yaml) through a small subclass, so the
optimisation itself is exactly the repo's. Added around it:
  * validation on the explicit list every EVAL_EVERY steps and at the last step -> <OUT>/train_metrics.json
  * the checkpoint with the best validation PSNR is always kept
  * early stopping: at an evaluation at or after EARLY_STOP_AFTER (default: end of MCMC relocation/addition), stop if the
    validation PSNR improved by less than EARLY_STOP_MIN_DELTA dB (default 0.05) over the previous evaluation
  * export from the best checkpoint: <OUT>/export/model.ply (Inria 3DGS layout, dataset coordinates) and
    <OUT>/export/native/ (checkpoint + config)

Environment: MAX_STEPS (30000), EVAL_EVERY (2500), SAVE_EVERY (5000), MAX_GAUSSIANS (2000000), NUM_WORKERS (10),
EARLY_STOP_MIN_DELTA (0.05), EARLY_STOP_AFTER (unset = max of strategy.relocate/add end_iteration), EARLY_STOP (1).
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l], replace=True)

from threedgrut.export import PLYExporter  # noqa: E402
from threedgrut.trainer import Trainer3DGRUT  # noqa: E402
from threedgrut.utils.logger import logger  # noqa: E402
from threedgrut.utils.timer import CudaTimer  # noqa: E402


def env_int(name, default):
    return int(os.environ.get(name) or default)


class Trainer(Trainer3DGRUT):
    def __init__(self, conf, out_root, eval_every, min_delta, stop_after, early_stop):
        super().__init__(conf)
        self.out_root = out_root
        self.eval_every = eval_every
        self.min_delta = min_delta
        self.stop_after = stop_after
        self.early_stop = early_stop
        self.val_frequency = 10**12  # the built-in validation is replaced by evaluate() below
        self.history = []
        self.best = None  # dict(step, psnr, path)
        self.stop_reason = None
        self._last_eval_step = -1
        self._t0 = None

    # ---- evaluation, best checkpoint, early stopping -----------------------------------------------------------
    def _checkpoint_path(self, step):
        return os.path.join(self.tracking.output_dir, f"ours_{int(step)}", f"ckpt_{step}.pt")

    def evaluate(self):
        step = self.global_step
        metrics = self.run_validation_pass(self.conf)
        rec = dict(
            step=int(step),
            psnr=float(np.mean(metrics["psnr"])),
            ssim=float(np.mean(metrics["ssim"])),
            lpips=float(np.mean(metrics["lpips"])),
            elapsed_s=round(time.time() - self._t0, 1),
            num_gaussians=int(self.model.num_gaussians),
        )
        prev = self.history[-1] if self.history else None
        self.history.append(rec)
        self._last_eval_step = step
        with open(os.path.join(self.out_root, "train_metrics.json"), "w") as f:
            json.dump(self.history, f, indent=1)
        logger.info(f"EVAL: {json.dumps(rec)}")

        # GUT3D_TEST_KEEP_FIRST_BEST=1 is a test hook only: it keeps the first evaluation as "best" so that the
        # export-from-an-older-checkpoint path can be exercised in a short run.
        keep_first = os.environ.get("GUT3D_TEST_KEEP_FIRST_BEST") == "1" and self.best is not None
        if self.best is None or (rec["psnr"] > self.best["psnr"] and not keep_first):
            path = self._checkpoint_path(step)
            if not os.path.isfile(path):
                self.save_checkpoint()
            old = self.best
            self.best = dict(step=int(step), psnr=rec["psnr"], path=path)
            # drop the previous best unless it is one of the regular SAVE_EVERY checkpoints
            if old is not None and old["step"] not in set(self.conf.checkpoint.iterations) and os.path.isfile(old["path"]):
                os.remove(old["path"])
            logger.info(f"EVAL: new best validation PSNR {rec['psnr']:.3f} dB at step {step}")

        if self.early_stop and prev is not None and step >= self.stop_after and step < self.conf.n_iterations:
            gain = rec["psnr"] - prev["psnr"]
            if gain < self.min_delta:
                if not os.path.isfile(self._checkpoint_path(step)):
                    self.save_checkpoint()
                self.stop_reason = (
                    f"early stop at step {step}: validation PSNR changed by {gain:+.3f} dB since step {prev['step']} "
                    f"(< {self.min_delta} dB, densification ended at {self.stop_after})"
                )
                logger.info(f"EVAL: {self.stop_reason}")

    def run_train_pass(self, conf):
        metrics = []
        profilers = {
            name: CudaTimer(enabled=self.conf.enable_frame_timings)
            for name in ("inference", "backward", "build_as", "step_total")
        }
        if self.stop_reason is not None or self.global_step >= conf.n_iterations:
            return
        for _, batch in enumerate(self.train_dataloader):
            step = self.global_step
            if step >= conf.n_iterations:
                return
            if step > 0 and step % self.eval_every == 0 and step != self._last_eval_step:
                self.evaluate()
                if self.stop_reason is not None:
                    return
            self.run_train_iter(step, batch, profilers, metrics, conf)

    def run_training(self):
        self._t0 = time.time()
        super().run_training()

    # ---- end of training: last evaluation, export from the best checkpoint ------------------------------------
    def on_training_end(self):
        conf = self.conf
        run_dir = self.tracking.output_dir
        if self._last_eval_step != self.global_step:
            self.evaluate()
        self.save_checkpoint(last_checkpoint=True)
        last_step = int(self.global_step)
        self.teardown_dataloaders()

        best = self.best
        if best["step"] != last_step:
            logger.info(f"EXPORT: loading best checkpoint (step {best['step']}, {best['psnr']:.3f} dB)")
            checkpoint = torch.load(best["path"], weights_only=False)
            self.model.init_from_checkpoint(checkpoint, setup_optimizer=False)
            del checkpoint
        export_dir = os.path.join(self.out_root, "export")
        native_dir = os.path.join(export_dir, "native")
        os.makedirs(native_dir, exist_ok=True)
        ply_path = os.path.join(export_dir, "model.ply")
        PLYExporter().export(self.model, ply_path, dataset=None, conf=conf)

        native_ckpt = os.path.join(native_dir, "ckpt_best.pt")
        if os.path.exists(native_ckpt):
            os.remove(native_ckpt)
        src_ckpt = best["path"] if os.path.isfile(best["path"]) else os.path.join(run_dir, "ckpt_last.pt")
        try:
            os.link(src_ckpt, native_ckpt)
        except OSError:
            shutil.copy2(src_ckpt, native_ckpt)
        shutil.copy2(os.path.join(run_dir, "parsed.yaml"), os.path.join(native_dir, "config.yaml"))

        pos = self.model.get_positions().detach().cpu().numpy()
        try:
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
        except Exception:
            commit = "unknown"
        info = dict(
            method="3DGUT + MCMC (nv-tlabs/3dgrut, config apps/colmap_3dgut_mcmc.yaml)",
            source_commit=commit,
            dataset=str(conf.path),
            run_dir=run_dir,
            best_step=best["step"],
            best_val_psnr=best["psnr"],
            last_step=last_step,
            max_steps=int(conf.n_iterations),
            stopped_early=self.stop_reason is not None,
            stop_reason=self.stop_reason or f"reached the last step {last_step}",
            num_gaussians=int(pos.shape[0]),
            sh_degree=int(self.model.max_n_features),
            coordinates="dataset (COLMAP sparse/0) coordinates, no normalisation or re-orientation applied",
            positions_min=pos.min(0).round(4).tolist(),
            positions_max=pos.max(0).round(4).tolist(),
            positions_percentile_1_50_99=np.percentile(pos, [1, 50, 99], axis=0).round(4).tolist(),
            ply_layout="x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3 (pre-activation: logit opacity, "
            "log scale, wxyz quaternion), float32",
            reload="python render.py --checkpoint export/native/ckpt_best.pt --out-dir <dir>   or   "
            "python train.py --config-name apps/colmap_3dgut_mcmc.yaml path=<DS> resume=export/native/ckpt_best.pt",
            train_time_s=round(time.time() - self._t0, 1),
        )
        with open(os.path.join(native_dir, "export_info.json"), "w") as f:
            json.dump(info, f, indent=1)
        logger.info(f"EXPORT: {json.dumps(info)}")
        logger.info(f"EXPORT: wrote {ply_path} ({os.path.getsize(ply_path) / 1e6:.1f} MB)")


def main():
    ds, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    max_steps = env_int("MAX_STEPS", 30000)
    eval_every = env_int("EVAL_EVERY", 2500)
    save_every = env_int("SAVE_EVERY", 5000)
    saves = list(range(save_every, max_steps + 1, save_every))
    overrides = [
        f"path={ds}",
        f"out_dir={os.path.join(out, 'run')}",
        "experiment_name=",
        "dataset.downsample_factor=1",
        "dataset.val_list=sparse/0/test.txt",
        "dataset.mask_dir=masks",
        "dataset.normalize_world_space=false",
        "dataset.load_exif=false",
        f"n_iterations={max_steps}",
        "val_frequency=999999999",
        f"checkpoint.iterations=[{','.join(map(str, saves))}]",
        f"strategy.add.max_n_gaussians={env_int('MAX_GAUSSIANS', 2000000)}",
        f"num_workers={env_int('NUM_WORKERS', 10)}",
        "test_last=false",
        "writer.log_image_views=[]",  # upstream stacks these validation images for tensorboard, which fails for mixed image sizes
        "export_ply.enabled=false",
        "export_usd.enabled=false",
        "with_gui=false",
        "use_wandb=false",
    ] + sys.argv[3:]
    # upstream loader quirk: an image name containing the image folder name ("images") is truncated to its basename
    from threedgrut.datasets.utils import read_colmap_extrinsics_binary

    bad = [e.name for e in read_colmap_extrinsics_binary(os.path.join(ds, "sparse/0/images.bin")) if "images" in e.name]
    if bad:
        raise SystemExit(f"{len(bad)} COLMAP image names contain 'images' (e.g. {bad[0]}): not supported by the 3dgrut loader")
    config_dir = os.path.join(os.path.dirname(os.path.abspath(sys.modules["threedgrut"].__file__)), "..", "configs")
    with initialize_config_dir(config_dir=os.path.abspath(config_dir), version_base=None):
        conf = compose(config_name="apps/colmap_3dgut_mcmc.yaml", overrides=overrides)

    stop_after = os.environ.get("EARLY_STOP_AFTER")
    stop_after = (
        int(stop_after)
        if stop_after
        else int(max(conf.strategy.relocate.end_iteration, conf.strategy.add.end_iteration))
    )
    logger.info(
        f"3DGUT MCMC: max_steps={max_steps} eval_every={eval_every} save_every={save_every} "
        f"cap={conf.strategy.add.max_n_gaussians} early_stop_after={stop_after}"
    )
    os.makedirs(out, exist_ok=True)
    trainer = Trainer(
        conf,
        out_root=out,
        eval_every=eval_every,
        min_delta=float(os.environ.get("EARLY_STOP_MIN_DELTA") or 0.05),
        stop_after=stop_after,
        early_stop=(os.environ.get("EARLY_STOP") or "1") != "0",
    )
    trainer.run_training()


if __name__ == "__main__":
    main()
