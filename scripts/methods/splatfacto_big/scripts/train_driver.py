#!/usr/bin/env python
"""ns-train with MedTech additions (same CLI as ns-train; the stock nerfstudio code is not modified, Trainer methods are
wrapped at run time in this process only):

  * frame check before the first step: the dataparser transform must be the identity with scale 1 and the training
    cameras must equal transforms.json, otherwise the run aborts (the PLYs would not be in the dataset frame);
  * validation on ALL validation images every SF_EVAL_EVERY steps (PSNR/SSIM/LPIPS) -> <SF_OUT>/train_metrics.json;
  * best validation PSNR -> <SF_OUT>/export/model.ply (standard 3DGS PLY, dataset frame) written at that evaluation;
  * PLY export right after the checkpoints of the steps in SF_PLY_STEPS -> <SF_OUT>/ply/model_<step>.ply;
  * early stopping: after step SF_ES_AFTER (end of densification), SF_ES_PATIENCE evaluations in a row without a gain of
    at least SF_ES_DELTA dB over the best PSNR stop the run (the final state is checkpointed and exported as well);
  * plain one-line progress every SF_LOG_EVERY steps (it/s, loss, #Gaussians, memory, ETA);
  * optional means learning rate override (SF_MEANS_LR, SF_MEANS_LR_FINAL): nerfstudio's 1.6e-4 assumes poses scaled into
    [-1, 1]; with metric, unscaled poses it must be multiplied by the scale that auto-scaling would have applied.
"""
import json, os, sys, time
from pathlib import Path

import numpy as np
import torch
import tyro

from nerfstudio.configs.method_configs import AnnotatedBaseConfigUnion
from nerfstudio.engine import trainer as T
from nerfstudio.engine.callbacks import TrainingCallbackLocation
from nerfstudio.scripts.train import main as ns_main
from nerfstudio.utils import writer

OUT = Path(os.environ["SF_OUT"])
EVAL_EVERY = int(os.environ.get("SF_EVAL_EVERY", 2500))
PLY_STEPS = {int(x) for x in os.environ.get("SF_PLY_STEPS", "5000,10000,15000,20000,30000").split(",") if x}
ES_AFTER = int(os.environ.get("SF_ES_AFTER", 15000))
ES_DELTA = float(os.environ.get("SF_ES_DELTA", 0.05))
ES_PATIENCE = int(os.environ.get("SF_ES_PATIENCE", 2))      # 0 = no early stopping
LOG_EVERY = int(os.environ.get("SF_LOG_EVERY", 100))
S = dict(best_psnr=-1.0, best_step=None, bad=0, metrics=[], t0=None, win_t=None, win_step=None, last_done=None,
         saved=set(), plys=set(), checked=False, stopped_early=None, max_step=None)


def log(msg):
    print("[medtech %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def dump(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


@torch.no_grad()
def write_gaussian_ply(model, path, step):
    """Inria 3DGS layout: x y z nx ny nz f_dc_0..2 f_rest_0..44 (channel-first) opacity(logit) scale_0..2(log) rot_0..3
    (wxyz, not normalised), binary little endian float32; rows with NaN/Inf dropped. Coordinates = training frame, which
    the frame check proved to be the dataset frame (identity dataparser transform, scale 1)."""
    n = model.means.shape[0]
    cols = [model.means, torch.zeros_like(model.means), model.features_dc.reshape(n, 3),
            model.features_rest.permute(0, 2, 1).reshape(n, -1), model.opacities.reshape(n, 1), model.scales, model.quats]
    data = torch.cat([c.detach().float() for c in cols], 1).cpu().numpy()
    ok = np.isfinite(data).all(1)
    data = np.ascontiguousarray(data[ok]).astype("<f4")
    k = model.features_rest.shape[1] * 3
    names = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] + ["f_rest_%d" % i for i in range(k)] \
        + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    assert data.shape[1] == len(names)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".ply.tmp")
    with open(tmp, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % len(data)
                 + "".join("property float %s\n" % p for p in names) + "end_header\n").encode("ascii"))
        f.write(data.tobytes())
    os.replace(tmp, path)
    info = {"method": "splatfacto_big (nerfstudio 1.1.5, gsplat 1.4.0)", "step": int(step), "num_gaussians": int(len(data)),
            "dropped_non_finite": int((~ok).sum()), "sh_degree": int(round((k // 3 + 1) ** 0.5)) - 1,
            "coordinates": "dataset frame (sparse/0: z up, floor z=0, metres); dataparser transform identity, scale 1",
            "layout": "x y z nx ny nz f_dc_0..2 f_rest_* opacity(logit) scale_0..2(log) rot_0..3(wxyz)"}
    log("PLY step %d -> %s (%d Gaussians, %.0f MB)" % (step, path, len(data), path.stat().st_size / 2**20))
    return info


def frame_check(trainer):
    dm = trainer.pipeline.datamanager
    dpo = dm.train_dataparser_outputs
    Tm = dpo.dataparser_transform.double(); s = float(dpo.dataparser_scale)
    ident = bool(torch.allclose(Tm, torch.eye(4, dtype=torch.float64)[:3], atol=1e-9)) and abs(s - 1.0) < 1e-12
    data_json = Path(dm.config.dataparser.data)
    if data_json.is_dir():
        data_json = data_json / "transforms.json"
    meta = json.load(open(data_json))
    M = {f["file_path"]: np.array(f["transform_matrix"])[:3] for f in meta["frames"]}
    c2w = dpo.cameras.camera_to_worlds.numpy()
    d = max(float(np.abs(c2w[i] - M[str(p)]).max()) for i, p in enumerate(dpo.image_filenames))
    res = {"dataparser_transform": Tm.tolist(), "dataparser_scale": s, "identity": ident,
           "max_abs_camera_diff_vs_transforms_json": d, "train_images": len(dpo.image_filenames),
           "eval_images": len(dm.eval_dataset) if dm.eval_dataset is not None else 0,
           "masks": dpo.mask_filenames is not None, "seed_points": int(trainer.pipeline.model.means.shape[0])}
    sc = trainer.pipeline.model.scales.detach()
    res["seed_scales_finite"] = bool(torch.isfinite(sc).all())
    res["ok"] = ident and d < 1e-5 and res["seed_scales_finite"]
    dump(res, OUT / "frame_check_train.json")
    log("frame check: %s" % json.dumps({k: v for k, v in res.items() if k != "dataparser_transform"}))
    if not res["ok"]:
        log("FATAL: training frame differs from the dataset frame; aborting"); sys.exit(4)


_orig_train_iteration = T.Trainer.train_iteration
_orig_save = T.Trainer.save_checkpoint


def train_iteration(self, step):
    if not S["checked"]:
        frame_check(self); S["checked"] = True
        S["t0"] = S["win_t"] = time.time(); S["win_step"] = step
        S["max_step"] = self._start_step + self.config.max_num_iterations - 1
        m = self.pipeline.model.config
        log("training steps %d..%d; eval every %d on %d images; PLY steps %s; early stop after %d (patience %d, delta %.3f dB)"
            % (step, S["max_step"], EVAL_EVERY, len(self.pipeline.datamanager.eval_dataset), sorted(PLY_STEPS), ES_AFTER,
               ES_PATIENCE, ES_DELTA))
    loss, loss_dict, metrics_dict = _orig_train_iteration(self, step)
    S["last_done"] = step
    if step < 50 or step % LOG_EVERY == 0:
        if not torch.isfinite(loss).all():
            log("FATAL: loss is %s at step %d (%s); aborting" % (float(loss), step, {k: float(v) for k, v in loss_dict.items()}))
            sys.exit(5)
    if step % LOG_EVERY == 0 and step > S["win_step"]:
        torch.cuda.synchronize()
        now = time.time(); its = (step - S["win_step"]) / max(now - S["win_t"], 1e-6)
        el = now - S["t0"]; eta = (S["max_step"] - step) / max(its, 1e-6)
        log("step %d/%d | %.2f it/s | loss %.4f (scale_reg %.4f) | %d Gaussians | GPU max %.1f GB | elapsed %.1f min | ETA %.1f min"
            % (step, S["max_step"], its, float(loss), float(loss_dict.get("scale_reg", 0.0)),
               self.pipeline.model.means.shape[0], torch.cuda.max_memory_allocated() / 2**30, el / 60, eta / 60))
        S["win_t"], S["win_step"] = now, step
    return loss, loss_dict, metrics_dict


def eval_iteration(self, step):
    try:
        _eval_iteration(self, step)
    except Exception:
        import traceback; traceback.print_exc()
        log("ERROR in validation/export at step %d (training continues; re-export from checkpoints with ckpt_to_ply.py)" % step)
        self.pipeline.train()


def _eval_iteration(self, step):
    if step == 0 or step % EVAL_EVERY != 0 or self.pipeline.datamanager.eval_dataset is None:
        return
    t = time.time()
    m = self.pipeline.get_average_eval_image_metrics(step=step)
    model = self.pipeline.model
    e = {"step": int(step), "psnr": float(m["psnr"]), "ssim": float(m["ssim"]), "lpips": float(m["lpips"]),
         "elapsed_s": round(time.time() - S["t0"], 1), "eval_s": round(time.time() - t, 1),
         "num_gaussians": int(model.means.shape[0])}
    S["metrics"].append(e)
    dump(S["metrics"], OUT / "train_metrics.json")
    gain = e["psnr"] - S["best_psnr"]
    if e["psnr"] > S["best_psnr"]:
        S["best_psnr"], S["best_step"] = e["psnr"], step
        info = write_gaussian_ply(model, OUT / "export" / "model.ply", step)
        info.update({"selected_by": "best validation PSNR", "val_psnr": e["psnr"], "val_ssim": e["ssim"], "val_lpips": e["lpips"]})
        dump(info, OUT / "export" / "export_info.json")
        (OUT / "export" / "best_step.txt").write_text("%d\n" % step)
    log("EVAL step %d: PSNR %.3f SSIM %.4f LPIPS %.4f (%d Gaussians, %.0f s) | best %.3f @ %s"
        % (step, e["psnr"], e["ssim"], e["lpips"], e["num_gaussians"], e["eval_s"], S["best_psnr"], S["best_step"]))
    if ES_PATIENCE > 0 and step > ES_AFTER and step < S["max_step"]:
        S["bad"] = 0 if gain >= ES_DELTA else S["bad"] + 1
        if S["bad"] >= ES_PATIENCE:
            log("EARLY STOP at step %d: %d evaluations in a row without a gain of %.3f dB (best %.3f @ %d)"
                % (step, S["bad"], ES_DELTA, S["best_psnr"], S["best_step"]))
            S["stopped_early"] = step
            self.stop_training = True


def save_checkpoint(self, step):
    if step in S["saved"]:
        return
    _orig_save(self, step); S["saved"].add(step)
    if step in PLY_STEPS or step == S["stopped_early"] or step == S["max_step"]:
        try:
            write_gaussian_ply(self.pipeline.model, OUT / "ply" / ("model_%d.ply" % step), step); S["plys"].add(step)
        except Exception:
            import traceback; traceback.print_exc(); log("ERROR writing the PLY of step %d" % step)


def _after_train(self):
    last = S["last_done"]
    self.training_state = "completed"
    if last is not None:
        save_checkpoint(self, last)
        if last not in S["plys"]:
            try:
                write_gaussian_ply(self.pipeline.model, OUT / "ply" / ("model_%d.ply" % last), last); S["plys"].add(last)
            except Exception:
                import traceback; traceback.print_exc(); log("ERROR writing the PLY of step %d" % last)
    writer.write_out_storage()
    for cb in self.callbacks:
        cb.run_callback_at_location(step=last, location=TrainingCallbackLocation.AFTER_TRAIN)
    summary = {"last_step": last, "best_step": S["best_step"], "best_val_psnr": S["best_psnr"],
               "stopped_early_at": S["stopped_early"], "train_seconds": round(time.time() - S["t0"], 1) if S["t0"] else None,
               "ply_steps": sorted(S["plys"]), "checkpoint_dir": str(self.checkpoint_dir),
               "config": str(self.config.get_base_dir() / "config.yml")}
    dump(summary, OUT / "train_summary.json")
    log("training finished: %s" % json.dumps(summary))


T.Trainer.train_iteration = train_iteration
T.Trainer.eval_iteration = eval_iteration
T.Trainer.save_checkpoint = save_checkpoint
T.Trainer._after_train = _after_train


def entrypoint():
    config = tyro.cli(AnnotatedBaseConfigUnion, args=sys.argv[1:])
    lr, lrf = os.environ.get("SF_MEANS_LR"), os.environ.get("SF_MEANS_LR_FINAL")
    if lr:
        config.optimizers["means"]["optimizer"].lr = float(lr)
    if lrf:
        config.optimizers["means"]["scheduler"].lr_final = float(lrf)
    log("means lr %.3g -> %.3g; model config: %s" % (config.optimizers["means"]["optimizer"].lr,
        config.optimizers["means"]["scheduler"].lr_final,
        {k: getattr(config.pipeline.model, k) for k in ("cull_alpha_thresh", "cull_scale_thresh", "densify_grad_thresh",
         "densify_size_thresh", "reset_alpha_every", "refine_every", "stop_split_at", "num_downscales", "use_scale_regularization",
         "max_gauss_ratio", "background_color", "rasterize_mode", "sh_degree", "use_absgrad")}))
    if os.environ.get("SF_DRYRUN") == "1":
        config.print_to_terminal(); return
    (OUT / "export").mkdir(parents=True, exist_ok=True)
    ns_main(config)


if __name__ == "__main__":
    entrypoint()
