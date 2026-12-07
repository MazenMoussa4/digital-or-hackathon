#!/usr/bin/env python
"""Collect all results under Exports/ and write Exports/REPORT.md. Safe to re-run; tolerates failed or missing methods.
usage: make_report.py"""
import csv, glob, json, os, shutil, socket
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = "/scratch/htc/skhawari/medtech_or"; DS = W + "/or_dataset_v1"; RUNS = W + "/runs"
EX = "/scratch/htc/skhawari/Hackathon MedTech/Exports"
LINK = W + "/Exports"                                   # space-free path to the same folder, used in the scp commands
METHODS = [("gsplat_mcmc", "gsplat + MCMC"), ("3dgut", "NVIDIA 3DGUT + MCMC"), ("2dgs", "2D Gaussian Splatting"), ("planar", "PlanarGS / PGSR")]
for d in ("models", "figures", "metrics", "dataset"): os.makedirs(EX + "/" + d, exist_ok=True)
if not os.path.islink(LINK): os.symlink(EX, LINK)


def jload(p, default=None):
    try: return json.load(open(p))
    except Exception: return default


def put(src, dst):
    if not os.path.exists(src): return False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.exists(dst): os.remove(dst)
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)
    return True


# ---------------------------------------------------------------- dataset statistics
for f in ("validation.txt", "splits.txt", "colour.txt", "gate.txt", "alignment.txt", "openings.txt", "room_bounds.json", "alignment.json", "openings.json",
          "colour_harmonisation.json", "validation_summary.json", "gate.json", "room_bounds.png", "openings.png", "validation_incremental.txt", "validation_glomap.txt"):
    put(DS + "/meta/" + f, EX + "/dataset/" + f)
put(DS + "/manifest.csv", EX + "/dataset/manifest.csv"); put(DS + "/splits/splits.csv", EX + "/dataset/splits.csv")
for f in ("room_bounds.png", "openings.png"): put(DS + "/meta/" + f, EX + "/figures/" + f)
V = jload(DS + "/meta/validation_summary.json", {}); G = jload(DS + "/meta/gate.json", {}); RB = jload(DS + "/meta/room_bounds.json", {}); CH = jload(DS + "/meta/colour_harmonisation.json", {})
sp = list(csv.DictReader(open(DS + "/splits/splits.csv"))) if os.path.exists(DS + "/splits/splits.csv") else []
man = {r["image"][7:]: r for r in csv.DictReader(open(DS + "/manifest.csv"))}
cnt = lambda **k: sum(all(r[a] == c for a, c in k.items()) for r in sp)
heic = [r for r in sp if man[r["image"]]["source"].lower().endswith(".heic")]

# ---------------------------------------------------------------- per-method results
res = {}
for m, title in METHODS:
    R = RUNS + "/" + m
    d = dict(title=title, run=R, impl=(open(R + "/method.txt").read().strip() if os.path.exists(R + "/method.txt") else m))
    d["timing"] = jload(R + "/timing.json", {}); d["orig"] = jload(R + "/eval/original/metrics.json"); d["clean"] = jload(R + "/eval/clean/metrics.json")
    d["cleanrep"] = jload(R + "/export/model_clean.json", {}); d["curve"] = jload(R + "/train_metrics.json", [])
    mem = []
    if os.path.exists(R + "/gpu_usage.csv"):
        for l in open(R + "/gpu_usage.csv"):
            try: mem.append(float(l.split(",")[2].strip().split()[0]))
            except Exception: pass
    d["gpu_mem_gb"] = max(mem) / 1024 if mem else None
    d["ok"] = d["orig"] is not None and os.path.exists(R + "/export/model.ply")
    if d["ok"]:
        put(R + "/export/model.ply", EX + "/models/%s/%s_original.ply" % (m, m)); put(R + "/export/model_clean.ply", EX + "/models/%s/%s_clean.ply" % (m, m))
        put(R + "/export/model_clean.json", EX + "/models/%s/cleaning_report.json" % m)
        for f in glob.glob(R + "/export/native/**", recursive=True):
            if os.path.isfile(f) and os.path.getsize(f) < 3 * 2 ** 30: put(f, EX + "/models/%s/native/%s" % (m, os.path.relpath(f, R + "/export/native")))
        for k in ("original", "clean"): put(R + "/eval/%s/metrics.json" % k, EX + "/metrics/%s_%s.json" % (m, k))
        put(R + "/train_metrics.json", EX + "/metrics/%s_training.json" % m)
    put(R + "/train.log", EX + "/metrics/%s_train.log" % m)
    res[m] = d
okm = [m for m, _ in METHODS if res[m]["ok"]]

# ---------------------------------------------------------------- figures
if any(res[m]["curve"] for m in res):
    fig, axs = plt.subplots(1, 3, figsize=(18, 5))
    for m, title in METHODS:
        c = res[m]["curve"]
        if not c: continue
        st = [x["step"] for x in c]
        axs[0].plot(st, [x.get("psnr") for x in c], "o-", label=title); axs[1].plot(st, [x.get("lpips") for x in c], "o-", label=title)
        axs[2].plot([x.get("elapsed_s", 0) / 60 for x in c], [x.get("psnr") for x in c], "o-", label=title)
    for a, t, xl in zip(axs, ("validation PSNR [dB] (method's own evaluation)", "validation LPIPS (method's own evaluation)", "validation PSNR over training time"), ("iteration", "iteration", "minutes")):
        a.set_title(t); a.set_xlabel(xl); a.grid(alpha=0.3); a.legend()
    fig.tight_layout(); fig.savefig(EX + "/figures/training_curves.png", dpi=110); plt.close(fig)
views = sorted({os.path.basename(f)[:-4] for m in okm for f in glob.glob(RUNS + "/" + m + "/eval/clean/views/*.png") if not f.endswith("_depth.png")})
comp = []
for tag in views:
    gt = cv2.imread(DS + "/train_2mp/images/" + tag[3:].replace("__", "/") + ".png")
    if gt is None: continue
    H = 560; tile = lambda im, t: cv2.putText(cv2.resize(im, (int(im.shape[1] * H / im.shape[0]), H), interpolation=cv2.INTER_AREA), t, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    for kind, suffix in (("clean", ""), ("clean", "_depth")):
        row = [tile(gt, "photo (validation image)")] if suffix == "" else []
        for m in okm:
            im = cv2.imread(RUNS + "/%s/eval/%s/views/%s%s.png" % (m, kind, tag, suffix))
            if im is not None: row.append(tile(im, dict(METHODS)[m] + (" depth" if suffix else "")))
        if len(row) > 1:
            fn = "compare_%s%s.jpg" % (tag[:2], suffix); cv2.imwrite(EX + "/figures/" + fn, np.hstack(row), [cv2.IMWRITE_JPEG_QUALITY, 88])
            if suffix == "": comp.append((fn, tag[3:].replace("__", "/")))

# ---------------------------------------------------------------- selection
def ranks(vals, higher=True):
    o = sorted(range(len(vals)), key=lambda i: -vals[i] if higher else vals[i]); r = [0] * len(vals)
    for k, i in enumerate(o): r[i] = k
    return r
best_photo = best_geo = None
if okm:
    c = [res[m]["clean"] or res[m]["orig"] for m in okm]
    sp_ = np.sum([ranks([x["psnr"] for x in c]), ranks([x["ssim"] for x in c]), np.array(ranks([x["lpips"] for x in c], False)) * 1.5], axis=0)
    best_photo = okm[int(np.argmin(sp_))]
    sg = np.sum([ranks([x["depth_within_2pct"] for x in c]), ranks([x["depth_rel_err_median"] for x in c], False),
                 ranks([res[m]["cleanrep"].get("removed_fraction", 1.0) for m in okm], False)], axis=0)
    best_geo = okm[int(np.argmin(sg))]

# ---------------------------------------------------------------- report
host = socket.getfqdn(); user = os.environ.get("USER", "skhawari")
L = []
A = L.append
A("# Operating Room Reconstruction — Results\n")
A("Generated %s by the autonomous pipeline. Numbers come from the files in this folder; nothing is estimated.\n" % __import__("datetime").datetime.now().strftime("%d %B %Y %H:%M"))
A("## Summary\n")
if okm:
    A("- Methods finished: %s. %s" % (", ".join(dict(METHODS)[m] for m in okm), ("Not finished: " + ", ".join(dict(METHODS)[m] for m, _ in METHODS if m not in okm) + ".") if len(okm) < 4 else ""))
    A("- Best for photorealistic viewing: **%s** (`models/%s/%s_clean.ply`)." % (dict(METHODS)[best_photo], best_photo, best_photo))
    A("- Best for geometry: **%s** (`models/%s/`)." % (dict(METHODS)[best_geo], best_geo))
else: A("- No method has produced a model yet. See `STATUS.md` in the project root for the job log.")
A("- Scale is provisional (derived from an assumed camera height); one measured room dimension would fix it.\n")
A("## 1. Dataset and registration\n")
if V:
    A("| Item | Value |\n|---|---|")
    A("| SfM model used | %s |" % G.get("model", "?"))
    A("| Images registered | %d of %d |" % (V["registered"], V["total"]))
    A("| 3D points | %s |" % format(V["points"], ","))
    A("| Mean reprojection error | %.3f px |" % V["mean_reproj"])
    A("| Mean track length | %.2f |" % V["mean_track"])
    A("| Training / validation images | %d / %d |" % (cnt(split="train"), cnt(split="val")))
    A("| Kept for SfM only (blur, pose duplicates, validation guard) | %d |" % cnt(split="sfm_only"))
    A("| Excluded (weak or wrong registration) | %d |" % cnt(split="excluded"))
    A("| Not registered | %d |" % cnt(split="unregistered"))
    A("| Photos used (train + validation) | %d of 198 |" % (cnt(role="photo", split="train") + cnt(role="photo", split="val")))
    A("| HEIC photos used | %d of %d |" % (sum(r["split"] in ("train", "val") for r in heic), len(heic)))
    if RB: A("| Room box (provisional metres) | %.2f x %.2f x %.2f |" % tuple(RB["size_xyz"]))
    if CH: A("| Colour harmonisation | %s (disagreement %.3f -> %.3f, log units) |" % ("applied" if CH.get("apply") else "not applied", CH.get("rms_before", 0), CH.get("rms_after", 0)))
    A("")
    A("Per camera group (registered / total, usable for training):\n\n| Group | Registered | Train | Val | SfM only | Excluded | Not registered |\n|---|---|---|---|---|---|---|")
    for g in sorted(V.get("groups", {})):
        gg = V["groups"][g]
        A("| %s | %d / %d | %d | %d | %d | %d | %d |" % (g, gg["registered"], gg["total"], cnt(group=g, split="train"), cnt(group=g, split="val"), cnt(group=g, split="sfm_only"), cnt(group=g, split="excluded"), cnt(group=g, split="unregistered")))
    A("\nAcceptance gates:\n")
    for k, c in G.get("checks", {}).items(): A("- %s: %s" % ("passed" if c else "FAILED", k))
    A("\nDetails: `dataset/validation.txt`, `dataset/splits.csv`, `dataset/colour.txt`, `figures/room_bounds.png`, `figures/openings.png`.\n")
A("## 2. Model comparison\n")
A("All models are evaluated with one renderer (gsplat) on the same validation images at about 2 MP, masks applied. \"Depth agreement\" compares rendered depth with the sparse SfM points seen in each validation image.\n")
A("| Method | Version | Gaussians | PLY size | PSNR | SSIM | LPIPS | Depth median error | Depth within 2 % | Render speed | Train time | Peak GPU memory | Removed by cleaning |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
rows = []
for m, title in METHODS:
    d = res[m]
    if not d["ok"]: A("| %s | — | not finished | | | | | | | | | | |" % title); continue
    for kind in ("orig", "clean"):
        x = d[kind]
        if x is None: continue
        A("| %s | %s | %s | %.0f MB | %.2f | %.4f | %.4f | %.2f %% | %.1f %% | %.0f fps | %s | %s | %s |" % (
            title, "original" if kind == "orig" else "cleaned", format(x["gaussians"], ","), x["size_mb"], x["psnr"], x["ssim"], x["lpips"], 100 * x["depth_rel_err_median"], 100 * x["depth_within_2pct"], x["fps"],
            ("%.0f min" % (d["timing"].get("train_seconds", 0) / 60)) if kind == "orig" else "", ("%.1f GB" % d["gpu_mem_gb"]) if (kind == "orig" and d["gpu_mem_gb"]) else "",
            ("%.2f %%" % (100 * d["cleanrep"].get("removed_fraction", 0))) if kind == "clean" else ""))
        rows.append(dict(method=m, version=kind, **{k: x[k] for k in ("gaussians", "size_mb", "psnr", "ssim", "lpips", "depth_rel_err_median", "depth_within_2pct", "fps")}, train_seconds=d["timing"].get("train_seconds"), gpu=d["timing"].get("gpu"), gpu_mem_gb=d["gpu_mem_gb"]))
if rows:
    with open(EX + "/metrics/summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
A("\nRender speed is measured on the GPU of the evaluation job (%s) and is comparable only between rows.\n" % ", ".join(sorted({str(res[m]["timing"].get("gpu")) for m in okm})) if okm else "")
A("Cleaning removes only Gaussians that are outside the room box (margin %.2f m), invisible, oversized, needle-shaped or isolated; counts per rule are in `models/<method>/cleaning_report.json`.\n" % RB.get("recommended_margin", 0.3) if RB else "")
if okm:
    A("### Selection\n")
    A("- Photorealistic visualisation: **%s**. Rule: best combined rank of PSNR, SSIM and LPIPS (LPIPS weighted 1.5) on the cleaned model." % dict(METHODS)[best_photo])
    A("- Geometric reconstruction: **%s**. Rule: best combined rank of depth agreement (share within 2 %%, median error) and the share of Gaussians removed by cleaning.\n" % dict(METHODS)[best_geo])
A("## 3. Training curves and runtimes\n")
if os.path.exists(EX + "/figures/training_curves.png"): A("![training curves](figures/training_curves.png)\n")
A("| Method | Implementation | GPU | Train time | Stopped at iteration | Best validation PSNR (own evaluation) |\n|---|---|---|---|---|---|")
for m, title in METHODS:
    d = res[m]; c = d["curve"]
    A("| %s | %s | %s | %s | %s | %s |" % (title, d["impl"], d["timing"].get("gpu", "—"), ("%.0f min" % (d["timing"]["train_seconds"] / 60)) if d["timing"].get("train_seconds") else "—",
                                        max(x["step"] for x in c) if c else "—", ("%.2f at %d" % max((x.get("psnr") or 0, x["step"]) for x in c)) if c else "—"))
A("\nProtocol: at most 30,000 iterations, evaluation every 2,500, checkpoint every 5,000, best checkpoint exported; early stopping where the method's `run_full.sh` supports it (see `metrics/<method>_train.log`).\n")
A("## 4. Visual comparison\n")
A("Same validation cameras for every method (cleaned models), with the photo on the left.\n")
for fn, name in comp:
    A("**%s**\n\n![%s](figures/%s)\n" % (name, name, fn))
    if os.path.exists(EX + "/figures/" + fn.replace(".jpg", "_depth.jpg")): A("![depth](figures/%s)\n" % fn.replace(".jpg", "_depth.jpg"))
A("## 5. Recommended hybrid approach\n")
if okm:
    A("- View and present with the photorealistic model (**%s**, cleaned PLY) in Brush or Blender." % dict(METHODS)[best_photo])
    A("- Take geometry (mesh, measurements, collision) from the geometric model (**%s**); its native geometry export, where the method has one, is in `models/%s/native/`." % (dict(METHODS)[best_geo], best_geo))
    A("- Both live in the same metric room frame (z up, floor at z=0), so they can be overlaid without registration.")
    A("- Keep the room box in `dataset/room_bounds.json` as the crop volume for any later retraining.\n")
A("## 6. Download\n")
A("Run on your own computer (the path without spaces is a link to this `Exports` folder):\n\n```bash")
A("# everything\nscp -r %s@%s:%s ./OR_Exports" % (user, host, LINK))
A("# report and figures only\nscp -r %s@%s:%s/REPORT.md %s@%s:%s/figures ./" % (user, host, LINK, user, host, LINK))
for m in okm:
    A("# %s\nscp %s@%s:%s/models/%s/%s_clean.ply %s@%s:%s/models/%s/%s_original.ply ./" % (dict(METHODS)[m], user, host, LINK, m, m, user, host, LINK, m, m))
A("```\n")
A("## 7. Files\n")
A("- `models/<method>/<method>_original.ply` and `_clean.ply`: Gaussian PLY in the standard 3DGS layout (Brush, Blender add-ons).")
A("- `models/<method>/native/`: native checkpoints and geometry exports.")
A("- `metrics/`: evaluation JSON per model, training metrics and logs, `summary.csv`.")
A("- `dataset/`: registration, split, colour and room-bound records. The dataset itself is at `%s`." % DS)
open(EX + "/REPORT.md", "w").write("\n".join(L) + "\n")
print("report written:", EX + "/REPORT.md", "| methods ok:", okm, "| photo:", best_photo, "| geometry:", best_geo)
