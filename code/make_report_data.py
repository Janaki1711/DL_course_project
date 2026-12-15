"""Collect everything the report needs into one small folder (~/uw_restoration/report_data):

  summary.csv          all metrics (copied from results/)
  significance.csv     paired Wilcoxon tests between our models (EUVP + HICRD; PSNR, SSIM, LPIPS)
  qual_<set>.png       side-by-side restorations of the same test images, every method
  ablation_diffusion.png   eps-prediction vs v-prediction diffusion

  python make_report_data.py            (needs matplotlib: pip install matplotlib)

Images for the figures are taken at regular intervals through each test set (not hand-picked).
"""
import argparse
import itertools
import json
import os
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="~/uw_restoration")
ap.add_argument("--n", type=int, default=5, help="images per figure")
a = ap.parse_args()
ROOT = Path(os.path.expanduser(a.root))
RES, SPL, OUT = ROOT / "results", ROOT / "data" / "processed" / "splits", ROOT / "report_data"
OUT.mkdir(parents=True, exist_ok=True)

OURS = ["ae", "ae_noskip", "cvae", "gan", "diffusion"]
LABEL = {"input": "Input (degraded)", "funie-gan": "FUnIE-GAN", "ugan": "UGAN", "deep-sesr": "Deep-SESR",
         "ae": "Autoencoder", "ae_noskip": "AE (no skips)", "cvae": "CVAE", "gan": "cGAN",
         "diffusion": "Diffusion (v)", "diffusion_eps": "Diffusion (eps)", "gt": "Ground truth"}

# 1. summary ------------------------------------------------------------------------------------
summary = pd.read_csv(RES / "summary.csv")
summary = summary[~summary["method"].str.startswith("smoke")]
summary.to_csv(OUT / "summary.csv", index=False)
print("summary.csv:", len(summary), "rows")


# 2. significance -------------------------------------------------------------------------------
def per_image(m, s):
    f = RES / m / f"{s}_per_image.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d["key"] = d["image"].map(lambda n: Path(str(n)).stem)
    return d.set_index("key")


rows = []
for s in ["euvp_test", "hicrd_test"]:
    tabs = {m: per_image(m, s) for m in OURS + ["diffusion_eps"]}
    tabs = {m: t for m, t in tabs.items() if t is not None}
    for metric in ["PSNR", "SSIM", "LPIPS"]:
        for m1, m2 in itertools.combinations(tabs, 2):
            j = tabs[m1][[metric]].merge(tabs[m2][[metric]], left_index=True, right_index=True,
                                          suffixes=("_1", "_2")).dropna()
            if len(j) < 10:
                continue
            rows.append({"set": s, "metric": metric, "a": m1, "b": m2, "n": len(j),
                         "mean_a": j[f"{metric}_1"].mean(), "mean_b": j[f"{metric}_2"].mean(),
                         "diff": (j[f"{metric}_1"] - j[f"{metric}_2"]).mean(),
                         "p": wilcoxon(j[f"{metric}_1"], j[f"{metric}_2"]).pvalue})
pd.DataFrame(rows).to_csv(OUT / "significance.csv", index=False)
print("significance.csv:", len(rows), "tests")


# 3. qualitative figures ------------------------------------------------------------------------
def pick(csv, n):
    d = pd.read_csv(csv, keep_default_na=False)
    idx = np.linspace(0, len(d) - 1, n + 2).round().astype(int)[1:-1]  # regular spacing, skip the ends
    return d.iloc[idx]


def method_img(m, s, stem, row):
    if m == "input":
        return row["input"]
    if m == "gt":
        return row["target"] or None
    if m in ("funie-gan", "ugan", "deep-sesr"):
        b = SPL / f"baseline_{m}.csv"
        if not b.exists():
            return None
        bd = pd.read_csv(b, keep_default_na=False)
        hit = bd[bd["input"].map(lambda p: Path(p).stem) == stem]
        return hit["input"].iloc[0] if len(hit) else None
    f = RES / m / f"{s}_restored" / f"{stem}.png"
    return f if f.exists() else None


def figure(s, methods, fname, n, title):
    rows = pick(SPL / f"{s}.csv", n)
    cols = [m for m in methods
            if m in ("input", "gt") or method_img(m, s, Path(rows.iloc[0]["input"]).stem, rows.iloc[0])]
    if s == "uieb_raw":
        cols = [c for c in cols if c != "gt"]
    first = Image.open(rows.iloc[0]["input"])
    asp = first.height / first.width
    w = 1.9
    fig, ax = plt.subplots(len(rows), len(cols), figsize=(w * len(cols), w * asp * len(rows) + 0.4),
                           squeeze=False)
    for r, (_, row) in enumerate(rows.iterrows()):
        stem = Path(row["input"]).stem
        size = Image.open(row["input"]).size
        for c, m in enumerate(cols):
            p = method_img(m, s, stem, row)
            ax[r, c].axis("off")
            if p:
                ax[r, c].imshow(Image.open(p).convert("RGB").resize(size, Image.BICUBIC))
            if r == 0:
                ax[r, c].set_title(LABEL.get(m, m), fontsize=10)
    fig.suptitle(title, fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97), pad=0.3, w_pad=0.2, h_pad=0.2)
    fig.savefig(OUT / fname, dpi=130)
    plt.close(fig)
    print(fname, "columns:", cols)


figure("euvp_test", ["input", "funie-gan", "ugan", "deep-sesr"] + OURS + ["gt"], "qual_euvp.png", a.n,
       "EUVP test: same images, every method")
figure("hicrd_test", ["input"] + OURS + ["gt"], "qual_hicrd.png", a.n,
       "HICRD test (never seen in training)")
figure("uieb_raw", ["input"] + OURS, "qual_uieb.png", a.n,
       "UIEB raw (real-world, no reference)")
figure("euvp_test", ["input", "diffusion_eps", "diffusion", "gt"], "ablation_diffusion.png", 4,
       "Diffusion: eps-prediction vs v-prediction")

# 4. training curves (val PSNR per epoch) ----------------------------------------------------------
curves = []
for m in OURS + ["diffusion_eps"]:
    f = ROOT / "logs" / f"{m}.log"
    if not f.exists():
        continue
    ep = None
    for line in f.read_text(errors="ignore").splitlines():
        if line.startswith("epoch "):
            ep = int(line.split()[1].split("/")[0])
        elif "val PSNR=" in line and ep is not None and not line.startswith("finished"):
            curves.append({"model": m, "epoch": ep, "val_psnr": float(line.split("PSNR=")[1].split()[0])})
cv = pd.DataFrame(curves)
if len(cv):  # a resumed run may repeat an epoch: keep the latest
    cv = cv.drop_duplicates(["model", "epoch"], keep="last")
cv.to_csv(OUT / "val_curves.csv", index=False)
print("val_curves.csv:", len(curves), "points")
# 5. run settings (epochs etc.) -------------------------------------------------------------------
runs = {}
for m in OURS + ["diffusion_eps"]:
    f = ROOT / "checkpoints" / m / "config.json"
    if f.exists():
        c = json.loads(f.read_text())
        runs[m] = {k: c.get(k) for k in ("epochs", "lr", "bs", "pred", "model")}
(OUT / "runs.json").write_text(json.dumps(runs, indent=1))
print("runs.json:", {m: r["epochs"] for m, r in runs.items()})
print(f"\nDone -> {OUT}")
