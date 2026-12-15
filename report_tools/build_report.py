"""Build charts + a document spec (JSON) from report_data/, then render_report.js turns it into a .docx.

  python build_report.py <report_data dir> <out dir>
"""
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
FIG1 = Path(__file__).resolve().parent.parent / "figures" / "fig1_architectures.png"

S = pd.read_csv(DATA / "summary.csv")
SIG = pd.read_csv(DATA / "significance.csv") if (DATA / "significance.csv").exists() else pd.DataFrame()
CUR = pd.read_csv(DATA / "val_curves.csv") if (DATA / "val_curves.csv").exists() else pd.DataFrame()
RAW_MAXEP = CUR.groupby("model")["epoch"].max().to_dict() if len(CUR) else {}
if len(CUR):  # older make_report_data counted the final "finished. best val PSNR" line as the last epoch: drop it
    keep = []
    for m, g in CUR.sort_values("epoch").groupby("model"):
        if len(g) > 1 and g.val_psnr.iloc[-1] == g.val_psnr.iloc[:-1].max():
            g = g.iloc[:-1]
        keep.append(g)
    CUR = pd.concat(keep)

INPUT = "input (no restoration)"
BASE = ["funie-gan", "funie-gan-up", "ugan", "ugan-p", "deep-sesr"]
OURS = ["ae", "ae_noskip", "cvae", "gan", "diffusion"]
ABL = ["diffusion_eps"]
LABEL = {INPUT: "Input (no restoration)", "funie-gan": "FUnIE-GAN", "funie-gan-up": "FUnIE-GAN-UP",
         "ugan": "UGAN", "ugan-p": "UGAN-P", "deep-sesr": "Deep-SESR", "ae": "Autoencoder (AE)",
         "ae_noskip": "AE, no skips", "cvae": "Conditional VAE", "gan": "Conditional GAN",
         "diffusion": "Diffusion (v-pred.)", "diffusion_eps": "Diffusion (eps-pred.)"}
SHORT = {**LABEL, INPUT: "Input", "ae": "AE", "cvae": "CVAE", "gan": "cGAN", "deep-sesr": "Deep-SESR"}
HAS = set(S["method"])


def v(m, s, k):
    r = S[(S.method == m) & (S.set == s)]
    if not len(r) or k not in r or pd.isna(r[k].iloc[0]):
        return None
    return float(r[k].iloc[0])


def sig(s, metric, x, y):
    """mean(x - y) and p from the paired test, whatever order it was stored in."""
    if SIG.empty:
        return None, None
    r = SIG[(SIG.set == s) & (SIG.metric == metric) & (SIG.a == x) & (SIG.b == y)]
    if len(r):
        return float(r["diff"].iloc[0]), float(r["p"].iloc[0])
    r = SIG[(SIG.set == s) & (SIG.metric == metric) & (SIG.a == y) & (SIG.b == x)]
    if len(r):
        return -float(r["diff"].iloc[0]), float(r["p"].iloc[0])
    return None, None


def fp(p):
    if p is None:
        return "n/a"
    return "p < 0.001" if p < 0.001 else f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"


ours = [m for m in OURS if m in HAS]
have_diff = "diffusion" in HAS
diff_ep = int(RAW_MAXEP["diffusion"]) if have_diff and "diffusion" in RAW_MAXEP else None
RUNS = json.load(open(DATA / "runs.json")) if (DATA / "runs.json").exists() else {}
DIFF_TOTAL = int(RUNS.get("diffusion", {}).get("epochs") or 200)
EP = int(RUNS.get("ae", {}).get("epochs") or 60)
interim = have_diff and diff_ep is not None and diff_ep < DIFF_TOTAL

# ---------------------------------------------------------------------------------------- charts
INK, INK2, GRID = "#1f1f1f", "#5c5c5c", "#e6e6e6"
C_EUVP, C_HICRD = "#257de0", "#f47230"
SERIES = {"ae": "#257de0", "ae_noskip": "#f47230", "cvae": "#00b894", "gan": "#f2a600",
          "diffusion": "#ee7fac", "diffusion_eps": "#008a17"}
plt.rcParams.update({"font.family": "Calibri", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bdbdbd"})


def style(ax):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


bar_methods = [INPUT, "deep-sesr"] + ours + [m for m in ABL if m in HAS]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
for ax, metric, ttl in [(axes[0], "PSNR", "PSNR (dB), higher is better"), (axes[1], "LPIPS", "LPIPS, lower is better")]:
    n = len(bar_methods)
    h = 0.36
    for i, m in enumerate(bar_methods):
        y = n - 1 - i
        for j, (s, col) in enumerate([("euvp_test", C_EUVP), ("hicrd_test", C_HICRD)]):
            val = v(m, s, metric)
            if val is None:
                continue
            ax.barh(y + (h / 2 + 0.02) * (1 if j == 0 else -1), val, height=h, color=col,
                    edgecolor="white", linewidth=1.0)
    ax.set_yticks(range(n))
    ax.set_yticklabels([SHORT.get(m, m) for m in reversed(bar_methods)])
    ax.set_title(ttl, fontsize=9.5, loc="left", color=INK)
    style(ax)
    if metric == "PSNR":
        ax.set_xlim(0, max(v(m, s, "PSNR") or 0 for m in bar_methods for s in ("euvp_test", "hicrd_test")) * 1.08)
handles = [plt.Rectangle((0, 0), 1, 1, color=C_EUVP), plt.Rectangle((0, 0), 1, 1, color=C_HICRD)]
fig.legend(handles, ["EUVP test (515 pairs)", "HICRD test (300 pairs, unseen site)"], loc="upper center",
           ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.0))
fig.text(0.01, 0.01, "Deep-SESR has published outputs for EUVP only. Exact values in Tables 1 and 2.",
         fontsize=7.5, color=INK2)
plt.tight_layout(rect=(0, 0.04, 1, 0.92))
fig.savefig(OUT / "chart_metrics.png", dpi=200)
plt.close(fig)

if len(CUR):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for m in OURS + ABL:
        c = CUR[CUR.model == m].sort_values("epoch")
        if not len(c):
            continue
        ax.plot(c.epoch, c.val_psnr, color=SERIES[m], linewidth=2 if len(c) > 15 else 1.5,
                marker="o" if len(c) <= 25 else None, markersize=4, label=SHORT.get(m, m))
    ax.set_xlabel("epoch")
    ax.set_title("Validation PSNR (dB) during training (EUVP validation: 200 images; diffusion 64)",
                 fontsize=9, loc="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    plt.tight_layout()
    fig.savefig(OUT / "chart_curves.png", dpi=200)
    plt.close(fig)

# ----------------------------------------------------------------------------------- doc spec
# ============================================================================ document spec
# Block types: cover, toc, pagebreak, h1, h2, p, bullets, callout, table, img, refs.
# Tables and figures carry an "id"; the renderer numbers them in order and replaces {ref:id} in any text.
B = []
H1 = lambda t: B.append({"t": "h1", "text": t})
H2 = lambda t: B.append({"t": "h2", "text": t})
P = lambda t: B.append({"t": "p", "text": t})
BUL = lambda items: B.append({"t": "bullets", "items": items})
CALL = lambda title, t: B.append({"t": "callout", "title": title, "text": t})
PB = lambda: B.append({"t": "pagebreak"})


def IMG(p, w, cap, id_):
    if Path(p).exists():
        B.append({"t": "img", "path": str(p), "w_in": w, "caption": cap, "id": id_})


def TAB(id_, head, rows, cap, widths=None, bold=(), muted=(), align=None):
    B.append({"t": "table", "id": id_, "head": head, "rows": rows, "caption": cap, "widths": widths,
              "bold": [list(b) for b in bold], "muted": list(muted), "align": align})


def metric_table(id_, s, methods, cols, caption):
    head = ["Method", "Type"] + [c[1] for c in cols]
    rows, typ = [], []
    for m in methods:
        if m not in HAS or v(m, s, "n") is None:
            continue
        t = "Reference" if m == INPUT else "Published" if m in BASE else "Ablation" if m in ABL else "Ours"
        row = [LABEL.get(m, m), t]
        for k, _, better, nd in cols:
            val = v(m, s, k)
            row.append("–" if (k == "ms_per_image" and (m == INPUT or m in BASE)) or val is None else f"{val:.{nd}f}")
        rows.append(row)
        typ.append(t)
    bold = []
    for ci, (k, _, better, nd) in enumerate(cols):
        if better is None:
            continue
        cand = [(i, float(r[ci + 2])) for i, r in enumerate(rows) if typ[i] in ("Ours", "Published") and r[ci + 2] != "–"]
        if cand:
            b = (max if better == "max" else min)(x for _, x in cand)
            bold += [(i, ci + 2) for i, x in cand if x == b]
    TAB(id_, head, rows, caption, widths=[2350, 1100] + [(9746 - 3450) // len(cols)] * (len(cols) - 1) + [9746 - 3450 - (9746 - 3450) // len(cols) * (len(cols) - 1)],
        bold=bold, muted=[i for i, t in enumerate(typ) if t in ("Reference", "Ablation")], align="num")


FULL = [("PSNR", "PSNR ↑", "max", 2), ("SSIM", "SSIM ↑", "max", 3), ("LPIPS", "LPIPS ↓", "min", 3),
        ("UIQM", "UIQM ↑", "max", 2), ("UCIQE", "UCIQE ↑", "max", 3), ("ms_per_image", "ms / image", None, 1)]
NOREF = [("UIQM", "UIQM ↑", "max", 2), ("UCIQE", "UCIQE ↑", "max", 3), ("ms_per_image", "ms / image", None, 1)]

# ============================================================================ numbers used in the text
best_base = max((m for m in BASE if v(m, "euvp_test", "PSNR")), key=lambda m: v(m, "euvp_test", "PSNR"))
bb_psnr = v(best_base, "euvp_test", "PSNR")
bb_lp = min(v(m, "euvp_test", "LPIPS") for m in BASE if v(m, "euvp_test", "LPIPS"))
max_base_psnr = max(v(b, "euvp_test", "PSNR") for b in BASE if v(b, "euvp_test", "PSNR"))
beat = [m for m in ours if v(m, "euvp_test", "PSNR") > max_base_psnr and v(m, "euvp_test", "LPIPS") < bb_lp]
rank_e = sorted(ours, key=lambda m: -v(m, "euvp_test", "PSNR"))
rank_h = sorted([m for m in ours if v(m, "hicrd_test", "PSNR")], key=lambda m: -v(m, "hicrd_test", "PSNR"))
inp_e, inp_h = v(INPUT, "euvp_test", "PSNR"), v(INPUT, "hicrd_test", "PSNR")
PARAMS = {"ae": "53.9 M", "ae_noskip": "44.3 M", "cvae": "58.0 M", "gan": "53.9 M + 2.8 M (disc.)", "diffusion": "55.5 M"}
best_ep = {}
if len(CUR):
    for m, g in CUR.groupby("model"):
        best_ep[m] = int(g.loc[g.val_psnr.idxmax(), "epoch"])

FACTORS = [("EUVP PSNR", "euvp_test", "PSNR", "max"), ("EUVP SSIM", "euvp_test", "SSIM", "max"),
           ("EUVP LPIPS", "euvp_test", "LPIPS", "min"), ("HICRD PSNR", "hicrd_test", "PSNR", "max"),
           ("HICRD SSIM", "hicrd_test", "SSIM", "max"), ("HICRD LPIPS", "hicrd_test", "LPIPS", "min"),
           ("Speed", "euvp_test", "ms_per_image", "min")]
rank = {m: [] for m in ours}
for _, s_, k, better in FACTORS:
    for i, m in enumerate(sorted(ours, key=lambda m: v(m, s_, k) if better == "min" else -v(m, s_, k))):
        rank[m].append(i + 1)
avg = {m: sum(r) / len(r) for m, r in rank.items()}
order = sorted(ours, key=lambda m: avg[m])
best, second = order[0], order[1]
dpsnr = lambda s, x, y: v(x, s, "PSNR") - v(y, s, "PSNR")
de, pe = sig("euvp_test", "PSNR", "ae", "ae_noskip")
dh, ph = sig("hicrd_test", "PSNR", "ae", "ae_noskip")
d12, p12 = sig("euvp_test", "PSNR", rank_e[0], rank_e[1])
dg, pg = sig("euvp_test", "PSNR", "gan", "ae")
ms = lambda m: v(m, "euvp_test", "ms_per_image")
sp = [ms(m) for m in ours if m != "diffusion"]

# ============================================================================ cover + contents
B.append({"t": "cover", "title": "Underwater Image Restoration with Deep Generative Models",
          "subtitle": "A controlled comparison of Autoencoder, Variational Autoencoder, GAN and Diffusion models",
          "course": "Deep Learning · Course Project Report", "date": "December 2026",
          "abstract": (
              "Underwater photographs lose colour and contrast because water absorbs and scatters light. We train four "
              "families of deep generative models (an autoencoder, a conditional variational autoencoder, a conditional "
              "GAN and a conditional diffusion model) to restore such images, all built on the same U-Net backbone so "
              "that only the learning approach differs. Trained on 10,864 EUVP image pairs and tested on three datasets, "
              f"including a site never seen in training, {len(beat)} of the 5 models outperform every published method "
              f"on EUVP. The simplest model, an autoencoder without skip connections, is the best overall "
              f"({v(best, 'euvp_test', 'PSNR'):.2f} dB PSNR, {ms(best):.0f} ms per image). The diffusion model matches the "
              "others in perceptual quality but is about 50× slower and invents content on unfamiliar scenes. We explain "
              "these results, document a failure of the standard diffusion formulation and its fix, and propose improvements.")})
B.append({"t": "toc"})
PB()

# ============================================================================ 1 introduction
H1("1. Introduction")
H2("1.1 The problem")
P("Light travelling through water is absorbed and scattered, and red wavelengths are lost within a few metres. The "
  "camera therefore records a blue-green, hazy, low-contrast image. A widely used model of this process is")
B.append({"t": "equation", "text": "I = J · t + B · (1 − t),     t = e^(−β·d)"})
P("where I is the recorded image, J the true scene, t the transmission (which falls with distance d, fastest for red "
  "light) and B the colour of the water. **Restoration** means recovering J from I. Because datasets with paired "
  "degraded and reference images exist, the task can be learned in a supervised way.")
H2("1.2 Objective")
P("Compare the four model families named in the assignment (**Autoencoder, Variational Autoencoder, GAN and "
  "Diffusion**) on the same task, the same data and the same network backbone, and answer three questions: "
  "which performs best, why, and how the results can be improved.")
H2("1.3 Summary of results")
BUL([
    f"**{len(beat)} of our 5 models beat every published method on EUVP** in both PSNR and LPIPS "
    f"(best published: {LABEL[best_base]}, {bb_psnr:.2f} dB).",
    f"**Best overall: {LABEL[best]}**, with the best average rank over seven measured factors "
    f"({avg[best]:.2f}, where 1 = best) and the fastest inference ({ms(best):.1f} ms per image).",
    f"**All models generalise to an unseen site** (HICRD), raising PSNR from {inp_h:.2f} dB to "
    f"{min(v(m, 'hicrd_test', 'PSNR') for m in rank_h):.2f}–{max(v(m, 'hicrd_test', 'PSNR') for m in rank_h):.2f} dB.",
    "**Diffusion looks good but is not faithful:** perceptual quality on par with the autoencoder, lowest PSNR, "
    "about 50× slower, and it invents content on unfamiliar scenes.",
    "**The standard diffusion formulation failed** (noise prediction) and was fixed by predicting v instead (Section 6.5).",
])

# ============================================================================ 2 data
H1("2. Data")
H2("2.1 Datasets and their roles")
TAB("t_data", ["Dataset", "Role", "Images", "Size used", "Notes"], [
    ["EUVP paired", "Training", "10,864 pairs", "random 256×256 crops", "underwater_dark 5,550 + imagenet 3,700 + scenes 2,185 = 11,435 pairs; 95 % used for training"],
    ["EUVP paired", "Validation", "571 pairs", "centre 256×256", "remaining 5 % (random, seed 42); used only to choose the best epoch"],
    ["EUVP test_samples", "Test", "515 pairs", "native size", "separate test set released with EUVP, with outputs of five published methods"],
    ["HICRD", "Test (unseen site)", "300 pairs", "480×256", "different site and camera (originally 1842×980); never used for training or selection"],
    ["UIEB raw-890", "Test (real-world)", "890 images", "short side 256", "no reference images available, so only no-reference metrics and visual inspection"],
], "Datasets used and their role in the study.", widths=[1650, 1500, 1250, 1600, 3746])
H2("2.2 Organisation and preprocessing")
BUL([
    "**Test data never influences training.** Models are trained on the EUVP training split; the best epoch is chosen "
    "on the EUVP validation split; all three test sets are used only once, at the end.",
    "**Pairs are matched by file name** (EUVP Inp/GTr; HICRD good_N with ref_N). All 1,700 + 300 HICRD pairs were "
    "checked to match one-to-one.",
    "**Published baselines** (FUnIE-GAN, FUnIE-GAN-UP, UGAN, UGAN-P, Deep-SESR) are their released outputs on the same "
    "515 EUVP test images, re-scored with our metric code so that every number is computed identically.",
    "**Preprocessing is minimal:** resizing, cropping and horizontal flips only, with no colour normalisation, so "
    "the models must learn the colour correction themselves.",
    "**HICRD's 1,700 training pairs were deliberately left out**, so that HICRD measures generalisation to a new site.",
])

# ============================================================================ 3 method
H1("3. Method")
H2("3.1 A shared U-Net backbone")
P("All models use the same U-Net (Ronneberger et al., 2015): an encoder that halves the resolution three times "
  "(256 → 32 pixels, 64 → 512 channels), a bottleneck, and a decoder that returns to full resolution, with skip "
  "connections between matching levels. Each level has two residual blocks with GroupNorm and SiLU. The choice is "
  "motivated by five properties:")
BUL([
    "**Pixel-aligned output.** Restoration maps an image to an image of the same size and content, which is exactly "
    "what an encoder–decoder does.",
    "**Two scales at once.** The 32×32 bottleneck sees the whole scene, which global colour and haze correction "
    "require; the decoder and skips restore fine detail.",
    "**The standard network of each family.** pix2pix uses a U-Net generator (Isola et al., 2017) and DDPM/SR3 a U-Net "
    "denoiser (Ho et al., 2020; Saharia et al., 2022), so every approach is tested in its usual form.",
    "**A controlled comparison.** Same backbone and similar size (44–58 M parameters), so differences come from the "
    "learning approach rather than network capacity.",
    "**Fully convolutional and fast:** any size with sides divisible by 8, about 6–12 ms per image.",
])
IMG(FIG1, 6.5, "How the shared U-Net is used by each of the four approaches.", "f_arch")
H2("3.2 The four model families")
TAB("t_models", ["Model", "How it uses the U-Net", "Training objective"], [
    ["Autoencoder (AE)", "Degraded image in, restored image out, in one pass", "L1 + 0.2·(1 − SSIM) + 0.1·VGG perceptual loss"],
    ["AE, no skips (ablation)", "Same network with the skip connections removed: a classic bottleneck autoencoder", "Same as the AE"],
    ["Conditional VAE", "Latent z (8×32×32) added at the bottleneck; prior p(z | I), posterior q(z | I, J) (Sohn et al., 2015)", "AE loss + 0.01·KL divergence, 5-epoch warm-up"],
    ["Conditional GAN", "U-Net generator and a 70×70 PatchGAN discriminator with spectral normalisation (Isola et al., 2017)", "AE loss + 0.01·least-squares adversarial loss"],
    ["Diffusion", "U-Net predicts v from the noisy image, the degraded image (6 input channels) and the timestep", "MSE on v; 1,000-step cosine schedule; 50 DDIM steps at test time"],
], "The four approaches and one ablation, all on the shared backbone.", widths=[2100, 4200, 3446])
H2("3.3 Training set-up")
rows = []
for m in ours:
    r = RUNS.get(m, {})
    ep = r.get("epochs") or (DIFF_TOTAL if m == "diffusion" else EP)
    rows.append([LABEL[m], PARAMS.get(m, "–"), str(ep), f"{ep * 679 / 1000:.0f}k",
                 f"{r.get('lr') or (1e-4 if m == 'diffusion' else 2e-4):g}", str(best_ep.get(m, "–"))])
TAB("t_train", ["Model", "Parameters", "Epochs", "Updates", "Learning rate", "Best epoch"], rows,
    "Training runs (batch size 16, 679 updates per epoch).", widths=[2400, 2346, 1100, 1200, 1400, 1300], align="num")
P("All runs use AdamW with a linear warm-up followed by cosine decay, gradient clipping at 1.0, bf16 mixed precision, "
  "random crops and horizontal flips, and one NVIDIA RTX 6000 Ada GPU (48 GB). The checkpoint with the best validation "
  "PSNR is kept. The diffusion model uses an exponential moving average of its weights (decay 0.999), a lower learning "
  "rate and more epochs, because each of its updates trains only one random noise level.")
IMG(OUT / "chart_curves.png", 6.5, "Validation PSNR during training. Diffusion is validated every 10 epochs on 64 "
    "images, the other models every epoch on 200 images, so their absolute levels are not directly comparable.", "f_curves")

# ============================================================================ 4 evaluation
H1("4. Evaluation protocol")
H2("4.1 Factors considered")
TAB("t_factors", ["Factor", "How it is measured", "Why it matters"], [
    ["Pixel fidelity", "PSNR in dB (higher is better)", "Is every pixel's colour and brightness right?"],
    ["Structural fidelity", "SSIM (higher is better)", "Are edges, contrast and structure preserved?"],
    ["Perceptual quality", "LPIPS, deep-feature distance (lower is better)", "Does it look like the reference to a person?"],
    ["Underwater colour and contrast", "UIQM, UCIQE (no reference needed)", "The only option for UIEB, but known to reward over-saturation"],
    ["Generalisation", "All metrics on HICRD, a site never trained on", "Will it work with a new camera or water type?"],
    ["Real-world behaviour", "Visual inspection of UIEB", "Over-correction or invented content"],
    ["Statistical reliability", "Paired Wilcoxon signed-rank test", "Is a difference real or chance?"],
    ["Speed", "Milliseconds per image, batch 1, one GPU", "Real-time use on robots and video"],
    ["Size and training cost", "Parameters; epoch of the best checkpoint", "Memory and compute budget"],
    ["Ease of training", "Stability and tuning effort observed", "How hard is it to make it work?"],
], "Every factor used to compare the models.", widths=[2300, 3500, 3946])
H2("4.2 Baselines and statistics")
P("The five published methods are compared through their released outputs on the EUVP test set; they were not "
  "retrained. To decide whether a difference between two of our models is real, each pair is compared on the same "
  "test images with a paired Wilcoxon signed-rank test; p < 0.05 is taken as significant.")

# ============================================================================ 5 results
PB()
H1("5. Results")
H2("5.1 EUVP test set")
metric_table("t_euvp", "euvp_test", [INPUT] + BASE + OURS + ABL, FULL,
             "EUVP test set (515 pairs). Bold marks the best value among published methods and ours; grey rows are the "
             "unrestored input and the failed ablation.")
H2("5.2 HICRD test set (unseen site)")
metric_table("t_hicrd", "hicrd_test", [INPUT] + OURS + ABL, FULL,
             "HICRD test set (300 pairs from a site never used in training). Published methods have no HICRD outputs.")
H2("5.3 UIEB (real-world, no reference)")
metric_table("t_uieb", "uieb_raw", [INPUT] + OURS + ABL, NOREF,
             "UIEB raw images (890, no reference available, so only no-reference metrics).")
IMG(OUT / "chart_metrics.png", 6.5, "PSNR and LPIPS on the two test sets that have reference images.", "f_bars")
H2("5.4 Statistical significance")
if not SIG.empty:
    rows, bold = [], []
    for i, x in enumerate(ours):
        for y in ours[i + 1:]:
            r = [f"{SHORT[x]} vs {SHORT[y]}"]
            for s_ in ("euvp_test", "hicrd_test"):
                d, p = sig(s_, "PSNR", x, y)
                r += ["–" if d is None else f"{d:+.2f} dB", "–" if p is None else fp(p).replace("p = ", "").replace("p < ", "< ")]
            rows.append(r)
    for i, r in enumerate(rows):
        for c in (2, 4):
            if r[c] != "–" and (r[c].startswith("<") or float(r[c]) < 0.05):
                bold.append((i, c))
    TAB("t_sig", ["Pair", "EUVP Δ PSNR", "EUVP p", "HICRD Δ PSNR", "HICRD p"], rows,
        "Paired tests on PSNR (Δ = first model minus second). Bold p-values are significant at 0.05.",
        widths=[3346, 1600, 1500, 1800, 1500], bold=bold, align="num")
    P(f"Most differences are significant. The exceptions are AE-no-skips vs CVAE on EUVP ({fp(sig('euvp_test', 'PSNR', 'ae_noskip', 'cvae')[1])}) "
      f"and AE-no-skips vs cGAN on HICRD ({fp(sig('hicrd_test', 'PSNR', 'ae_noskip', 'gan')[1])}), which are statistical ties.")
H2("5.5 Visual comparison")
P("The images below are taken at regular intervals through each test set, not hand-picked.")
IMG(DATA / "qual_euvp.png", 6.7, "EUVP test: every method on the same images.", "f_euvp")
IMG(DATA / "qual_hicrd.png", 6.5, "HICRD test: a site never seen in training.", "f_hicrd")
IMG(DATA / "qual_uieb.png", 6.2, "UIEB raw: real-world images without reference.", "f_uieb")
BUL([
    "**EUVP ({ref:f_euvp}):** all five models remove the colour cast convincingly and are hard to tell apart; "
    "diffusion is sometimes warmer or more saturated than the reference.",
    "**HICRD ({ref:f_hicrd}):** the single-pass models give muted but faithful colours. Diffusion invents bright red, "
    "orange and pink corals that are not in the scene; the CVAE keeps a green tint; the cGAN is slightly brown.",
    "**UIEB ({ref:f_uieb}):** the AE, cGAN and diffusion sometimes over-correct towards red; the AE without skips and "
    "the CVAE are more conservative.",
])

# ============================================================================ 6 discussion
PB()
H1("6. Discussion")
H2("6.1 Overall ranking")
srows, sbold = [], []
for i, m in enumerate(order):
    srows.append([LABEL[m]] + [str(x) for x in rank[m]] + [f"{avg[m]:.2f}"])
    sbold += [(i, j + 1) for j, x in enumerate(rank[m]) if x == 1]
sbold.append((0, len(FACTORS) + 1))
TAB("t_score", ["Model"] + [f[0] for f in FACTORS] + ["Average"], srows,
    "Rank of each model on each measured factor (1 = best of our five). A rank difference is not always significant "
    "(see {ref:t_sig}).", widths=[2200] + [920] * 7 + [1106], bold=sbold, align="num")
qual = {"ae": ["Easy and stable", "One output", "Low"], "ae_noskip": ["Easy and stable", "One output", "Low"],
        "cvae": ["Easy; KL weight needs tuning", "Can sample several", "Low; tint on a new site"],
        "gan": ["Two networks to balance", "One output", "Medium"],
        "diffusion": ["Slow; target choice critical", "Can sample several", "High on unseen data"]}
TAB("t_qual", ["Model", "Ease of training", "Output diversity", "Hallucination risk"],
    [[LABEL[m]] + qual[m] for m in order], "Qualitative factors, from the training runs and the visual comparison.",
    widths=[2400, 2800, 2100, 2446])

H2("6.2 Which model performs best")
CALL(f"Answer: {LABEL[best]}",
     f"Best average rank ({avg[best]:.2f}); the highest EUVP PSNR ({v(best, 'euvp_test', 'PSNR'):.2f} dB) and lowest EUVP "
     f"LPIPS ({v(best, 'euvp_test', 'LPIPS'):.3f}); the best SSIM and LPIPS on the unseen HICRD site; and the smallest, "
     f"fastest network ({ms(best):.1f} ms per image). The **autoencoder with skips** is a close second and has the best "
     f"PSNR on HICRD ({v('ae', 'hicrd_test', 'PSNR'):.2f} dB).")
TAB("t_usecase", ["If the priority is…", "Use", "Because"], [
    ["the most accurate restoration", LABEL[best], "best fidelity and perceptual scores; significantly better than the AE and cGAN"],
    ["robustness on a new site", "Autoencoder (AE)", "best HICRD PSNR and no invented content"],
    ["real-time video on a robot", LABEL[best], f"{ms(best):.0f} ms per image and the smallest model"],
    ["several plausible restorations", "CVAE or diffusion", "both can sample, but generalise worse and (diffusion) are slow"],
    ["best appearance, cost no object", "Diffusion, in-domain only", "LPIPS on par with the AE, but risky on unseen data"],
], "Recommended model by use case.", widths=[2700, 2300, 4746])

H2("6.3 Why the simplest models win")
BUL([
    "**The task has one correct answer.** Each degraded image has a single reference, and PSNR, SSIM and LPIPS all "
    "compare against it. A model trained with a reconstruction loss directly predicts the best average answer, which "
    "is what these metrics reward.",
    "**Generative models trade fidelity for realism.** The GAN and the diffusion model are built to produce *a* "
    "plausible image, not *the* reference. When unsure they invent texture or colour, which costs PSNR and, on new "
    "data, causes hallucinations.",
    "**About 11,000 training pairs is small for generative models.** Diffusion in particular learns a whole image "
    "distribution and benefits most from more data and longer training.",
])

H2("6.4 Observations model by model")
BUL([
    f"**Skip connections matter less than expected.** Without them the AE is better on EUVP ({-de:+.2f} dB, {fp(pe)}) and "
    f"slightly worse on HICRD PSNR ({-dh:+.2f} dB, {fp(ph)}) while better in SSIM and LPIPS. Restoration is mainly a "
    "global colour and haze correction, which the 32×32 bottleneck captures; skips may let some of the input's colour "
    "cast pass straight to the output (our interpretation).",
    f"**The cGAN trades pixel accuracy for realism:** {dg:+.2f} dB PSNR against the AE on EUVP ({fp(pg)}), with similar "
    f"LPIPS ({v('gan', 'euvp_test', 'LPIPS'):.3f} vs {v('ae', 'euvp_test', 'LPIPS'):.3f}), the expected effect of the adversarial loss.",
    f"**The CVAE matches the AE on EUVP but generalises worst:** its HICRD LPIPS ({v('cvae', 'hicrd_test', 'LPIPS'):.3f}) is "
    f"worse than the unrestored input ({v(INPUT, 'hicrd_test', 'LPIPS'):.3f}). Its learned latent prior fits EUVP and "
    "transfers poorly to a new site.",
    f"**Diffusion has the lowest PSNR but competitive perceptual quality:** {v('diffusion', 'euvp_test', 'PSNR'):.2f} dB, yet "
    f"LPIPS {v('diffusion', 'euvp_test', 'LPIPS'):.3f}, on par with the AE and better than every published method. It needs "
    f"50 network passes per image ({ms('diffusion'):.0f} ms vs {ms('ae'):.0f} ms for the AE).",
    f"**No-reference metrics can mislead:** the failed noise-prediction diffusion model has the *highest* UIQM on EUVP "
    f"({v('diffusion_eps', 'euvp_test', 'UIQM'):.2f}) although it is the least faithful model. UIQM and UCIQE reward strong "
    "colour and contrast rather than correctness, so UIEB results are reported but not used for ranking.",
])

H2("6.5 Diffusion: why the first attempt failed")
P("The first diffusion model was trained to predict the added noise (ε-prediction), the standard choice in DDPM "
  "(Ho et al., 2020). With the cosine noise schedule (Nichol & Dhariwal, 2021) the last timestep is almost pure noise "
  "(ᾱ ≈ 2×10⁻⁹). There the noise equals the network's input, so predicting it carries no information about the clean "
  "image. The first sampling step therefore produced a random image whose overall colour was never corrected "
  f"({v('diffusion_eps', 'euvp_test', 'PSNR'):.2f} dB, worse than the unrestored input), and validation PSNR even fell "
  "during training as the network learned to trust its noisy input more. Predicting **v** instead (Salimans & Ho, "
  "2022) makes the target equal to the clean image at that step, forcing the network to restore from the degraded "
  f"image; this is the remedy recommended by Lin et al. (2024) and raised the result to {v('diffusion', 'euvp_test', 'PSNR'):.2f} dB.")
IMG(DATA / "ablation_diffusion.png", 4.4, "The same images restored by ε-prediction (failed) and v-prediction diffusion.", "f_abl")

# ============================================================================ 7 improvements
H1("7. How the results can be improved")
H2("7.1 For all models")
BUL([
    "**More diverse training data:** add HICRD's 1,700 training pairs, LSUI or UIEB references, so the models see more "
    "water types and cameras. This targets the generalisation gap on HICRD directly.",
    "**Physics-guided restoration:** predict the transmission t and water colour B and invert I = J·t + B(1 − t), or add "
    "a loss requiring the output to reproduce the input through this model. This constrains colour and should reduce hallucination.",
    "**Physics-based augmentation:** synthesise degraded images from clean ones with different attenuation coefficients "
    "(Jerlov water types) to cover more conditions.",
    "**Higher resolution and a perceptual colour space** (for example an L1 loss in Lab) for sharper detail and more accurate colour.",
    "**Two or three random seeds per model,** reporting mean ± standard deviation, so differences below 0.3 dB can be trusted.",
])
H2("7.2 Model by model")
TAB("t_improve", ["Model", "Weakness observed", "Proposed improvement"], [
    ["Autoencoder (AE)", "Over-corrects towards red on some UIEB images", "colour-constancy or Lab-space loss; attention blocks at the bottleneck"],
    ["AE, no skips", "Slightly lower PSNR than the AE on the unseen site", "attention or transformer blocks at the bottleneck; more diverse data"],
    ["Conditional VAE", "Green tint and poor LPIPS on HICRD", "tune the KL weight; use the prior mean or average several samples at test time"],
    ["Conditional GAN", "Lowest PSNR of the single-pass models", "tune the adversarial weight; hinge or relativistic loss; longer training"],
    ["Diffusion", "About 50× slower than the AE; hallucinates on unseen data", "start sampling from the degraded image (residual or SDEdit-style diffusion); fewer steps via distillation or consistency models; average several samples"],
], "Weaknesses observed and proposed improvements.", widths=[2100, 3200, 4446])

# ============================================================================ 8 limitations, 9 conclusion
H1("8. Limitations")
BUL([
    "**One training run per model.** Differences below about 0.3 dB should be confirmed with more seeds.",
    "**Published baselines were not retrained.** Their outputs come from the EUVP release; FUnIE-GAN in particular is a "
    "much smaller real-time network, so the comparison shows where our models stand rather than a like-for-like contest.",
    "**UIEB reference images were unavailable,** so UIEB is judged only with UIQM/UCIQE and by eye.",
    "**Validation PSNR is not comparable between diffusion and the other models** (64 vs 200 images); all conclusions use the test sets.",
])
H1("9. Conclusion")
P(f"On a controlled comparison with a shared U-Net backbone, all four generative-model families learn to restore "
  f"underwater images, and {len(beat)} of the 5 models surpass every published method on EUVP. For this task, where each "
  f"input has one correct answer, the simplest approach wins: an autoencoder without skip connections gives the most "
  f"accurate restorations and is the fastest. Generative models add the ability to sample several outputs and "
  f"produce visually convincing results, but at a cost in fidelity, speed and, on unfamiliar scenes, reliability. "
  f"Physics-guided training and more diverse data are the most promising next steps.")

PB()
B.append({"t": "refs", "items": [
    "Fabbri, C., Islam, M. J., Sattar, J. (2018). Enhancing underwater imagery using generative adversarial networks. ICRA.",
    "Goodfellow, I., et al. (2014). Generative adversarial nets. NeurIPS.",
    "Han, J., et al. (2022). Underwater image restoration via contrastive learning and a real-world dataset. Remote Sensing.",
    "Ho, J., Jain, A., Abbeel, P. (2020). Denoising diffusion probabilistic models. NeurIPS.",
    "Islam, M. J., Luo, P., Sattar, J. (2020). Simultaneous enhancement and super-resolution of underwater imagery for improved visual perception. RSS.",
    "Islam, M. J., Xia, Y., Sattar, J. (2020). Fast underwater image enhancement for improved visual perception. IEEE Robotics and Automation Letters.",
    "Isola, P., Zhu, J.-Y., Zhou, T., Efros, A. A. (2017). Image-to-image translation with conditional adversarial networks. CVPR.",
    "Kingma, D. P., Welling, M. (2014). Auto-encoding variational Bayes. ICLR.",
    "Li, C., et al. (2020). An underwater image enhancement benchmark dataset and beyond. IEEE Transactions on Image Processing.",
    "Lin, S., Liu, B., Li, J., Yang, X. (2024). Common diffusion noise schedules and sample steps are flawed. WACV.",
    "Mao, X., et al. (2017). Least squares generative adversarial networks. ICCV.",
    "Nichol, A., Dhariwal, P. (2021). Improved denoising diffusion probabilistic models. ICML.",
    "Panetta, K., Gao, C., Agaian, S. (2016). Human-visual-system-inspired underwater image quality measures. IEEE Journal of Oceanic Engineering.",
    "Ronneberger, O., Fischer, P., Brox, T. (2015). U-Net: convolutional networks for biomedical image segmentation. MICCAI.",
    "Saharia, C., et al. (2022). Image super-resolution via iterative refinement. IEEE TPAMI.",
    "Salimans, T., Ho, J. (2022). Progressive distillation for fast sampling of diffusion models. ICLR.",
    "Sohn, K., Lee, H., Yan, X. (2015). Learning structured output representation using deep conditional generative models. NeurIPS.",
    "Song, J., Meng, C., Ermon, S. (2021). Denoising diffusion implicit models. ICLR.",
    "Wang, Z., Bovik, A. C., Sheikh, H. R., Simoncelli, E. P. (2004). Image quality assessment: from error visibility to structural similarity. IEEE TIP.",
    "Yang, M., Sowmya, A. (2015). An underwater color image quality evaluation metric. IEEE TIP.",
    "Zhang, R., Isola, P., Efros, A. A., Shechtman, E., Wang, O. (2018). The unreasonable effectiveness of deep features as a perceptual metric. CVPR.",
]})

json.dump(B, open(OUT / "spec.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("spec.json with", len(B), "blocks;", "interim diffusion" if interim else "final", "| best:", best)
