"""Diagnose the conditional diffusion model on validation images.

  python diag_diffusion.py            (uses GPU 0 by default; set CUDA_VISIBLE_DEVICES)

Prints:
  1. identity PSNR (degraded input vs ground truth) as the reference floor
  2. one-step x0 prediction PSNR at several noise levels t: tells whether the network learned to denoise
  3. full DDIM sampling PSNR for several step counts, bf16 vs fp32, EMA vs raw weights
and saves a picture grid to checkpoints/diffusion/diag.png.
"""
import math
import os
import sys
from argparse import Namespace
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from uwr.data import PairedCSV
from uwr.models import build_model

RUN = Path(os.path.expanduser("~/uw_restoration/checkpoints/diffusion"))
SPLITS = Path(os.path.expanduser("~/uw_restoration/data/processed/splits"))
dev = torch.device("cuda")
torch.manual_seed(0)


def psnr(a, b):
    mse = ((a.float().clamp(0, 1) - b.float()) ** 2).flatten(1).mean(1)
    return (10 * torch.log10(1 / mse)).mean().item()


def load(path, key="model"):
    ck = torch.load(path, map_location=dev)
    m = build_model("diffusion", Namespace(**ck["args"])).to(dev).eval()
    m.load_state_dict(ck[key])
    return m, ck


ema, ck_best = load(RUN / "best.pt")
print(f"best.pt: epoch {ck_best['epoch'] + 1}, logged val PSNR {ck_best.get('val_psnr', float('nan')):.2f}")
raw, _ = load(RUN / "last.pt", "model")

ds = PairedCSV(SPLITS / "euvp_val.csv", train=False, crop=256, limit=32, center=True)
b = next(iter(DataLoader(ds, batch_size=32)))
x, y = b["input"].to(dev), b["target"].to(dev)
print(f"\n1) identity (degraded input vs GT): PSNR {psnr(x, y):.2f}")

print("\n2) one-step x0 prediction from noisy GT (fp32, EMA)")
with torch.no_grad():
    for t_ in [round(f * (ema.T - 1)) for f in (0, .05, .1, .25, .5, .75, .9, 1)]:
        t = torch.full((x.shape[0],), t_, device=dev, dtype=torch.long)
        a = ema.ac[t][:, None, None, None]
        eps = torch.randn_like(y)
        xt = a.sqrt() * (y * 2 - 1) + (1 - a).sqrt() * eps
        eh = ema.net(torch.cat([xt, x * 2 - 1], 1), t)
        x0 = ((xt - (1 - a).sqrt() * eh) / a.sqrt()).clamp(-1, 1)
        mse_eps = ((eh - eps) ** 2).mean().item()
        print(f"   t={t_:4d}  alpha_bar={a.flatten()[0].item():.2e}  eps MSE={mse_eps:.4f}  x0 PSNR={psnr((x0 + 1) / 2, y):.2f}")

print("\n3) full DDIM sampling")
outs = {}
for name, m in [("EMA", ema), ("raw", raw)]:
    for steps in [20, 50, 100]:
        for amp in [True, False]:
            if name == "raw" and (steps != 50):
                continue
            torch.manual_seed(0)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                out = m.restore(x, steps=steps).float()
            outs[(name, steps, amp)] = out
            print(f"   {name:3s} steps={steps:3d} {'bf16' if amp else 'fp32'}: PSNR {psnr(out, y):.2f}"
                  f"   mean colour out={out.mean((0, 2, 3)).tolist()}")
print(f"   GT mean colour = {y.mean((0, 2, 3)).tolist()}")

grid = torch.cat([x[:6], outs[("EMA", 50, True)][:6], outs[("EMA", 50, False)][:6], y[:6]])
save_image(grid, RUN / "diag.png", nrow=6)
print(f"\nsaved {RUN / 'diag.png'}  (rows: input / EMA bf16 / EMA fp32 / ground truth)")
