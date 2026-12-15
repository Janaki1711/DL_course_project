"""Evaluate trained models, published baselines, or the raw input on the test sets.

    # a trained model on all test sets
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --ckpt ~/uw_restoration/checkpoints/ae/best.pt
    # diffusion with 50 DDIM steps
    CUDA_VISIBLE_DEVICES=0 python evaluate.py --ckpt ~/uw_restoration/checkpoints/diffusion/best.pt --steps 50
    # published baselines' outputs shipped with EUVP (FUnIE-GAN, UGAN, Deep-SESR)
    python evaluate.py --baselines
    # "no restoration" reference row: metrics of the degraded input itself
    python evaluate.py --identity

Writes results/<name>/<set>_per_image.csv, results/<name>/<set>_restored/*.png, and appends one
row per (method, set) to results/summary.csv.
"""
import argparse
import json
import os
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from uwr.data import PairedCSV
from uwr.metrics import LPIPS, psnr, ssim, uciqe, uiqm
from uwr.models import build_model

TEST_SETS = ["euvp_test", "hicrd_test", "uieb_raw"]


def to_uint8(t):
    return (t.float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def run_set(name, set_name, csv, restore_fn, out_root, device, lpips_fn, save_n, limit=None):
    ds = PairedCSV(csv, train=False, limit=limit)
    save_dir = out_root / name / f"{set_name}_restored"
    save_dir.mkdir(parents=True, exist_ok=True)
    rows, times = [], []
    for i in range(len(ds)):
        item = ds[i]
        x = item["input"][None].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = restore_fn(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        p = to_uint8(pred[0])
        r = {"image": Path(item["name"]).name, "UIQM": uiqm(p), "UCIQE": uciqe(p)}
        if "target" in item:
            g = to_uint8(item["target"])
            r.update(PSNR=psnr(p, g), SSIM=ssim(p, g), LPIPS=lpips_fn(p, g))
        rows.append(r)
        if i < save_n:
            Image.fromarray(p).save(save_dir / (Path(item["name"]).stem + ".png"))
    df = pd.DataFrame(rows)
    df.to_csv(out_root / name / f"{set_name}_per_image.csv", index=False)
    summary = {"method": name, "set": set_name, "n": len(df)}
    for k in ["PSNR", "SSIM", "LPIPS", "UIQM", "UCIQE"]:
        if k in df:
            summary[k] = round(float(df[k].mean()), 4)
            summary[k + "_std"] = round(float(df[k].std()), 4)
    warm = times[3:] if len(times) > 5 else times
    summary["ms_per_image"] = round(1000 * float(np.mean(warm)), 2)
    print("  " + json.dumps(summary))
    return summary


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--ckpt", help="path to best.pt")
    g.add_argument("--baselines", action="store_true")
    g.add_argument("--identity", action="store_true")
    ap.add_argument("--splits", default="~/uw_restoration/data/processed/splits")
    ap.add_argument("--results", default="~/uw_restoration/results")
    ap.add_argument("--sets", nargs="+", default=TEST_SETS)
    ap.add_argument("--steps", type=int, default=50, help="DDIM steps for diffusion")
    ap.add_argument("--save_n", type=int, default=1000, help="restored images to save per set")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--name", default=None, help="method name in the results table")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = Path(os.path.expanduser(a.splits))
    out = Path(os.path.expanduser(a.results))
    out.mkdir(parents=True, exist_ok=True)
    lp = LPIPS(device)
    summaries = []

    if a.baselines:
        for csv in sorted(splits.glob("baseline_*.csv")):
            m = csv.stem.replace("baseline_", "")
            print(f"baseline {m} on euvp_test")
            summaries.append(run_set(m, "euvp_test", csv, lambda x: x, out, device, lp, 0, a.limit))
    else:
        if a.identity:
            name, fn = a.name or "input (no restoration)", (lambda x: x)
        else:
            ck = torch.load(os.path.expanduser(a.ckpt), map_location=device)
            targs = Namespace(**ck["args"])
            model = build_model(targs.model, targs).to(device).eval()
            model.load_state_dict(ck["model"])
            name = a.name or targs.name
            print(f"loaded {targs.model} from epoch {ck['epoch'] + 1} (val PSNR {ck.get('val_psnr', float('nan')):.2f})")

            @torch.no_grad()
            def fn(x):
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    return model.restore(x, steps=a.steps) if targs.model == "diffusion" else model.restore(x)
        for s in a.sets:
            csv = splits / f"{s}.csv"
            if not csv.exists():
                print(f"skip {s}: {csv} not found")
                continue
            print(f"{name} on {s}")
            summaries.append(run_set(name, s, csv, fn, out, device, lp, a.save_n, a.limit))

    table = out / "summary.csv"
    new = pd.DataFrame(summaries)
    if table.exists():
        old = pd.read_csv(table)
        keys = set(zip(new["method"], new["set"]))
        old = old[[(m, s) not in keys for m, s in zip(old["method"], old["set"])]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(table, index=False)
    print(f"\nsummary -> {table}")


if __name__ == "__main__":
    main()
