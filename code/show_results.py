"""Print the results tables and paired significance tests.

  python show_results.py                 # tables for every test set + Wilcoxon tests on PSNR / SSIM
  python show_results.py --metric LPIPS  # test another metric

Rows whose method starts with "smoke" are ignored.
"""
import argparse
import itertools
import os
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="~/uw_restoration/results")
ap.add_argument("--metric", nargs="+", default=["PSNR", "SSIM"])
ap.add_argument("--models", nargs="+", default=["ae", "ae_noskip", "cvae", "gan", "diffusion", "diffusion_eps"])
a = ap.parse_args()
R = Path(os.path.expanduser(a.results))

pd.set_option("display.width", 200)
d = pd.read_csv(R / "summary.csv")
d = d[~d["method"].str.startswith("smoke")]
cols = [c for c in ["n", "PSNR", "SSIM", "LPIPS", "UIQM", "UCIQE", "ms_per_image"] if c in d]
print("Higher is better for PSNR, SSIM, UIQM, UCIQE; lower is better for LPIPS.")
for s in ["euvp_test", "hicrd_test", "uieb_raw"]:
    t = d[d["set"] == s].set_index("method")[cols].dropna(axis=1, how="all")
    if len(t):
        print(f"\n=== {s} ===")
        print(t.round(3).to_string())


def per_image(method, s):
    f = R / method / f"{s}_per_image.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    df["key"] = df["image"].map(lambda n: Path(str(n)).stem)
    return df.set_index("key")


print("\n=== paired Wilcoxon signed-rank tests (same test images; p < 0.05 = difference is real) ===")
for s in ["euvp_test", "hicrd_test"]:
    tabs = {m: per_image(m, s) for m in a.models}
    tabs = {m: t for m, t in tabs.items() if t is not None}
    for metric in a.metric:
        print(f"\n{s}  {metric}")
        for m1, m2 in itertools.combinations(tabs, 2):
            j = tabs[m1][[metric]].merge(tabs[m2][[metric]], left_index=True, right_index=True, suffixes=("_1", "_2")).dropna()
            if len(j) < 10:
                continue
            diff = j[f"{metric}_1"] - j[f"{metric}_2"]
            p = wilcoxon(j[f"{metric}_1"], j[f"{metric}_2"]).pvalue
            print(f"  {m1:>13s} - {m2:<13s}  mean diff {diff.mean():+8.4f}   p = {p:.2g}{'   *' if p < 0.05 else ''}")
