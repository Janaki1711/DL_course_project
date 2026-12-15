"""Build split CSVs and resized copies of the datasets.

Expected layout under --data_root (as downloaded):
    EUVP/Paired/{underwater_dark,underwater_imagenet,underwater_scenes}/{trainA,trainB}
    EUVP/test_samples/{Inp,GTr}
    EUVP/eval_data/euvp_test/<method>/<method>/      (published baselines' outputs)
    HICRD/HICRD_paired/{trainA_paired,trainB_paired,testA,testB}
    UIEB/raw-890

Outputs (under --data_root/processed):
    splits/euvp_train.csv, euvp_val.csv, euvp_test.csv
    splits/hicrd_train.csv, hicrd_test.csv           (resized to 480x256, aspect kept)
    splits/uieb_raw.csv                               (no reference; short side 256, /16)
    splits/baseline_<method>.csv                      (input = method output, target = GT)

Usage:  python prepare_data.py --data_root ~/uw_restoration/data
"""
import argparse
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def images(d):
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in IMG_EXT)


def write_csv(rows, path):
    pd.DataFrame(rows, columns=["input", "target"]).to_csv(path, index=False)
    print(f"  {path.name:28s} {len(rows):6d} rows")


def _resize_job(job):
    src, dst, size = job
    if not dst.exists():
        im = Image.open(src).convert("RGB")
        if size == "uieb":
            w, h = im.size
            s = 256 / min(w, h)
            nw, nh = round(w * s), round(h * s)
            im = im.resize((nw, nh), Image.BICUBIC)
            cw, ch = nw // 16 * 16, nh // 16 * 16
            l, t = (nw - cw) // 2, (nh - ch) // 2
            im = im.crop((l, t, l + cw, t + ch))
        else:
            im = im.resize(size, Image.BICUBIC)
        dst.parent.mkdir(parents=True, exist_ok=True)
        im.save(dst)
    return str(dst)


def resize_all(jobs, workers):
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_resize_job, jobs, chunksize=16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hicrd_size", type=int, nargs=2, default=[480, 256], help="W H")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()

    root = Path(os.path.expanduser(a.data_root)).resolve()
    out = root / "processed"
    splits = out / "splits"
    splits.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- EUVP
    print("EUVP")
    pairs = []
    for sub in ["underwater_dark", "underwater_imagenet", "underwater_scenes"]:
        d = root / "EUVP" / "Paired" / sub
        tb = {p.name for p in images(d / "trainB")}
        sub_pairs = [(str(p), str(d / "trainB" / p.name)) for p in images(d / "trainA") if p.name in tb]
        print(f"  {sub:20s} {len(sub_pairs)} pairs")
        pairs += sub_pairs
    random.Random(a.seed).shuffle(pairs)
    n_val = int(len(pairs) * a.val_frac)
    write_csv(pairs[n_val:], splits / "euvp_train.csv")
    write_csv(pairs[:n_val], splits / "euvp_val.csv")

    ts = root / "EUVP" / "test_samples"
    gt = {p.name: p for p in images(ts / "GTr")}
    test = [(str(p), str(gt[p.name])) for p in images(ts / "Inp") if p.name in gt]
    write_csv(test, splits / "euvp_test.csv")

    gt_by_stem = {p.stem: p for p in gt.values()}
    ev = root / "EUVP" / "eval_data" / "euvp_test"
    if ev.exists():
        for m in sorted(p.name for p in ev.iterdir() if p.is_dir()):
            mdir = ev / m / m if (ev / m / m).exists() else ev / m
            rows = [(str(p), str(gt_by_stem[p.stem])) for p in images(mdir) if p.stem in gt_by_stem]
            if rows:
                write_csv(rows, splits / f"baseline_{m}.csv")
            else:
                print(f"  baseline {m}: no file names matched the GT names - check manually")

    # --------------------------------------------------------------- HICRD
    print("HICRD")
    hd = root / "HICRD" / "HICRD_paired"
    size = tuple(a.hicrd_size)
    for split, da, db, rule in [("train", "trainA_paired", "trainB_paired", lambda n: n.replace("_good_", "_ref_")),
                                ("test", "testA", "testB", lambda n: n.replace("test", "test_ref", 1))]:
        jobs, rows = [], []
        for p in images(hd / da):
            q = hd / db / rule(p.name)
            if not q.exists():
                continue
            pi = out / f"hicrd_{split}" / "input" / p.name
            pt = out / f"hicrd_{split}" / "target" / p.name
            jobs += [(p, pi, size), (q, pt, size)]
            rows.append((str(pi), str(pt)))
        resize_all(jobs, a.workers)
        write_csv(rows, splits / f"hicrd_{split}.csv")

    # ---------------------------------------------------------------- UIEB
    print("UIEB (no reference)")
    ud = root / "UIEB" / "raw-890"
    if ud.exists():
        jobs = [(p, out / "uieb_raw" / (p.stem + ".png"), "uieb") for p in images(ud)]
        done = resize_all(jobs, a.workers)
        write_csv([(d, "") for d in done], splits / "uieb_raw.csv")

    print(f"\nDone. Splits in {splits}")


if __name__ == "__main__":
    main()
