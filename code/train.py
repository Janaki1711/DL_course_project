"""Train one of the models on paired data.

Examples (run inside tmux, pin a GPU with CUDA_VISIBLE_DEVICES):
    CUDA_VISIBLE_DEVICES=0 python train.py --model ae        --name ae
    CUDA_VISIBLE_DEVICES=0 python train.py --model ae_noskip --name ae_noskip
    CUDA_VISIBLE_DEVICES=1 python train.py --model cvae      --name cvae
    CUDA_VISIBLE_DEVICES=1 python train.py --model gan       --name gan
    CUDA_VISIBLE_DEVICES=2 python train.py --model diffusion --name diffusion --epochs 300 --lr 1e-4

Quick smoke test (tiny subset, 1 epoch):
    python train.py --model ae --name smoke --limit 64 --epochs 1 --bs 4
"""
import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image

from uwr.data import PairedCSV
from uwr.losses import ReconLoss, lsgan_d_loss, lsgan_g_loss
from uwr.models import MODELS, build_model


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--name", required=True, help="run name; outputs go to <runs_dir>/<name>")
    ap.add_argument("--splits", default="~/uw_restoration/data/processed/splits")
    ap.add_argument("--train_csv", default="euvp_train.csv")
    ap.add_argument("--val_csv", default="euvp_val.csv")
    ap.add_argument("--runs_dir", default="~/uw_restoration/checkpoints")
    # optimisation
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--amp", type=int, default=1, help="bf16 autocast")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="use only N training pairs (debugging)")
    ap.add_argument("--resume", action="store_true")
    # backbone (shared by all models)
    ap.add_argument("--base_ch", type=int, default=64)
    ap.add_argument("--ch_mults", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--n_res", type=int, default=2)
    # losses
    ap.add_argument("--w_ssim", type=float, default=0.2)
    ap.add_argument("--w_perc", type=float, default=0.1)
    ap.add_argument("--w_adv", type=float, default=0.01, help="GAN adversarial weight (rel. to L1=1)")
    ap.add_argument("--beta_kl", type=float, default=0.01, help="CVAE KL weight")
    ap.add_argument("--kl_warmup", type=int, default=5, help="epochs to ramp KL weight from 0")
    ap.add_argument("--z_ch", type=int, default=8)
    # diffusion
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--pred", choices=["v", "eps"], default="v", help="diffusion target: v (default) or eps (ablation)")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay (0 = off); used for diffusion")
    # validation
    ap.add_argument("--val_every", type=int, default=1)
    ap.add_argument("--val_n", type=int, default=200)
    ap.add_argument("--val_steps", type=int, default=20, help="DDIM steps during validation")
    return ap.parse_args(argv)


@torch.no_grad()
def update_ema(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.mul_(decay).add_(pm.detach(), alpha=1 - decay)
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)


@torch.no_grad()
def safe_save(obj, path):
    """Write to a temp file then rename, so a power-off mid-save never corrupts the checkpoint."""
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def validate(model, loader, args, device, n):
    from uwr.metrics import psnr, ssim
    model.eval()
    ps, ss, shown = [], [], None
    for batch in loader:
        x, y = batch["input"].to(device), batch["target"].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bool(args.amp) and device.type == "cuda"):
            pred = model.restore(x, steps=args.val_steps) if args.model == "diffusion" else model.restore(x)
        pred = pred.float().clamp(0, 1)
        if shown is None:
            shown = torch.cat([x[:4], pred[:4], y[:4]])
        for p, g in zip(pred, y):
            pa = (p.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            ga = (g.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
            ps.append(psnr(pa, ga))
            ss.append(ssim(pa, ga))
        if len(ps) >= n:
            break
    model.train()
    return float(np.mean(ps)), float(np.mean(ss)), shown


def main(argv=None):
    args = get_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    splits = Path(os.path.expanduser(args.splits))
    run = Path(os.path.expanduser(args.runs_dir)) / args.name
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(vars(args), indent=2))

    train_ds = PairedCSV(splits / args.train_csv, train=True, crop=args.crop, limit=args.limit)
    val_ds = PairedCSV(splits / args.val_csv, train=False, crop=args.crop, limit=args.val_n, center=True)
    train_dl = DataLoader(train_ds, batch_size=args.bs, shuffle=True, num_workers=args.workers,
                          pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)
    val_bs = 8 if args.model == "diffusion" else 16
    val_dl = DataLoader(val_ds, batch_size=val_bs, shuffle=False, num_workers=min(4, args.workers))

    model = build_model(args.model, args).to(device)
    n_params = sum(p.numel() for n_, p in model.named_parameters() if not n_.startswith("D."))
    print(f"model={args.model} params={n_params / 1e6:.2f}M train={len(train_ds)} val={len(val_ds)} device={device}")

    is_gan = args.model == "gan"
    g_params = model.G.parameters() if is_gan else model.parameters()
    betas = (0.5, 0.999) if is_gan else (0.9, 0.999)
    opt = torch.optim.AdamW(g_params, lr=args.lr, betas=betas, weight_decay=0.0)
    opt_d = torch.optim.AdamW(model.D.parameters(), lr=args.lr, betas=betas) if is_gan else None
    total_steps = args.epochs * len(train_dl)
    warm = min(1000, total_steps // 20 + 1)
    lr_fn = lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    sched_d = torch.optim.lr_scheduler.LambdaLR(opt_d, lr_fn) if is_gan else None

    recon = ReconLoss(args.w_ssim, args.w_perc).to(device) if args.model != "diffusion" else None
    use_ema = args.model == "diffusion" and args.ema > 0
    ema = copy.deepcopy(model).eval() if use_ema else None

    start_epoch, step, best = 0, 0, -1.0
    ckpt_last = run / "last.pt"
    if args.resume and ckpt_last.exists():
        ck = torch.load(ckpt_last, map_location=device)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if is_gan:
            opt_d.load_state_dict(ck["opt_d"]); sched_d.load_state_dict(ck["sched_d"])
        if use_ema:
            ema.load_state_dict(ck["ema"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        print(f"resumed from epoch {start_epoch}")

    writer = SummaryWriter(run / "tb")
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=bool(args.amp) and device.type == "cuda")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        t0, agg = time.time(), {}
        for batch in train_dl:
            x, y = batch["input"].to(device, non_blocking=True), batch["target"].to(device, non_blocking=True)
            logs = {}
            if args.model in ("ae", "ae_noskip"):
                with torch.autocast(**amp):
                    pred = model(x)
                loss, logs = recon(pred.float(), y)
            elif args.model == "cvae":
                with torch.autocast(**amp):
                    pred, kl = model(x, y)
                rec, logs = recon(pred.float(), y)
                beta = args.beta_kl * min(1.0, (epoch + 1) / max(1, args.kl_warmup))
                loss = rec + beta * kl.float()
                logs["kl"] = float(kl.detach())
            elif args.model == "gan":
                with torch.autocast(**amp):
                    pred = model.G(x)
                    d_loss = lsgan_d_loss(model.D(x, y), model.D(x, pred.detach()))
                opt_d.zero_grad(set_to_none=True)
                d_loss.float().backward()
                opt_d.step(); sched_d.step()
                with torch.autocast(**amp):
                    g_adv = lsgan_g_loss(model.D(x, pred))
                rec, logs = recon(pred.float(), y)
                loss = rec + args.w_adv * g_adv.float()
                logs.update(d=float(d_loss.detach()), g_adv=float(g_adv.detach()))
            else:  # diffusion
                with torch.autocast(**amp):
                    loss = model.loss(x, y)
                loss = loss.float()
                logs["mse"] = float(loss.detach())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.G.parameters() if is_gan else model.parameters(), 1.0)
            opt.step(); sched.step()
            if use_ema:
                update_ema(ema, model, args.ema)
            step += 1
            logs["loss"] = float(loss.detach())
            for k, v in logs.items():
                agg[k] = agg.get(k, 0.0) + v
            if step % 50 == 0:
                for k, v in logs.items():
                    writer.add_scalar(f"train/{k}", v, step)
                writer.add_scalar("train/lr", sched.get_last_lr()[0], step)

        n = len(train_dl)
        msg = " ".join(f"{k}={v / n:.4f}" for k, v in agg.items())
        print(f"epoch {epoch + 1}/{args.epochs} {msg} ({time.time() - t0:.0f}s)", flush=True)

        if (epoch + 1) % args.val_every == 0 or epoch + 1 == args.epochs:
            vm = ema if use_ema else model
            vp, vs, grid = validate(vm, val_dl, args, device, args.val_n)
            writer.add_scalar("val/psnr", vp, step); writer.add_scalar("val/ssim", vs, step)
            save_image(grid, run / f"val_epoch{epoch + 1:03d}.png", nrow=4)
            print(f"  val PSNR={vp:.2f} SSIM={vs:.4f}", flush=True)
            state = {"model": (ema if use_ema else model).state_dict(), "args": vars(args), "epoch": epoch,
                     "val_psnr": vp, "val_ssim": vs}
            if vp > best:
                best = vp
                safe_save(state, run / "best.pt")
                print(f"  new best -> {run / 'best.pt'}")

        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
              "epoch": epoch, "step": step, "best": best, "args": vars(args)}
        if is_gan:
            ck.update(opt_d=opt_d.state_dict(), sched_d=sched_d.state_dict())
        if use_ema:
            ck["ema"] = ema.state_dict()
        safe_save(ck, ckpt_last)

    writer.close()
    print(f"finished. best val PSNR={best:.2f}")


if __name__ == "__main__":
    main()
