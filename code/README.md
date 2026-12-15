# Underwater image restoration: AE vs CVAE vs GAN vs diffusion

All four models share one U-Net backbone (`uwr/unet.py`); only the training objective differs.

| `--model`   | Architecture | Objective |
|-------------|--------------|-----------|
| `ae`        | U-Net autoencoder (with skips) | L1 + 0.2·(1−SSIM) + 0.1·VGG perceptual |
| `ae_noskip` | Plain autoencoder (no skips), ablation | same |
| `cvae`      | Conditional VAE, spatial latent at the bottleneck | recon + β·KL(q(z\|I,J) ‖ p(z\|I)) |
| `gan`       | Conditional GAN: U-Net generator + PatchGAN (LSGAN, spectral norm) | recon + 0.01·adversarial |
| `diffusion` | Conditional DDPM (cosine schedule, ε-prediction), DDIM sampling | ‖ε − ε̂(x_t, t, I)‖² |

## Layout on the server
```
~/uw_restoration/
├── data/         EUVP/, HICRD/, UIEB/  → processed/ (made by prepare_data.py)
├── code/         this folder
├── checkpoints/  one folder per run: best.pt, last.pt, tb/, val_epochXXX.png
└── results/      summary.csv + per-image metrics + restored images
```

## 1. Activate the environment
```bash
source ~/uw_restoration/miniconda3/bin/activate
conda activate ~/uw_restoration/condaenv
cd ~/uw_restoration/code
pip install -r requirements.txt        # once
```

## 2. Prepare data (once, a few minutes)
```bash
python prepare_data.py --data_root ~/uw_restoration/data
```
Train/val = EUVP Paired (95/5 random split, seed 42). Tests = EUVP test_samples (515),
HICRD test (300, resized to 480×256), UIEB raw-890 (no reference).

## 3. Smoke test (1 minute; checks everything runs)
```bash
CUDA_VISIBLE_DEVICES=0 python train.py --model ae --name smoke --limit 64 --epochs 1 --bs 4
```

## 4. Train (inside tmux; check `nvidia-smi` first and pick a free GPU)
```bash
tmux new -s train
CUDA_VISIBLE_DEVICES=0 python train.py --model ae        --name ae        2>&1 | tee ~/uw_restoration/logs/ae.log
CUDA_VISIBLE_DEVICES=0 python train.py --model ae_noskip --name ae_noskip 2>&1 | tee ~/uw_restoration/logs/ae_noskip.log
CUDA_VISIBLE_DEVICES=1 python train.py --model cvae      --name cvae      2>&1 | tee ~/uw_restoration/logs/cvae.log
CUDA_VISIBLE_DEVICES=1 python train.py --model gan       --name gan       2>&1 | tee ~/uw_restoration/logs/gan.log
CUDA_VISIBLE_DEVICES=2 python train.py --model diffusion --name diffusion --epochs 300 --lr 1e-4 --val_every 10 --val_n 64 \
    2>&1 | tee ~/uw_restoration/logs/diffusion.log
```
Detach with Ctrl+B then D; reattach with `tmux attach -t train`. Interrupted? Re-run the same
command with `--resume`.

Watch training curves: `tensorboard --logdir ~/uw_restoration/checkpoints --port 6006`, then on
the laptop `ssh -L 6006:localhost:6006 user1@<server>` and open http://localhost:6006.

### Daily routine (server switches off at 7 pm)
- `last.pt` is saved after every epoch, so a power-off loses at most the epoch in progress.
- Each morning: `cd ~/uw_restoration/code && bash start_all.sh`. It resumes every unfinished run,
  skips finished ones, and queues `cvae` behind `gan` on GPU 1. Check `nvidia-smi` first; edit the GPU
  numbers in the script if a card is busy.
- Progress any time: `bash status.sh` (epoch, seconds/epoch, last and best val PSNR, running/DONE/CRASHED).
- Visual check: `checkpoints/<run>/val_epochXXX.png` (rows: degraded input / restored / ground truth).

## 5. Evaluate
```bash
python evaluate.py --identity                  # degraded input, "no restoration" row
python evaluate.py --baselines                 # FUnIE-GAN, UGAN, Deep-SESR (EUVP test)
for m in ae ae_noskip cvae gan; do
  CUDA_VISIBLE_DEVICES=0 python evaluate.py --ckpt ~/uw_restoration/checkpoints/$m/best.pt
done
CUDA_VISIBLE_DEVICES=0 python evaluate.py --ckpt ~/uw_restoration/checkpoints/diffusion/best.pt --steps 50
cat ~/uw_restoration/results/summary.csv
```

## Notes
- UIQM/UCIQE: one fixed implementation (`uwr/metrics.py`) for every method; compare within this
  project only, since absolute values differ between published codebases.
- Reproducibility: report mean ± std over seeds (`--seed 0/1/2` with different `--name`).
