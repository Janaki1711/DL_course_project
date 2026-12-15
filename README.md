# Underwater Image Restoration with Deep Generative Models

Deep Learning course project. We compare four families of generative models for restoring underwater
images (removing colour cast and haze): an **Autoencoder**, a **Conditional VAE**, a **Conditional GAN**
and a **Conditional Diffusion model**. All four share **the same U-Net backbone**, so differences in the
results come from the learning approach, not from network size.

## Results

| Model | EUVP PSNR ↑ | EUVP LPIPS ↓ | HICRD PSNR ↑ (unseen site) | ms / image |
|---|---|---|---|---|
| Input (no restoration) | 20.07 | 0.303 | 18.44 | – |
| Deep-SESR (best published) | 24.22 | 0.191 | – | – |
| Autoencoder | 25.79 | 0.167 | **24.09** | 6.8 |
| **Autoencoder, no skips** | **26.08** | **0.161** | 23.80 | **5.9** |
| Conditional VAE | 26.01 | 0.168 | 23.16 | 6.9 |
| Conditional GAN | 25.13 | 0.173 | 23.49 | 6.8 |
| Diffusion (v-prediction) | 23.90 | 0.168 | 21.56 | 335.1 |

- 4 of our 5 models beat every published method on EUVP; the autoencoder without skip connections is the best overall.
- Diffusion matches the others in perceptual quality but is ~57× slower and invents content on the unseen HICRD site.
- The standard noise-prediction diffusion model failed (15.3 dB); switching to v-prediction fixed it.

Full write-up: `Underwater_Restoration_Report.docx`.

## Data

| Dataset | Role | Images |
|---|---|---|
| EUVP paired | training / validation | 10,864 / 571 pairs |
| EUVP test_samples | test | 515 pairs |
| HICRD | test, site never used in training | 300 pairs |
| UIEB raw-890 | real-world test, no reference | 890 images |

Datasets are not included in this repository; download them from their original sources.

## Repository layout

```
code/            training and evaluation code (see code/README.md for how to run)
  uwr/           U-Net, the four models, losses, metrics, data loading
  prepare_data.py, train.py, evaluate.py, show_results.py, make_report_data.py
report_data/     result tables, significance tests and comparison figures
report_tools/    scripts that build the report from report_data/
results_page/    visual results page (open index.html in a browser)
figures/         architecture and dataset diagrams
```

## Running

```bash
pip install torch torchvision          # matching your CUDA version
pip install -r code/requirements.txt
python code/prepare_data.py --data_root <data folder>
python code/train.py --model ae --name ae          # ae | ae_noskip | cvae | gan | diffusion
python code/evaluate.py --ckpt <run folder>/best.pt
```
