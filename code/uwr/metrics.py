"""Evaluation metrics.

Full-reference : PSNR, SSIM (scikit-image), LPIPS (AlexNet, lpips package)
No-reference   : UIQM (Panetta et al., 2016), UCIQE (Yang & Sowmya, 2015)

UIQM / UCIQE have no single official implementation and published numbers vary between
codebases. We use ONE fixed implementation for every method (ours and the baselines), so
comparisons within this project are fair; do not compare absolute values with other papers.
All functions take uint8 RGB numpy arrays of shape (H, W, 3).
"""
import math
import numpy as np
from scipy import ndimage
from skimage.color import rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def psnr(pred, gt):
    return peak_signal_noise_ratio(gt, pred, data_range=255)


def ssim(pred, gt):
    return structural_similarity(gt, pred, channel_axis=2, data_range=255)


class LPIPS:
    def __init__(self, device="cpu"):
        import lpips
        import torch
        self.torch = torch
        self.fn = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.device = device

    def __call__(self, pred, gt):
        t = lambda a: self.torch.from_numpy(a).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(self.device)
        with self.torch.no_grad():
            return float(self.fn(t(pred), t(gt)))


# ------------------------------------------------------------------------- UIQM
def _trimmed_mean(x, a_l=0.1, a_r=0.1):
    x = np.sort(x)
    k = len(x)
    lo, hi = int(math.ceil(a_l * k)), int(math.floor(a_r * k))
    return x[lo:k - hi].mean()


def _uicm(img):
    r, g, b = (img[..., i].astype(np.float64).ravel() for i in range(3))
    rg, yb = r - g, (r + g) / 2 - b
    mu_rg, mu_yb = _trimmed_mean(rg), _trimmed_mean(yb)
    s_rg, s_yb = ((rg - mu_rg) ** 2).mean(), ((yb - mu_yb) ** 2).mean()
    return -0.0268 * math.sqrt(mu_rg ** 2 + mu_yb ** 2) + 0.1586 * math.sqrt(s_rg + s_yb)


def _blocks(x, w):
    h, wd = (x.shape[0] // w) * w, (x.shape[1] // w) * w
    x = x[:h, :wd]
    x = x.reshape(h // w, w, wd // w, w, *x.shape[2:]).swapaxes(1, 2)
    return x.reshape(h // w, wd // w, -1)


def _eme(x, w=10):
    b = _blocks(x, w)
    mx, mn = b.max(-1), b.min(-1)
    ok = (mn > 0) & (mx > 0)
    val = np.log(mx[ok] / mn[ok]).sum()
    return 2.0 / (b.shape[0] * b.shape[1]) * val


def _uism(img):
    out = 0.0
    for c, wt in zip(range(3), (0.299, 0.587, 0.114)):
        ch = img[..., c].astype(np.float64)
        mag = np.hypot(ndimage.sobel(ch, 0), ndimage.sobel(ch, 1))
        if mag.max() > 0:
            mag *= 255.0 / mag.max()
        out += wt * _eme(mag * ch / 255.0, 10)
    return out


def _uiconm(img, w=10):
    """logAMEE contrast measure over w x w blocks, using per-block Michelson contrast
    (max - min) / (max + min), as in the widely used FUnIE-GAN reference implementation."""
    b = _blocks(img.astype(np.float64), w)
    mx, mn = b.max(-1), b.min(-1)
    top, bot = mx - mn, mx + mn
    ok = (top > 0) & (bot > 0)
    r = top[ok] / bot[ok]
    val = (r * np.log(r)).sum()
    return -1.0 / (b.shape[0] * b.shape[1]) * val


def uiqm(img):
    return 0.0282 * _uicm(img) + 0.2953 * _uism(img) + 3.5753 * _uiconm(img)


# ------------------------------------------------------------------------ UCIQE
def uciqe(img):
    lab = rgb2lab(img)
    L = lab[..., 0] / 100.0
    a, b = lab[..., 1] / 100.0, lab[..., 2] / 100.0
    chroma = np.sqrt(a ** 2 + b ** 2)
    sigma_c = chroma.std()
    flat = np.sort(L.ravel())
    n = max(1, int(round(0.01 * flat.size)))
    con_l = flat[-n:].mean() - flat[:n].mean()
    sat = chroma / np.sqrt(chroma ** 2 + L ** 2 + 1e-12)
    return 0.4680 * sigma_c + 0.2745 * con_l + 0.2576 * sat.mean()
