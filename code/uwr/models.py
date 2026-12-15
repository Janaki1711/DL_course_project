"""The four architectures, all built on the same U-Net backbone (uwr.unet.UNet).

    AE        : I -> U-Net -> J_hat                        (deterministic)
    CVAE      : I -> U-Net encoder -> [h, z] -> decoder -> J_hat, z ~ q(z|I,J) / p(z|I)
    GAN       : generator = the AE network, + PatchGAN discriminator on (I, J)
    Diffusion : U-Net([x_t, I], t) -> predicted noise; DDIM sampling at test time

Images handled by AE / CVAE / GAN are in [0, 1]; diffusion works internally in [-1, 1]
but its public restore() takes and returns [0, 1] like the others.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .unet import UNet


def backbone_kwargs(args):
    return dict(base=args.base_ch, mults=tuple(args.ch_mults), n_res=args.n_res)


# ----------------------------------------------------------------------------- AE
class AutoEncoder(nn.Module):
    def __init__(self, skips=True, **kw):
        super().__init__()
        self.net = UNet(3, 3, skips=skips, **kw)

    def forward(self, x):
        return torch.sigmoid(self.net(x))

    @torch.no_grad()
    def restore(self, x):
        return self.forward(x)


# --------------------------------------------------------------------------- CVAE
class CVAE(nn.Module):
    """Conditional VAE (Sohn et al., 2015) with a spatial latent at the U-Net bottleneck.

    prior     p(z | I)    : computed from the U-Net bottleneck features of I
    posterior q(z | I, J) : a small conv encoder on concat(I, J), used only in training
    decoder              : the U-Net decoder, bottleneck features + projected z
    """

    def __init__(self, z_ch=8, **kw):
        super().__init__()
        self.net = UNet(3, 3, skips=True, **kw)
        c = self.net.bottleneck_ch
        n_down = self.net.n_levels - 1
        self.z_ch = z_ch
        self.prior = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.SiLU(), nn.Conv2d(c, 2 * z_ch, 1))
        layers, ch = [nn.Conv2d(6, 64, 3, padding=1), nn.SiLU()], 64
        for _ in range(n_down):
            co = min(ch * 2, 256)
            layers += [nn.Conv2d(ch, co, 4, stride=2, padding=1), nn.GroupNorm(16, co), nn.SiLU()]
            ch = co
        layers += [nn.Conv2d(ch, 2 * z_ch, 1)]
        self.posterior = nn.Sequential(*layers)
        self.z_proj = nn.Conv2d(z_ch, c, 1)

    @staticmethod
    def _split(stats):
        mu, logvar = stats.chunk(2, dim=1)
        return mu, logvar.clamp(-10, 10)

    def forward(self, x, y=None):
        h, hs, _ = self.net.encode(x)
        mu_p, lv_p = self._split(self.prior(h))
        if y is not None:  # training: sample from the posterior
            mu_q, lv_q = self._split(self.posterior(torch.cat([x, y], 1)))
            z = mu_q + torch.randn_like(mu_q) * torch.exp(0.5 * lv_q)
            # KL( q || p ) between two diagonal Gaussians, mean over elements
            kl = 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1)
            kl = kl.mean()
        else:
            z = mu_p + torch.randn_like(mu_p) * torch.exp(0.5 * lv_p)
            kl = None
        out = torch.sigmoid(self.net.decode(h + self.z_proj(z), hs))
        return out, kl

    @torch.no_grad()
    def restore(self, x, use_mean=True):
        h, hs, _ = self.net.encode(x)
        mu_p, lv_p = self._split(self.prior(h))
        z = mu_p if use_mean else mu_p + torch.randn_like(mu_p) * torch.exp(0.5 * lv_p)
        return torch.sigmoid(self.net.decode(h + self.z_proj(z), hs))


# ---------------------------------------------------------------------------- GAN
class PatchDiscriminator(nn.Module):
    """70x70 PatchGAN (Isola et al., 2017) on concat(I, J); spectral norm for stability."""

    def __init__(self, in_ch=6, base=64):
        super().__init__()
        sn = nn.utils.spectral_norm
        c = base
        layers = [sn(nn.Conv2d(in_ch, c, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        for co, s in [(c * 2, 2), (c * 4, 2), (c * 8, 1)]:
            layers += [sn(nn.Conv2d(c, co, 4, s, 1)), nn.LeakyReLU(0.2, True)]
            c = co
        layers += [sn(nn.Conv2d(c, 1, 4, 1, 1))]
        self.net = nn.Sequential(*layers)

    def forward(self, inp, img):
        return self.net(torch.cat([inp, img], 1))


class CondGAN(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.G = AutoEncoder(skips=True, **kw)
        self.D = PatchDiscriminator()

    def forward(self, x):
        return self.G(x)

    @torch.no_grad()
    def restore(self, x):
        return self.G(x)


# ---------------------------------------------------------------------- Diffusion
def cosine_alphas_cumprod(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class CondDiffusion(nn.Module):
    """Conditional DDPM (Ho et al., 2020; conditioning as in SR3 / Palette).

    The degraded image I is concatenated with the noisy target x_t as input to the U-Net.
    Sampling uses deterministic DDIM (Song et al., 2021).

    pred = "v"   (default) the network predicts v = sqrt(a) * eps - sqrt(1 - a) * x0 (Salimans & Ho, 2022).
                 At the last timestep (a ~ 0) v = -x0, so the network must predict the clean image from I.
    pred = "eps" the network predicts the noise. With the cosine schedule a_T ~ 2e-9, so at t = T the
                 noise equals the input and the prediction carries no information about x0; the first
                 DDIM step then produces a random x0 whose global colour is never corrected
                 (Lin et al., 2024). Kept for the ablation.
    """

    def __init__(self, T=1000, pred="v", **kw):
        super().__init__()
        assert pred in ("v", "eps")
        self.T, self.pred = T, pred
        self.net = UNet(6, 3, skips=True, time_cond=True, **kw)
        self.register_buffer("ac", cosine_alphas_cumprod(T))

    def loss(self, x, y):
        """x: degraded in [0,1], y: clean in [0,1]."""
        x, y = x * 2 - 1, y * 2 - 1
        t = torch.randint(0, self.T, (y.shape[0],), device=y.device)
        eps = torch.randn_like(y)
        a = self.ac[t][:, None, None, None]
        x_t = a.sqrt() * y + (1 - a).sqrt() * eps
        out = self.net(torch.cat([x_t, x], 1), t)
        target = eps if self.pred == "eps" else a.sqrt() * eps - (1 - a).sqrt() * y
        return F.mse_loss(out.float(), target)

    @torch.no_grad()
    def restore(self, x, steps=50, eta=0.0):
        cond = x * 2 - 1
        img = torch.randn_like(cond, dtype=torch.float32)
        ts = torch.linspace(self.T - 1, 0, steps, device=x.device).long()
        for i, t in enumerate(ts):
            a_t = self.ac[t]
            a_prev = self.ac[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=x.device)
            out = self.net(torch.cat([img, cond], 1), t.repeat(x.shape[0])).float()  # DDIM maths in fp32
            if self.pred == "eps":
                x0 = (img - (1 - a_t).sqrt() * out) / a_t.sqrt()
            else:
                x0 = a_t.sqrt() * img - (1 - a_t).sqrt() * out
            x0 = x0.clamp(-1, 1)
            eps = (img - a_t.sqrt() * x0) / (1 - a_t).sqrt()          # noise consistent with the clipped x0
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).sqrt()
            img = a_prev.sqrt() * x0 + (1 - a_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            if eta > 0 and i + 1 < len(ts):
                img = img + sigma * torch.randn_like(img)
        return (img.clamp(-1, 1) + 1) / 2


# ------------------------------------------------------------------------ factory
MODELS = ["ae", "ae_noskip", "cvae", "gan", "diffusion"]


def build_model(name, args):
    kw = backbone_kwargs(args)
    if name == "ae":
        return AutoEncoder(skips=True, **kw)
    if name == "ae_noskip":
        return AutoEncoder(skips=False, **kw)
    if name == "cvae":
        return CVAE(z_ch=args.z_ch, **kw)
    if name == "gan":
        return CondGAN(**kw)
    if name == "diffusion":
        return CondDiffusion(T=args.T, pred=getattr(args, "pred", "eps"), **kw)
    raise ValueError(f"unknown model {name}; choose from {MODELS}")
