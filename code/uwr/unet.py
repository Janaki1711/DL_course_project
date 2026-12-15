"""Shared U-Net backbone used by all four architectures (AE, CVAE, GAN, diffusion).

The network is split into encode() and decode() so that each model family can
inject what it needs at the bottleneck (a latent z for the CVAE) or at every
block (a timestep embedding for diffusion), while the convolutional backbone
itself stays identical across models.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    """Sinusoidal embedding of diffusion timesteps, shape (B,) -> (B, dim)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim=None, dropout=0.0):
        super().__init__()
        self.n1 = nn.GroupNorm(min(32, cin // 4) or 1, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(min(32, cout // 4) or 1, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.temb = nn.Linear(tdim, cout) if tdim else None
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb=None):
        h = self.c1(F.silu(self.n1(x)))
        if self.temb is not None and temb is not None:
            h = h + self.temb(F.silu(temb))[:, :, None, None]
        h = self.c2(self.drop(F.silu(self.n2(h))))
        return h + self.skip(x)


class UNet(nn.Module):
    """Encoder-decoder with optional skip connections and optional timestep conditioning.

    Args:
        in_ch: input channels (3 for AE/CVAE/GAN, 6 for diffusion: noisy x_t + degraded I).
        out_ch: output channels.
        base: channels at full resolution.
        mults: channel multipliers per level; len(mults)-1 downsamplings.
        skips: if False the decoder gets no encoder features (plain autoencoder).
        time_cond: if True, blocks receive a timestep embedding (diffusion).
    """

    def __init__(self, in_ch=3, out_ch=3, base=64, mults=(1, 2, 4, 8), n_res=2,
                 skips=True, time_cond=False, dropout=0.0):
        super().__init__()
        self.skips = skips
        self.tdim = base * 4 if time_cond else None
        if time_cond:
            self.tmlp = nn.Sequential(nn.Linear(base, self.tdim), nn.SiLU(), nn.Linear(self.tdim, self.tdim))
        self.base = base
        chs = [base * m for m in mults]
        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)

        self.down = nn.ModuleList()
        skip_chs = [base]
        c = base
        for i, co in enumerate(chs):
            blocks = nn.ModuleList()
            for _ in range(n_res):
                blocks.append(ResBlock(c, co, self.tdim, dropout))
                c = co
                skip_chs.append(c)
            ds = nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else None
            if ds is not None:
                skip_chs.append(c)
            self.down.append(nn.ModuleDict({"blocks": blocks, "ds": ds if ds is not None else nn.Identity()}))
        self.n_levels = len(chs)

        self.mid1 = ResBlock(c, c, self.tdim, dropout)
        self.mid2 = ResBlock(c, c, self.tdim, dropout)
        self.bottleneck_ch = c

        self.up = nn.ModuleList()
        for i, co in reversed(list(enumerate(chs))):
            blocks = nn.ModuleList()
            for _ in range(n_res + 1):
                sc = skip_chs.pop() if skips else 0
                blocks.append(ResBlock(c + sc, co, self.tdim, dropout))
                c = co
            us = nn.Conv2d(c, c, 3, padding=1) if i > 0 else None
            self.up.append(nn.ModuleDict({"blocks": blocks, "us": us if us is not None else nn.Identity()}))
        self.out = nn.Sequential(nn.GroupNorm(min(32, c // 4), c), nn.SiLU(), nn.Conv2d(c, out_ch, 3, padding=1))

    def _temb(self, t):
        if self.tdim is None or t is None:
            return None
        return self.tmlp(timestep_embedding(t, self.base))

    def encode(self, x, t=None):
        temb = self._temb(t)
        h = self.inc(x)
        hs = [h]
        for i, lvl in enumerate(self.down):
            for blk in lvl["blocks"]:
                h = blk(h, temb)
                hs.append(h)
            if i < self.n_levels - 1:
                h = lvl["ds"](h)
                hs.append(h)
        h = self.mid2(self.mid1(h, temb), temb)
        return h, hs, temb

    def decode(self, h, hs, temb=None):
        hs = list(hs)
        for i, lvl in enumerate(self.up):
            for blk in lvl["blocks"]:
                if self.skips:
                    h = torch.cat([h, hs.pop()], dim=1)
                h = blk(h, temb)
            if i < self.n_levels - 1:
                h = lvl["us"](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(h)

    def forward(self, x, t=None):
        h, hs, temb = self.encode(x, t)
        return self.decode(h, hs, temb)
