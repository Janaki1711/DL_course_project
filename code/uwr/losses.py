"""Training losses shared across models."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ssim


class VGGPerceptual(nn.Module):
    """L1 distance between VGG-16 features (relu1_2, relu2_2, relu3_3) of prediction and target."""

    def __init__(self):
        super().__init__()
        from torchvision.models import vgg16, VGG16_Weights
        feats = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:16].eval()
        for p in feats.parameters():
            p.requires_grad_(False)
        self.slices = nn.ModuleList([feats[:4], feats[4:9], feats[9:16]])
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred, target):
        x, y = (pred - self.mean) / self.std, (target - self.mean) / self.std
        loss = 0.0
        for s in self.slices:
            x, y = s(x), s(y)
            loss = loss + F.l1_loss(x, y)
        return loss


class ReconLoss(nn.Module):
    """L1 + w_ssim * (1 - SSIM) + w_perc * VGG perceptual. Inputs in [0, 1]."""

    def __init__(self, w_ssim=0.2, w_perc=0.1):
        super().__init__()
        self.w_ssim, self.w_perc = w_ssim, w_perc
        self.perc = VGGPerceptual() if w_perc > 0 else None

    def forward(self, pred, target):
        parts = {"l1": F.l1_loss(pred, target)}
        if self.w_ssim > 0:
            parts["ssim"] = 1 - ssim(pred.float(), target.float(), data_range=1.0, size_average=True)
        if self.perc is not None:
            parts["perc"] = self.perc(pred.float(), target.float())
        total = parts["l1"] + self.w_ssim * parts.get("ssim", 0) + self.w_perc * parts.get("perc", 0)
        return total, {k: float(v.detach()) for k, v in parts.items()}


def lsgan_d_loss(d_real, d_fake):
    return 0.5 * (F.mse_loss(d_real, torch.ones_like(d_real)) + F.mse_loss(d_fake, torch.zeros_like(d_fake)))


def lsgan_g_loss(d_fake):
    return F.mse_loss(d_fake, torch.ones_like(d_fake))
