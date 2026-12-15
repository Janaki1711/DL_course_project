"""Paired / unpaired image datasets driven by split CSV files (columns: input, target).

The CSVs are produced by prepare_data.py. `target` is empty for no-reference sets (UIEB raw).
"""
import random
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_rgb(path):
    return Image.open(path).convert("RGB")


def to_tensor(img):
    return torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1).float() / 255.0


class PairedCSV(Dataset):
    def __init__(self, csv_path, train=False, crop=256, limit=None, center=False):
        """train: random crop + flip.  center: resize short side to `crop`, then centre-crop
        (fixed size so validation images can be batched).  Neither: full image as-is (evaluation)."""
        df = pd.read_csv(csv_path, keep_default_na=False)
        if limit:
            df = df.iloc[:limit]
        self.inputs = df["input"].tolist()
        self.targets = df["target"].tolist() if "target" in df else [""] * len(df)
        self.train, self.crop, self.center = train, crop, center

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, i):
        x = load_rgb(self.inputs[i])
        y = load_rgb(self.targets[i]) if self.targets[i] else None
        if y is not None and y.size != x.size:
            y = y.resize(x.size, Image.BICUBIC)
        if self.train:
            w, h = x.size
            if w < self.crop or h < self.crop:
                s = self.crop / min(w, h)
                size = (max(self.crop, round(w * s)), max(self.crop, round(h * s)))
                x, y = x.resize(size, Image.BICUBIC), y.resize(size, Image.BICUBIC)
                w, h = x.size
            left, top = random.randint(0, w - self.crop), random.randint(0, h - self.crop)
            box = (left, top, left + self.crop, top + self.crop)
            x, y = x.crop(box), y.crop(box)
            if random.random() < 0.5:
                x, y = x.transpose(Image.FLIP_LEFT_RIGHT), y.transpose(Image.FLIP_LEFT_RIGHT)
        elif self.center:
            w, h = x.size
            s = self.crop / min(w, h)
            size = (max(self.crop, round(w * s)), max(self.crop, round(h * s)))
            if size != (w, h):
                x = x.resize(size, Image.BICUBIC)
                y = y.resize(size, Image.BICUBIC) if y is not None else None
            w, h = size
            left, top = (w - self.crop) // 2, (h - self.crop) // 2
            box = (left, top, left + self.crop, top + self.crop)
            x = x.crop(box)
            y = y.crop(box) if y is not None else None
        out = {"input": to_tensor(x), "name": self.inputs[i]}
        if y is not None:
            out["target"] = to_tensor(y)
        return out
