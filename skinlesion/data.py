"""Loading DermaMNIST and turning it into tensors.

Array conventions:
  raw images  uint8  (N, 28, 28, 3), values 0..255, channel order R, G, B
  model input float32 (N, 3, 28, 28), per-channel standardised with TRAIN statistics
  labels      int64  (N,), values 0..6
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

SPLITS = ("train", "val", "test")


def load_splits(data_cfg: dict) -> dict:
    """Read the official train/val/test split. The split is used exactly as
    published so results are comparable with the MedMNIST benchmark."""
    path = Path(data_cfg["path"])
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    assert digest == data_cfg["md5"], f"{path} has md5 {digest}, expected {data_cfg['md5']}"
    out = {}
    with np.load(path, allow_pickle=False) as npz:
        for split in SPLITS:
            images = npz[f"{split}_images"]
            labels = npz[f"{split}_labels"].reshape(-1).astype(np.int64)
            n = data_cfg["expected_counts"][split]
            assert images.shape == (n, 28, 28, 3) and images.dtype == np.uint8, f"{split}: {images.shape} {images.dtype}"
            assert labels.shape == (n,) and labels.min() >= 0 and labels.max() < data_cfg["n_classes"]
            out[split] = (images, labels)
    return out


def channel_stats(train_images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and SD of the TRAINING images, on the [0,1] scale."""
    x = train_images.astype(np.float64) / 255.0
    return x.mean(axis=(0, 1, 2)), x.std(axis=(0, 1, 2))


def to_model_input(images: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """uint8 (N,28,28,3) -> standardised float32 (N,3,28,28)."""
    x = (images.astype(np.float32) / 255.0 - mean.astype(np.float32)) / std.astype(np.float32)
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


def augment(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Random horizontal flip, vertical flip and k*90-degree rotation, per image.

    These are exact symmetries of a dermoscopy image (the lesion has no
    preferred orientation), so no pixel is interpolated or invented.
    """
    n = x.shape[0]
    flip_h = torch.rand(n, generator=generator) < 0.5
    flip_v = torch.rand(n, generator=generator) < 0.5
    quarter_turns = torch.randint(0, 4, (n,), generator=generator)
    out = x.clone()
    out[flip_h] = out[flip_h].flip(-1)
    out[flip_v] = out[flip_v].flip(-2)
    for k in (1, 2, 3):
        sel = quarter_turns == k
        out[sel] = torch.rot90(out[sel], k, dims=(-2, -1))
    return out
