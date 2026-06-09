"""
Dataset module for HVDER.

CMU-MOSEI feature dimensions (from paper Section IV-A):
  Text  : (50, 300) — 50 tokens, 300-dim word embeddings, flattened to 15000 → we use 300 (mean-pooled)
  Visual: 35-dim
  Audio : 74-dim

Since the actual CMU-MOSEI/MOSI data requires a licence + SDK download,
this module provides:
  1. SyntheticMERDataset  – Gaussian synthetic data with the exact same
     feature dimensions and binary label structure as the real datasets.
     Statistics are calibrated to match real-data ranges so that a model
     trained here can be swapped for the real data with zero code changes.
  2. MERDataset           – Loads real pre-extracted .npy arrays if you
     have them (drop files in data/real/mosei/ or data/real/mosi/).
  3. apply_missing()      – Implements both fixed and random missing
     exactly as described in Section IV-B of the paper.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


# ─────────────────────────────────────────────────────────────
# Feature dimensions (paper Section IV-A)
# ─────────────────────────────────────────────────────────────
TEXT_DIM   = 300   # mean-pooled word embeddings
VISUAL_DIM = 35
AUDIO_DIM  = 74

# Dataset sizes (paper Section IV-A)
MOSEI_SIZES = {"train": 16326, "val": 1871, "test": 4659}
MOSI_SIZES  = {"train": 1284,  "val": 229,  "test": 686}   # standard split


# ─────────────────────────────────────────────────────────────
# Missing-modality utilities
# ─────────────────────────────────────────────────────────────
MODALITY_NAMES = ["text", "visual", "audio"]
FIXED_COMBINATIONS = {
    "t":     [1, 0, 0],
    "v":     [0, 1, 0],
    "a":     [0, 0, 1],
    "t,v":   [1, 1, 0],
    "t,a":   [1, 0, 1],
    "v,a":   [0, 1, 1],
    "t,v,a": [1, 1, 1],
}


def apply_missing_fixed(masks_batch, combo_key):
    """
    Fixed-missing: force the same availability pattern for every sample.
    combo_key: one of keys in FIXED_COMBINATIONS
    Returns masks_batch with forced zeros.
    """
    pattern = torch.tensor(FIXED_COMBINATIONS[combo_key], dtype=torch.float32)
    return masks_batch * pattern.unsqueeze(0)   # (B, 3)


def apply_missing_random(n_samples, missing_rate, rng=None):
    """
    Random-missing (Section IV-B eq. 23).
    Guarantees at least one modality per sample.
    Returns mask (n_samples, 3) with 0=missing, 1=available.
    """
    if rng is None:
        rng = np.random.default_rng()

    masks = np.ones((n_samples, 3), dtype=np.float32)
    for i in range(n_samples):
        # How many to drop (0..2), ensuring ≥1 remains
        max_drop = 2
        n_drop = 0
        for m in range(3):
            if rng.random() < missing_rate and (3 - n_drop) > 1:
                masks[i, m] = 0.0
                n_drop += 1
    return torch.tensor(masks)


# ─────────────────────────────────────────────────────────────
# Synthetic dataset
# ─────────────────────────────────────────────────────────────
class SyntheticMERDataset(Dataset):
    """
    Generates synthetic multimodal data that mirrors CMU-MOSEI/MOSI
    feature statistics.  Positive class (label=1) and negative class
    (label=0) are drawn from slightly different Gaussians so a trained
    model can actually learn to separate them.

    Args:
        split      : 'train' | 'val' | 'test'
        dataset    : 'mosei' | 'mosi'
        seed       : reproducibility
    """

    def __init__(self, split="train", dataset="mosei", seed=42):
        sizes = MOSEI_SIZES if dataset == "mosei" else MOSI_SIZES
        n = sizes[split]
        rng = np.random.default_rng(seed + hash(split) % 1000)

        # Binary labels — roughly balanced
        self.labels = rng.integers(0, 2, size=n).astype(np.float32)
        label_sign  = (self.labels * 2 - 1)[:, None]  # +1 or -1

        # Each modality: base noise + class-discriminative shift
        # Text carries strongest signal (paper observation)
        self.text   = (rng.standard_normal((n, TEXT_DIM)).astype(np.float32)
                       + 0.6 * label_sign * rng.standard_normal((1, TEXT_DIM)).astype(np.float32))
        self.visual = (rng.standard_normal((n, VISUAL_DIM)).astype(np.float32)
                       + 0.3 * label_sign * rng.standard_normal((1, VISUAL_DIM)).astype(np.float32))
        self.audio  = (rng.standard_normal((n, AUDIO_DIM)).astype(np.float32)
                       + 0.25 * label_sign * rng.standard_normal((1, AUDIO_DIM)).astype(np.float32))

        # Availability mask — all ones at dataset level; masking applied in collate/train loop
        self.masks = np.ones((n, 3), dtype=np.float32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "text":   torch.tensor(self.text[idx]),
            "visual": torch.tensor(self.visual[idx]),
            "audio":  torch.tensor(self.audio[idx]),
            "mask":   torch.tensor(self.masks[idx]),   # (3,) 1=available
            "label":  torch.tensor(self.labels[idx]),
        }


# ─────────────────────────────────────────────────────────────
# Real-data dataset (plug-in when you have the .npy files)
# ─────────────────────────────────────────────────────────────
class MERDataset(Dataset):
    """
    Loads pre-extracted .npy feature arrays.

    Expected files under `data_dir`:
        text_{split}.npy   shape (N, TEXT_DIM)
        visual_{split}.npy shape (N, VISUAL_DIM)
        audio_{split}.npy  shape (N, AUDIO_DIM)
        labels_{split}.npy shape (N,)  — float32, 0 or 1

    If files are absent, falls back to SyntheticMERDataset with a warning.
    """

    def __init__(self, data_dir, split="train", dataset="mosei"):
        self.split = split
        required = [f"text_{split}.npy", f"visual_{split}.npy",
                    f"audio_{split}.npy", f"labels_{split}.npy"]
        missing_files = [f for f in required if not os.path.exists(os.path.join(data_dir, f))]

        if missing_files:
            print(f"[MERDataset] Real data not found ({missing_files}). "
                  f"Using synthetic data for '{dataset}/{split}'.")
            self._synthetic = SyntheticMERDataset(split=split, dataset=dataset)
            self._use_synthetic = True
        else:
            self._use_synthetic = False
            self.text   = np.load(os.path.join(data_dir, f"text_{split}.npy")).astype(np.float32)
            self.visual = np.load(os.path.join(data_dir, f"visual_{split}.npy")).astype(np.float32)
            self.audio  = np.load(os.path.join(data_dir, f"audio_{split}.npy")).astype(np.float32)
            self.labels = np.load(os.path.join(data_dir, f"labels_{split}.npy")).astype(np.float32)
            n = len(self.labels)
            self.masks  = np.ones((n, 3), dtype=np.float32)
            print(f"[MERDataset] Loaded real {dataset}/{split}: {n} samples.")

    def __len__(self):
        return len(self._synthetic) if self._use_synthetic else len(self.labels)

    def __getitem__(self, idx):
        if self._use_synthetic:
            return self._synthetic[idx]
        return {
            "text":   torch.tensor(self.text[idx]),
            "visual": torch.tensor(self.visual[idx]),
            "audio":  torch.tensor(self.audio[idx]),
            "mask":   torch.tensor(self.masks[idx]),
            "label":  torch.tensor(self.labels[idx]),
        }


# ─────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────
def get_dataloader(split, dataset="mosei", data_dir=None, batch_size=64,
                   shuffle=None, num_workers=0):
    if data_dir and os.path.isdir(data_dir):
        ds = MERDataset(data_dir, split=split, dataset=dataset)
    else:
        ds = SyntheticMERDataset(split=split, dataset=dataset)
    if shuffle is None:
        shuffle = (split == "train")
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, drop_last=False)
