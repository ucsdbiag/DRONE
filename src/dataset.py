"""Dataset loaders, splits, and augmentations for skin lesion segmentation.

Supports the three dermoscopic benchmarks evaluated in the DRONE paper:
    - HAM10000 (70/10/20% split)
    - ISIC2018 (pre-defined split or 70/10/20% fallback)
    - ISIC2017 (pre-defined split or 70/10/20% fallback)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


DATASET_SPECS: Dict[str, Dict[str, str]] = {
    "ham10000": {
        "subdir": "HAM10000",
        "images_subdir": "images",
        "masks_subdir": "masks",
        "image_ext": ".jpg",
        "mask_pattern": "{stem}_segmentation.png",
    },
    "isic2018": {
        "subdir": "ISIC2018",
        "images_subdir": "images",
        "masks_subdir": "masks",
        "image_ext": ".jpg",
        "mask_pattern": "{stem}_segmentation.png",
    },
    "isic2017": {
        "subdir": "ISIC2017",
        "images_subdir": "images",
        "masks_subdir": "masks",
        "image_ext": ".jpg",
        "mask_pattern": "{stem}_segmentation.png",
    },
}


def resolve_dataset_paths(
    dataset: str,
    data_root: Path,
) -> Tuple[Path, Path, str, str]:
    """Return (images_dir, masks_dir, image_ext, mask_pattern) for a dataset."""
    key = dataset.lower()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from: {list(DATASET_SPECS.keys())}")
    spec = DATASET_SPECS[key]
    base = Path(data_root) / spec["subdir"]
    return (
        base / spec["images_subdir"],
        base / spec["masks_subdir"],
        spec["image_ext"],
        spec["mask_pattern"],
    )


def normalize_ext(ext: str) -> str:
    """Ensure a file extension has a leading dot."""
    return ext if ext.startswith(".") else f".{ext}"


def load_binary_mask(path: Path) -> np.ndarray:
    """Load a segmentation mask image and binarize it to a 2D uint8 array in {0, 1}."""
    raw = np.array(Image.open(path))
    if raw.ndim == 3:
        return (raw.max(axis=2) > 0).astype(np.uint8)
    return (raw > 0).astype(np.uint8)


def collect_paired_ids(
    images_dir: Path,
    masks_dir: Path,
    image_ext: str = ".jpg",
    mask_pattern: str = "{stem}_segmentation.png",
) -> List[str]:
    """Collect sorted image stems that have a corresponding ground-truth mask."""
    ext = normalize_ext(image_ext)
    ids: List[str] = []
    for path in sorted(images_dir.iterdir()):
        if path.suffix.lower() != ext.lower():
            continue
        if (masks_dir / mask_pattern.format(stem=path.stem)).exists():
            ids.append(path.stem)
    return ids


def get_splits(
    dataset: str,
    data_root: Path,
    split_file: Optional[Path] = None,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.10,
) -> Dict[str, List[str]]:
    """Load an existing split JSON or generate a reproducible 70/10/20% split."""
    if split_file is not None and Path(split_file).exists():
        with open(split_file, "r") as f:
            return json.load(f)

    images_dir, masks_dir, image_ext, mask_pattern = resolve_dataset_paths(dataset, data_root)
    ids = collect_paired_ids(images_dir, masks_dir, image_ext, mask_pattern)
    rng = random.Random(seed)
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    splits = {
        "train": ids[:n_train],
        "val": ids[n_train : n_train + n_val],
        "test": ids[n_train + n_val :],
    }

    if split_file is not None:
        Path(split_file).parent.mkdir(parents=True, exist_ok=True)
        with open(split_file, "w") as f:
            json.dump(splits, f, indent=2)
    return splits


def augment_train(
    img: torch.Tensor,
    mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Training augmentation: random H/V flip, 90-degree rotation, brightness & contrast jitter."""
    if random.random() < 0.5:
        img = torch.flip(img, [-1])
        mask = torch.flip(mask, [-1])
    if random.random() < 0.5:
        img = torch.flip(img, [-2])
        mask = torch.flip(mask, [-2])
    if random.random() < 0.5:
        k = random.randint(1, 3)
        img = torch.rot90(img, k, [-2, -1])
        mask = torch.rot90(mask, k, [-2, -1])

    if random.random() < 0.5:
        brightness = 1.0 + 0.1 * (2.0 * random.random() - 1.0)
        img = (img * brightness).clamp(0.0, 1.0)
    if random.random() < 0.5:
        contrast = 1.0 + 0.1 * (2.0 * random.random() - 1.0)
        mean = img.mean(dim=(1, 2), keepdim=True)
        img = ((img - mean) * contrast + mean).clamp(0.0, 1.0)

    return img, mask


class SkinLesionDataset(Dataset):
    """Binary RGB skin-lesion segmentation dataset resized to (size, size)."""

    def __init__(
        self,
        sample_ids: Sequence[str],
        images_dir: Path,
        masks_dir: Path,
        size: int = 128,
        image_ext: str = ".jpg",
        mask_pattern: str = "{stem}_segmentation.png",
        transform: Optional[Callable[[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> None:
        self.sample_ids = list(sample_ids)
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.size = size
        self.ext = normalize_ext(image_ext)
        self.mask_pattern = mask_pattern
        self.transform = transform

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        stem = self.sample_ids[idx]
        img_pil = Image.open(self.images_dir / f"{stem}{self.ext}").convert("RGB")
        msk_bin = load_binary_mask(self.masks_dir / self.mask_pattern.format(stem=stem))

        img_resized = img_pil.resize((self.size, self.size), Image.BILINEAR)
        msk_resized = Image.fromarray(msk_bin).resize((self.size, self.size), Image.NEAREST)

        img_t = torch.from_numpy(np.array(img_resized, dtype=np.float32)).permute(2, 0, 1) / 255.0
        msk_t = torch.from_numpy(np.array(msk_resized, dtype=np.float32)).unsqueeze(0)

        if self.transform is not None:
            img_t, msk_t = self.transform(img_t, msk_t)
        return img_t, msk_t
