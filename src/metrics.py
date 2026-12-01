"""Segmentation metrics and native-resolution evaluation protocol for DRONE.

Section 3 of the DRONE paper evaluates DSC and mIoU at native image resolution
after bilinearly upsampling 128x128 probability predictions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import load_binary_mask, normalize_ext


def dice_coef(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """Soft batch Dice coefficient from logits (B, 1, H, W) and binary targets."""
    probs = logits.sigmoid().float()
    t = targets.float()
    inter = (probs * t).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) + smooth
    return (2.0 * inter / union).mean()


def iou_binary(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """Hard batch IoU from logits (B, 1, H, W) and binary targets."""
    preds = (logits.sigmoid() > threshold).float()
    t = (targets > threshold).float()
    inter = (preds * t).sum(dim=(1, 2, 3))
    union = preds.sum(dim=(1, 2, 3)) + t.sum(dim=(1, 2, 3)) - inter + smooth
    return (inter / union.clamp(min=smooth)).mean()


def dice_numpy(pred: np.ndarray, mask: np.ndarray, smooth: float = 1e-6) -> float:
    """Binary Dice for 2D arrays (pred probabilities in [0, 1], mask in {0, 1})."""
    p = (pred > 0.5).astype(np.float32)
    m = (mask > 0.5).astype(np.float32)
    inter = (p * m).sum()
    union = p.sum() + m.sum() + smooth
    return float(2.0 * inter / union)


def iou_numpy(pred: np.ndarray, mask: np.ndarray, smooth: float = 1e-6) -> float:
    """Binary IoU for 2D arrays (pred probabilities in [0, 1], mask in {0, 1})."""
    p = (pred > 0.5).astype(np.float32)
    m = (mask > 0.5).astype(np.float32)
    inter = (p * m).sum()
    union = p.sum() + m.sum() - inter + smooth
    return float(inter / union)


def _tta_predict_probs(model: nn.Module, img: torch.Tensor) -> np.ndarray:
    """4-way flip test-time augmentation (original, H-flip, V-flip, HV-flip)."""
    flip_specs = [
        (None, None),
        ([-1], (1,)),
        ([-2], (0,)),
        ([-2, -1], (0, 1)),
    ]
    total: np.ndarray | None = None
    for tensor_dims, np_axes in flip_specs:
        x = torch.flip(img, tensor_dims) if tensor_dims is not None else img
        prob = model(x).sigmoid().cpu().squeeze().numpy()
        if np_axes is not None:
            prob = np.flip(prob, axis=np_axes)
        total = prob if total is None else total + prob
    return total / len(flip_specs)


@torch.no_grad()
def evaluate_at_original_resolution(
    model: nn.Module,
    sample_ids: Sequence[str],
    images_dir: Path,
    masks_dir: Path,
    input_size: int = 128,
    device: str = "cuda",
    image_ext: str = ".jpg",
    mask_pattern: str = "{stem}_segmentation.png",
    use_tta: bool = False,
) -> Tuple[float, float]:
    """Evaluate model at native resolution (official DRONE protocol).

    Resizes each RGB image to (input_size, input_size), runs forward pass,
    bilinearly upsamples the predicted probability map back to native mask
    resolution, and computes mean Dice (DSC) and mIoU.
    """
    ext = normalize_ext(image_ext)
    model.eval()
    dice_total = 0.0
    iou_total = 0.0
    count = 0

    for stem in sample_ids:
        img_path = images_dir / f"{stem}{ext}"
        msk_path = masks_dir / mask_pattern.format(stem=stem)
        if not img_path.exists() or not msk_path.exists():
            continue

        img_pil = Image.open(img_path).convert("RGB")
        msk_bin = load_binary_mask(msk_path)
        h_orig, w_orig = msk_bin.shape[:2]

        img_resized = img_pil.resize((input_size, input_size), Image.BILINEAR)
        img_t = (
            torch.from_numpy(np.array(img_resized, dtype=np.float32))
            .permute(2, 0, 1)
            .unsqueeze(0)
            / 255.0
        ).to(device)

        if use_tta:
            pred = _tta_predict_probs(model, img_t)
        else:
            pred = model(img_t).sigmoid().cpu().squeeze().numpy()

        pred_t = torch.from_numpy(pred).float().unsqueeze(0).unsqueeze(0)
        pred_orig = (
            F.interpolate(pred_t, size=(h_orig, w_orig), mode="bilinear", align_corners=False)
            .squeeze()
            .numpy()
        )
        dice_total += dice_numpy(pred_orig, msk_bin)
        iou_total += iou_numpy(pred_orig, msk_bin)
        count += 1

    if count == 0:
        return 0.0, 0.0
    return dice_total / count, iou_total / count
