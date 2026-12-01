"""Loss functions for DRONE binary medical image segmentation.

Section 2.2 of the DRONE paper uses:
    L_total = 0.35 * L_Dice + 0.35 * L_BCE + 0.30 * L_FocalTversky
with Focal-Tversky hyperparameters alpha=0.7, beta=0.3, gamma=0.75.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _soft_dice_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """Compute soft batch Dice loss from probabilities and float binary targets."""
    inter = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3)) + smooth
    return 1.0 - (2.0 * inter / union).mean()


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss (Abraham & Khan, ISBI 2019).

    TI = (TP + smooth) / (TP + alpha * FN + beta * FP + smooth)
    L_FT = (1 - TI)^gamma
    """

    def __init__(
        self,
        alpha: float = 0.7,
        beta: float = 0.3,
        gamma: float = 0.75,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = logits.sigmoid()
        t = targets.float()
        tp = (probs * t).sum(dim=(1, 2, 3))
        fn = (t * (1.0 - probs)).sum(dim=(1, 2, 3))
        fp = ((1.0 - t) * probs).sum(dim=(1, 2, 3))
        ti = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        return (1.0 - ti).pow(self.gamma).mean()


class DiceBCEFocalTverskyLoss(nn.Module):
    """Combined Dice + BCE + Focal-Tversky loss (DRONE paper default)."""

    def __init__(
        self,
        w_dice: float = 0.35,
        w_bce: float = 0.35,
        w_ft: float = 0.30,
        ft_alpha: float = 0.7,
        ft_beta: float = 0.3,
        ft_gamma: float = 0.75,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.w_dice = w_dice
        self.w_bce = w_bce
        self.w_ft = w_ft
        self.smooth = smooth
        self.focal_tversky = FocalTverskyLoss(
            alpha=ft_alpha, beta=ft_beta, gamma=ft_gamma, smooth=smooth
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = logits.sigmoid()
        t = targets.float()
        dice_loss = _soft_dice_loss(probs, t, self.smooth)
        bce_loss = F.binary_cross_entropy_with_logits(logits, t, reduction="mean")
        ft_loss = self.focal_tversky(logits, t)
        return self.w_dice * dice_loss + self.w_bce * bce_loss + self.w_ft * ft_loss


class DiceBCELoss(nn.Module):
    """Simple weighted Dice + Binary Cross-Entropy loss."""

    def __init__(
        self,
        w_dice: float = 0.5,
        w_bce: float = 0.5,
        smooth: float = 1e-6,
    ) -> None:
        super().__init__()
        self.w_dice = w_dice
        self.w_bce = w_bce
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = logits.sigmoid()
        t = targets.float()
        dice_loss = _soft_dice_loss(probs, t, self.smooth)
        bce_loss = F.binary_cross_entropy_with_logits(logits, t, reduction="mean")
        return self.w_dice * dice_loss + self.w_bce * bce_loss
