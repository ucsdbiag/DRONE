"""Visualize DRONE segmentation predictions (Fig. 2) and diffractive layer features (Fig. 3)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import DATASET_SPECS, get_splits, load_checkpoint, resolve_dataset_paths  # noqa: E402


def load_sample_tensor(
    img_path: Path,
    size: int,
    device: str,
) -> Tuple[np.ndarray, torch.Tensor]:
    img_pil = Image.open(img_path).convert("RGB").resize((size, size), Image.BILINEAR)
    arr = np.array(img_pil, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)
    return arr, tensor


def visualize_optical_features(
    checkpoint: Path,
    dataset: str,
    data_root: Path,
    out_dir: Path,
    num_samples: int,
    device: str,
) -> None:
    """Save per-layer diffractive optical intensity maps (Fig. 3)."""
    model, cfg, _ = load_checkpoint(checkpoint, device=device)
    size = int(cfg["size"])
    images_dir, masks_dir, image_ext, mask_pattern = resolve_dataset_paths(dataset, data_root)
    splits = get_splits(dataset, data_root, split_file=data_root / f"splits_{dataset}.json")

    out_dir.mkdir(parents=True, exist_ok=True)
    for stem in splits["test"][:num_samples]:
        img_path = images_dir / f"{stem}{image_ext}"
        msk_path = masks_dir / mask_pattern.format(stem=stem)
        if not img_path.exists() or not msk_path.exists():
            continue

        img_np, x = load_sample_tensor(img_path, size, device)
        intensities = model.extract_layer_intensities(x)
        with torch.no_grad():
            pred = model(x).sigmoid().cpu().squeeze().numpy()

        n_cols = len(intensities) + 2
        fig, axes = plt.subplots(1, n_cols, figsize=(2.6 * n_cols, 2.8))
        axes[0].imshow(img_np)
        axes[0].set_title("Input")
        for idx, feat in enumerate(intensities):
            f_np = feat.cpu().squeeze().numpy()
            f_norm = (f_np - f_np.min()) / (f_np.max() - f_np.min() + 1e-8)
            axes[idx + 1].imshow(f_norm, cmap="inferno")
            axes[idx + 1].set_title(f"Layer {idx + 1}")
        axes[-1].imshow(pred > 0.5, cmap="gray")
        axes[-1].set_title("Prediction")

        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"{cfg['variant']}_{stem}_features.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize DRONE diffractive optical features.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint dir or best.pt path.")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_SPECS.keys()), default="isic2018")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "visualizations")
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    visualize_optical_features(
        checkpoint=args.checkpoint,
        dataset=args.dataset,
        data_root=args.data_root,
        out_dir=args.out_dir,
        num_samples=args.num_samples,
        device=args.device,
    )
    print(f"Saved optical feature visualizations to {args.out_dir}")


if __name__ == "__main__":
    main()
