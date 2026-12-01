"""Evaluate a trained DRONE checkpoint at native image resolution."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import (  # noqa: E402
    DATASET_SPECS,
    VARIANTS,
    evaluate_at_original_resolution,
    get_splits,
    load_checkpoint,
    resolve_dataset_paths,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a DRONE checkpoint at native resolution.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint directory or .pt file.")
    parser.add_argument("--variant", type=str, choices=list(VARIANTS.keys()), default=None, help="Override variant from config.json.")
    parser.add_argument("--dataset", type=str, choices=list(DATASET_SPECS.keys()), default=None, help="Override dataset from config.json.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument("--tta", action="store_true", help="Enable 4-way H/V flip test-time augmentation.")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model, cfg, ckpt_path = load_checkpoint(
        args.checkpoint, device=args.device, variant=args.variant
    )
    variant = cfg["variant"]
    dataset = args.dataset or cfg.get("dataset", "isic2018")
    size = int(cfg["size"])

    images_dir, masks_dir, image_ext, mask_pattern = resolve_dataset_paths(dataset, args.data_root)
    split_file = args.split_file or (args.data_root / f"splits_{dataset}.json")
    splits = get_splits(dataset, args.data_root, split_file=split_file)

    test_dice, test_iou = evaluate_at_original_resolution(
        model,
        splits["test"],
        images_dir=images_dir,
        masks_dir=masks_dir,
        input_size=size,
        device=args.device,
        image_ext=image_ext,
        mask_pattern=mask_pattern,
        use_tta=args.tta,
    )
    suffix = " (TTA)" if args.tta else ""
    print(f"[{variant} on {dataset}]{suffix}  DSC={test_dice * 100:.2f}%  mIoU={test_iou * 100:.2f}%")

    metrics_file = ckpt_path.parent / ("test_metrics_tta.json" if args.tta else "test_metrics.json")
    with open(metrics_file, "w") as f:
        json.dump({"variant": variant, "dataset": dataset, "test_dice": test_dice, "test_iou": test_iou}, f, indent=2)


if __name__ == "__main__":
    main()
