"""Train any DRONE variant on HAM10000, ISIC2018, or ISIC2017.

Default hyperparameters follow Section 3 of the DRONE paper:
    - Input size: 128 x 128 RGB
    - Optical encoder: 6 diffractive layers (lambda=500nm, z=2cm, dx=100um)
    - Loss: 0.35*Dice + 0.35*BCE + 0.30*FocalTversky (alpha=0.7, beta=0.3, gamma=0.75)
    - Optimizer: Adam (lr=1e-3) + CosineAnnealingLR (eta_min=1e-6)
    - Epochs: 100, Batch size: 16, Standard H/V flip + rot90 + color jitter
    - Evaluation: Native resolution after bilinear upsampling
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import (  # noqa: E402
    DATASET_SPECS,
    VARIANTS,
    DiceBCEFocalTverskyLoss,
    DiceBCELoss,
    SkinLesionDataset,
    augment_train,
    build_model,
    count_parameters,
    dice_coef,
    evaluate_at_original_resolution,
    get_splits,
    iou_binary,
    resolve_dataset_paths,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a DRONE diffractive optical segmentation model.")
    parser.add_argument("--variant", type=str, choices=list(VARIANTS.keys()), required=True)
    parser.add_argument("--dataset", type=str, choices=list(DATASET_SPECS.keys()), default="isic2018")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data", help="Root folder containing dataset directories.")
    parser.add_argument("--split-file", type=Path, default=None, help="Optional JSON file with train/val/test IDs.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory for checkpoints and logs.")
    parser.add_argument("--num-layers", type=int, default=6, help="Number of diffractive layers L.")
    parser.add_argument("--size", type=int, default=128, help="Square input resolution (H=W).")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--loss", type=str, choices=["focal_tversky", "dice_bce"], default="focal_tversky")
    parser.add_argument("--no-augment", action="store_true", help="Disable training data augmentations.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    images_dir, masks_dir, image_ext, mask_pattern = resolve_dataset_paths(args.dataset, args.data_root)
    split_file = args.split_file or (args.data_root / f"splits_{args.dataset}.json")
    splits = get_splits(args.dataset, args.data_root, split_file=split_file, seed=args.seed)

    train_transform = None if args.no_augment else augment_train
    train_ds = SkinLesionDataset(
        splits["train"], images_dir, masks_dir, size=args.size,
        image_ext=image_ext, mask_pattern=mask_pattern, transform=train_transform,
    )
    val_ds = SkinLesionDataset(
        splits["val"], images_dir, masks_dir, size=args.size,
        image_ext=image_ext, mask_pattern=mask_pattern, transform=None,
    )

    pin_mem = args.device.startswith("cuda")
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin_mem,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=max(0, min(2, args.num_workers)), pin_memory=pin_mem,
    )

    model = build_model(args.variant, num_layers=args.num_layers, size=args.size).to(args.device)
    param_stats = count_parameters(model)
    print(
        f"Model: {args.variant} | Dataset: {args.dataset} | "
        f"Params: {param_stats['total'] / 1e6:.3f}M "
        f"(optical={param_stats['optical']:,}, electronic={param_stats['electronic']:,})"
    )

    criterion = (
        DiceBCEFocalTverskyLoss() if args.loss == "focal_tversky" else DiceBCELoss()
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=1e-6
    )

    save_dir = args.output_dir or (ROOT / "checkpoints" / f"{args.dataset}_{args.variant}")
    save_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "variant": args.variant,
        "dataset": args.dataset,
        "num_layers": args.num_layers,
        "size": args.size,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "loss": args.loss,
        "augment": not args.no_augment,
        "seed": args.seed,
        "params": param_stats,
    }
    with open(save_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    best_val_dice = -1.0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        train_dice = 0.0
        n_train = 0

        for imgs, masks in tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False):
            imgs = imgs.to(args.device, non_blocking=pin_mem)
            masks = masks.to(args.device, non_blocking=pin_mem)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, masks)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            with torch.no_grad():
                train_dice += dice_coef(logits, masks).item()
            n_train += 1

        train_loss /= max(1, n_train)
        train_dice /= max(1, n_train)

        model.eval()
        val_loss = 0.0
        val_dice = 0.0
        val_iou = 0.0
        n_val = 0
        with torch.no_grad():
            for imgs, masks in val_loader:
                imgs = imgs.to(args.device, non_blocking=pin_mem)
                masks = masks.to(args.device, non_blocking=pin_mem)
                logits = model(imgs)
                val_loss += criterion(logits, masks).item()
                val_dice += dice_coef(logits, masks).item()
                val_iou += iou_binary(logits, masks).item()
                n_val += 1

        val_loss /= max(1, n_val)
        val_dice /= max(1, n_val)
        val_iou /= max(1, n_val)
        scheduler.step()

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_dice": train_dice,
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_iou": val_iou,
            "lr": optimizer.param_groups[0]["lr"],
        }
        history.append(record)
        with open(save_dir / "train_log.json", "w") as f:
            json.dump(history, f, indent=2)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} train_dice={train_dice:.4f} | "
            f"val_loss={val_loss:.4f} val_dice={val_dice:.4f} val_iou={val_iou:.4f}"
        )

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "val_dice": val_dice,
                    "config": config,
                },
                save_dir / "best.pt",
            )

    # Final native-resolution evaluation using best checkpoint.
    ckpt = torch.load(save_dir / "best.pt", map_location=args.device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    test_dice, test_iou = evaluate_at_original_resolution(
        model,
        splits["test"],
        images_dir=images_dir,
        masks_dir=masks_dir,
        input_size=args.size,
        device=args.device,
        image_ext=image_ext,
        mask_pattern=mask_pattern,
    )
    print(f"Test [native resolution]: DSC={test_dice * 100:.2f}%  mIoU={test_iou * 100:.2f}%")
    with open(save_dir / "test_metrics.json", "w") as f:
        json.dump({"test_dice": test_dice, "test_iou": test_iou}, f, indent=2)


if __name__ == "__main__":
    main()
