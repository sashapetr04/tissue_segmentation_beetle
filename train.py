#!/usr/bin/env python3
"""
Train on pre-cached patch batches (.npz) produced by precache_patches.py.

Example:
python train.py \
  --wsd-repo-path /home/a.petrova/beetle/test/pathology-whole-slide-data/wholeslidedata \
  --patches-root /srv/data1/data_repository/BEETLE-ds/data/patches \
  --exp-name 19_04_unet_beetle_5fold_cached_batch_16_size_256 \
  --device cuda:0 \
  --epochs 20 \
  --batch-size 16 \
  --num-workers 4 \
  --fold 1
"""

import argparse
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter

import train_all_in_one as base
from losses import CombinedLoss


class CachedNpzDataset:
    """Loads pre-generated batches from batch_*.npz files."""

    def __init__(self, batches_dir: Path, shuffle: bool = False, seed: int | None = None):
        self.batches_dir = Path(batches_dir)
        self.batch_files = sorted(self.batches_dir.glob("batch_*.npz"))
        if not self.batch_files:
            raise RuntimeError(f"Кэш батчей пуст или не найден: {self.batches_dir}")

        self.shuffle = shuffle
        self.seed = seed
        self._epoch = 0

    def close(self):
        return

    def set_epoch(self, epoch: int):
        self._epoch = epoch

    def __len__(self):
        return len(self.batch_files)

    def __iter__(self):
        files = list(self.batch_files)

        if self.shuffle:
            rng = random.Random(None if self.seed is None else self.seed + self._epoch)
            rng.shuffle(files)

        for batch_file in files:
            with np.load(batch_file) as payload:
                x_batch = payload["x_batch"]  # uint8, NCHW
                y_batch = payload["y_batch"]  # uint8/uint16, NHW

            x_tensor = torch.from_numpy(x_batch).float() / 255.0
            y_tensor = torch.from_numpy(y_batch).long()
            yield x_tensor, y_tensor, None


def parse_args():
    parser = argparse.ArgumentParser(description="U-Net training from cached patch batches")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda:0, cpu)")
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size metadata only")
    parser.add_argument("--num-workers", type=int, default=None, help="Reserved for compatibility")
    parser.add_argument("--exp-name", type=str, default=None, help="Experiment name")
    parser.add_argument(
        "--wsd-repo-path",
        type=str,
        required=True,
        help="Path to cloned wholeslidedata repository",
    )
    parser.add_argument(
        "--patches-root",
        type=str,
        default="/srv/data1/data_repository/BEETLE-ds/data/patches",
        help="Root directory with fold_<k>/{train,val}/batch_*.npz",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Train only one fold (0..N-1). If omitted, train all folds.",
    )
    return parser.parse_args()


def train_fold_from_cache(fold, train_df, config, main_logger):
    fold_logger = base.setup_logger(
        name=f"Fold_{fold}",
        log_file=config.LOG_DIR / f"train_fold_{fold}.log",
    )
    fold_logger.info(f"\n{'='*50}\n🎯 Начало обучения Fold {fold} (cached)\n{'='*50}")

    fold_root = Path(config.PATCHES_ROOT) / f"fold_{fold}"
    train_dir = fold_root / "train"
    val_dir = fold_root / "val"

    train_dataset = CachedNpzDataset(
        train_dir,
        shuffle=True,
        seed=config.SEED,
    )
    val_dataset = CachedNpzDataset(
        val_dir,
        shuffle=False,
    )

    fold_logger.info(f"📦 Cached batches: train={len(train_dataset)}, val={len(val_dataset)}")

    writer = SummaryWriter(log_dir=str(config.LOG_DIR / f"tensorboard/fold_{fold}"))

    model = base.UNet(
        in_channels=config.INPUT_CHANNELS,
        num_classes=config.NUM_CLASSES,
        features=(64, 128, 256),
    ).to(config.DEVICE)
    base.model_memory_report(model, logger=fold_logger)

    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)

    class_weights = base.calculate_class_weights_from_annotations(
        df=train_df,
        base_dir=config.BASE_DIR,
        num_classes=config.NUM_CLASSES,
        n_samples=min(30, len(train_df)),
    ).to(config.DEVICE)

    criterion = CombinedLoss(
        ce_weight=0.1,
        dice_weight=0.9,
        num_classes=config.NUM_CLASSES,
        class_weights=class_weights,
        ce_ignore_index=config.BACKGROUND_CLASS_INDEX,
        dice_exclude_class=config.BACKGROUND_CLASS_INDEX,
        label_smoothing=0.05,
    ).to(config.DEVICE)

    best_val_dice = 0.0
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_dice": [],
        "val_dice": [],
        "val_dice_per_class": [],
    }

    try:
        for epoch in range(config.EPOCHS):
            start_time = time.time()

            train_dataset.set_epoch(epoch)

            train_loss, train_dice = base.train_one_epoch(
                model=model,
                dataset=train_dataset,
                optimizer=optimizer,
                criterion=criterion,
                device=config.DEVICE,
                epoch=epoch,
                writer=writer,
                fold=fold,
                logger=fold_logger,
            )
            val_loss, val_dice, val_dice_per_class = base.validate(
                model=model,
                dataset=val_dataset,
                criterion=criterion,
                device=config.DEVICE,
                epoch=epoch,
                writer=writer,
                fold=fold,
                logger=fold_logger,
            )

            history["train_loss"].append(float(train_loss))
            history["val_loss"].append(float(val_loss))
            history["train_dice"].append(float(train_dice))
            history["val_dice"].append(float(val_dice))
            history["val_dice_per_class"].append(
                [None if not np.isfinite(v) else float(v) for v in np.asarray(val_dice_per_class, dtype=float)]
            )

            fold_logger.info(
                f"Epoch {epoch + 1}/{config.EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                f"Train Dice: {train_dice:.4f} | Val Dice: {val_dice:.4f} | "
                f"Time: {time.time() - start_time:.1f}s"
            )

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "val_dice": float(val_dice),
                        "val_loss": float(val_loss),
                    },
                    config.CHECKPOINT_DIR / f"best_model_fold_{fold}.pth",
                )
                fold_logger.info(f"💾 Saved best model (Dice: {val_dice:.4f})")

        with open(config.LOG_DIR / f"history_fold_{fold}.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)

        fold_logger.info(f"✅ Fold {fold} завершён | Best Val Dice: {best_val_dice:.4f}")

    finally:
        writer.close()
        train_dataset.close()
        val_dataset.close()
        base.cleanup_cuda_memory(device=config.DEVICE)

    return history, best_val_dice


if __name__ == "__main__":
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    args = parse_args()

    base.setup_wsd_import(args.wsd_repo_path)
    base.Config.update(args)
    base.Config.PATCHES_ROOT = Path(args.patches_root)

    if base.Config.DEVICE.type == "cuda":
        dev_idx = base.get_cuda_device_index(base.Config.DEVICE)
        if dev_idx is not None:
            torch.cuda.set_device(dev_idx)

    base.set_seed(base.Config.SEED, device=base.Config.DEVICE)

    if base.Config.DEVICE.type == "cuda":
        base.cleanup_cuda_memory(device=base.Config.DEVICE)

    base.Config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    base.Config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    main_logger = base.setup_logger(log_file=base.Config.LOG_DIR / "train.log")

    try:
        main_logger.info(f"🔥 PyTorch {torch.__version__} | Device: {base.Config.DEVICE}")
        main_logger.info(f"📦 Patches root: {base.Config.PATCHES_ROOT}")
        main_logger.info(f"🚀 Запуск обучения {base.Config.EXP_NAME}")

        valid_df = base.load_and_validate_data(base.Config)
        all_fold_scores = []

        if args.fold is not None:
            if not (0 <= args.fold < base.Config.NUM_FOLDS):
                raise ValueError(f"--fold должен быть в диапазоне [0, {base.Config.NUM_FOLDS - 1}]")
            folds = [args.fold]
        else:
            folds = list(range(base.Config.NUM_FOLDS))

        for fold in folds:
            train_df = valid_df[valid_df["fold"] != fold].reset_index(drop=True)
            _, best_dice = train_fold_from_cache(fold, train_df, base.Config, main_logger)
            all_fold_scores.append(float(best_dice))
            main_logger.info(f"\n📈 Fold {fold} Best Dice: {best_dice:.4f}")

        if all_fold_scores:
            main_logger.info(
                f"🏁 CV finished | Mean best Dice: {np.mean(all_fold_scores):.4f} | "
                f"Std: {np.std(all_fold_scores):.4f}"
            )

        sys.exit(0)

    except Exception as e:
        main_logger.error(f"❌ Unexpected error: {e}")
        main_logger.error(traceback.format_exc())
        base.cleanup_cuda_memory(device=base.Config.DEVICE)
        sys.exit(1)