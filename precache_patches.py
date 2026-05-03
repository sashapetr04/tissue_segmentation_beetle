#!/usr/bin/env python3
"""
Предварительная генерация и сохранение батчей патчей на диск.

Пример запуска:
python precache_patches.py \
  --wsd-repo-path /home/a.petrova/beetle/test/pathology-whole-slide-data/wholeslidedata \
  --train-batches 10000 \
  --val-batches 2000 \
  --num-workers 4 \
  --batch-size 16
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import yaml


DEFAULT_BASE_DIR = Path("/srv/data1/data_repository/BEETLE-ds/data")
DEFAULT_CSV_PATH = Path("/srv/data1/data_repository/BEETLE-ds/data_overview.csv")
DEFAULT_NUM_FOLDS = 5
DEFAULT_NUM_WORKERS = 4
DEFAULT_IMG_SIZE = 512


def setup_wsd_import(repo_path: str):
    wsd_path = Path(repo_path).resolve()
    if not wsd_path.exists():
        raise FileNotFoundError(
            f"Репозиторий wholeslidedata не найден: {wsd_path}\n"
            f"Укажите корректный путь через --wsd-repo-path"
        )
    sys.path.insert(0, str(wsd_path))


def setup_logger(name="PatchCache", log_file=None):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    return logger


def load_and_validate_data(base_dir: Path, csv_path: Path):
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["wsi_path", "annotation_mask_path"]).reset_index(drop=True)

    df["wsi_exists"] = df["wsi_path"].apply(lambda x: (base_dir / x).exists())
    df["mask_exists"] = df["annotation_mask_path"].apply(lambda x: (base_dir / x).exists())

    valid_df = df[(df["wsi_exists"]) & (df["mask_exists"])].reset_index(drop=True)
    valid_df["fold"] = valid_df["validation_fold"].apply(lambda x: int(str(x).split("fold")[1]))
    return valid_df


def create_user_config_for_fold(fold, train_df, val_df, config_path, base_dir: Path, img_size: int, batch_size: int):
    train_pairs = [
        {
            "wsi": {"path": str(base_dir / row["wsi_path"])},
            "wsa": {"path": str(base_dir / row["annotation_xml_path"])},
        }
        for _, row in train_df.iterrows()
    ]

    val_pairs = [
        {
            "wsi": {"path": str(base_dir / row["wsi_path"])},
            "wsa": {"path": str(base_dir / row["annotation_xml_path"])},
        }
        for _, row in val_df.iterrows()
    ]

    yaml_config = {
        "wholeslidedata": {
            "default": {
                "yaml_source": {
                    "training": train_pairs,
                    "validation": val_pairs,
                },
                "labels": {
                    "other": 1,
                    "non-invasive epithelium": 2,
                    "invasive epithelium": 3,
                    "necrosis": 4,
                },
                "batch_shape": {
                    "shape": [img_size, img_size, 3],
                    "batch_size": batch_size,
                    "spacing": 0.5,
                },
                "image_backend": "tiffslide",
                "label_sampler_name": "BalancedLabelSampler",
                "annotation_sampler_name": "BalancedAnnotationSampler",
            }
        }
    }

    with open(config_path, "w") as f:
        yaml.dump(yaml_config, f, default_flow_style=False)

    return config_path


def preprocess_batch(x_batch, y_batch):
    if x_batch.shape[-1] == 3:
        x_batch = x_batch[:, :, :, ::-1].copy()

    if x_batch.max() > 1.0:
        x_batch = x_batch / 255.0

    x_batch = torch.from_numpy(x_batch).float().permute(0, 3, 1, 2)

    if y_batch.ndim == 4 and y_batch.shape[-1] > 1:
        y_batch = y_batch.argmax(axis=-1)

    y_batch = torch.from_numpy(y_batch).long()
    return x_batch, y_batch


def encode_batch_for_disk(x_batch, y_batch):
    """
    Компактное представление:
    - x_batch: float32 [0..1] -> uint8 [0..255]
    - y_batch: int64 -> uint8/uint16 в зависимости от количества классов
    """
    x_np = x_batch.cpu().numpy()
    x_uint8 = np.clip(np.rint(x_np * 255.0), 0, 255).astype(np.uint8)

    y_np = y_batch.cpu().numpy()
    y_max = int(y_np.max()) if y_np.size else 0
    y_dtype = np.uint8 if y_max <= 255 else np.uint16
    y_compact = y_np.astype(y_dtype, copy=False)
    return x_uint8, y_compact


def cache_mode_batches(mode, user_config_path, number_of_batches, cpus, cache_dir, reuse_existing, logger):
    from wholeslidedata.iterators import create_batch_iterator

    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(cache_dir.glob("batch_*.npz"))

    if reuse_existing and len(existing) == number_of_batches:
        logger.info(f"[{mode}] reuse cache: {cache_dir} ({len(existing)} batches)")
        return

    if existing:
        for path in existing:
            path.unlink()

    logger.info(f"[{mode}] generate cache: {cache_dir}")
    with create_batch_iterator(
        mode=mode,
        user_config=str(user_config_path),
        number_of_batches=number_of_batches,
        cpus=cpus,
    ) as iterator:
        for batch_idx, (x_batch, y_batch, batch_info) in enumerate(
            tqdm(iterator, total=number_of_batches, desc=f"Cache {mode}")
        ):
            x_batch, y_batch = preprocess_batch(x_batch, y_batch)
            x_compact, y_compact = encode_batch_for_disk(x_batch, y_batch)
            batch_path = cache_dir / f"batch_{batch_idx:05d}.npz"
            # batch_info обычно довольно объемный и в обучении не используется.
            # Для экономии места сохраняем только данные батча.
            np.savez_compressed(batch_path, x_batch=x_compact, y_batch=y_compact)

    logger.info(f"[{mode}] done: {number_of_batches} batches")


def parse_args():
    parser = argparse.ArgumentParser(description="Pre-cache wholeslidedata patches to disk")
    parser.add_argument("--wsd-repo-path", type=str, required=True, help="Путь к репозиторию wholeslidedata")
    parser.add_argument("--num-workers", type=int, default=DEFAULT_NUM_WORKERS, help="Количество CPU для итератора")
    parser.add_argument("--train-batches", type=int, default=2000, help="Количество train-батчей на фолд")
    parser.add_argument("--val-batches", type=int, default=600, help="Количество val-батчей на фолд")
    parser.add_argument("--fold", type=int, default=None, help="Индекс одного фолда (0..N-1), иначе все фолды")
    parser.add_argument("--num-folds", type=int, default=DEFAULT_NUM_FOLDS, help="Общее число фолдов")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size для генерации патчей")
    parser.add_argument("--img-size", type=int, default=DEFAULT_IMG_SIZE, help="Размер патча")
    parser.add_argument("--base-dir", type=str, default=str(DEFAULT_BASE_DIR), help="Корневая директория датасета")
    parser.add_argument("--csv-path", type=str, default=str(DEFAULT_CSV_PATH), help="Путь к CSV с метаданными")
    parser.add_argument(
        "--logs-dir",
        type=str,
        default=str(Path.home() / "beetle/test/logs"),
        help="Папка для логов",
    )
    parser.add_argument(
        "--cache-root",
        type=str,
        default="/srv/data1/data_repository/BEETLE-ds/data/patches_512_train_10000_val_2000_batch_16",
        help="Корневая директория кэша",
    )
    parser.add_argument(
        "--reuse-existing",
        action="store_true",
        help="Переиспользовать кэш, если число файлов совпадает с ожидаемым",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    setup_wsd_import(args.wsd_repo_path)
    log_dir = Path(args.logs_dir) / "patches_cache"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(name="PatchCache", log_file=log_dir / "precache_patches.log")
    logger.info("Start pre-caching patches")

    base_dir = Path(args.base_dir)
    csv_path = Path(args.csv_path)
    valid_df = load_and_validate_data(base_dir=base_dir, csv_path=csv_path)
    logger.info(f"Valid pairs: {len(valid_df)}")

    if args.fold is not None and not (0 <= args.fold < args.num_folds):
        raise ValueError(f"--fold должен быть в диапазоне [0, {args.num_folds - 1}]")

    folds = [args.fold] if args.fold is not None else list(range(args.num_folds))
    cache_root = Path(args.cache_root)
    configs_root = cache_root / "configs"
    configs_root.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        train_df = valid_df[valid_df["fold"] != fold].reset_index(drop=True)
        val_df = valid_df[valid_df["fold"] == fold].reset_index(drop=True)
        logger.info(f"Fold {fold}: train={len(train_df)} val={len(val_df)}")

        user_config_path = create_user_config_for_fold(
            fold=fold,
            train_df=train_df,
            val_df=val_df,
            config_path=configs_root / f"user_config_fold_{fold}.yml",
            base_dir=base_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
        )
        logger.info(f"Fold {fold}: user_config -> {user_config_path}")

        fold_cache = cache_root / f"fold_{fold}"
        cache_mode_batches(
            mode="training",
            user_config_path=user_config_path,
            number_of_batches=args.train_batches,
            cpus=args.num_workers,
            cache_dir=fold_cache / "train",
            reuse_existing=args.reuse_existing,
            logger=logger,
        )
        cache_mode_batches(
            mode="validation",
            user_config_path=user_config_path,
            number_of_batches=args.val_batches,
            cpus=args.num_workers,
            cache_dir=fold_cache / "val",
            reuse_existing=args.reuse_existing,
            logger=logger,
        )

    logger.info(f"Done. Cache root: {cache_root}")


if __name__ == "__main__":
    main()
