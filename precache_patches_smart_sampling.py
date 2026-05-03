#!/usr/bin/env python3
"""
Предварительная генерация и сохранение батчей патчей на диск
с равномерным покрытием WSI.

Что меняется по сравнению с прежней версией:
- патчи генерируются ПО ОДНОМУ WSI ЗА РАЗ
- итоговое число батчей и формат кэша остаются прежними
- train/val по-прежнему разделены по fold
- выходной layout не меняется:
    <cache_root>/fold_<k>/train/batch_*.npz
    <cache_root>/fold_<k>/val/batch_*.npz
"""

import argparse
import json
import logging
import math
import sys
import tempfile
from collections import defaultdict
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

    required_cols = ["wsi_path", "annotation_xml_path", "validation_fold"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"В CSV отсутствуют колонки: {missing_cols}")

    df = df.dropna(subset=required_cols).reset_index(drop=True)

    df["wsi_exists"] = df["wsi_path"].apply(lambda x: (base_dir / x).exists())
    df["xml_exists"] = df["annotation_xml_path"].apply(lambda x: (base_dir / x).exists())

    valid_df = df[(df["wsi_exists"]) & (df["xml_exists"])].reset_index(drop=True)
    valid_df["fold"] = valid_df["validation_fold"].apply(lambda x: int(str(x).split("fold")[1]))
    return valid_df


def row_to_pair(row, base_dir: Path):
    return {
        "wsi": {"path": str(base_dir / row["wsi_path"])},
        "wsa": {"path": str(base_dir / row["annotation_xml_path"])},
    }


def create_user_config_for_pairs(
    mode: str,
    pairs: list,
    config_path: Path,
    img_size: int,
    batch_size: int,
):
    if mode not in {"training", "validation"}:
        raise ValueError(f"Unsupported mode: {mode}")

    yaml_source = {
        "training": pairs if mode == "training" else [],
        "validation": pairs if mode == "validation" else [],
    }

    yaml_config = {
        "wholeslidedata": {
            "default": {
                "yaml_source": yaml_source,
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

    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_config, f, default_flow_style=False, sort_keys=False)

    return config_path


def preprocess_batch(x_batch, y_batch):
    # Предполагаем, что wholeslidedata уже возвращает корректный RGB.
    # Принудительный reverse каналов убран.
    if x_batch.max() > 1.0:
        x_batch = x_batch / 255.0

    x_batch = torch.from_numpy(x_batch).float().permute(0, 3, 1, 2)

    if y_batch.ndim == 4 and y_batch.shape[-1] > 1:
        y_batch = y_batch.argmax(axis=-1)

    y_batch = torch.from_numpy(y_batch).long()
    return x_batch, y_batch


def encode_batch_for_disk(x_batch, y_batch):
    x_np = x_batch.cpu().numpy()
    x_uint8 = np.clip(np.rint(x_np * 255.0), 0, 255).astype(np.uint8)

    y_np = y_batch.cpu().numpy()
    y_max = int(y_np.max()) if y_np.size else 0
    y_dtype = np.uint8 if y_max <= 255 else np.uint16
    y_compact = y_np.astype(y_dtype, copy=False)
    return x_uint8, y_compact


def _distribute_samples_evenly(total_samples: int, n_items: int) -> list[int]:
    if n_items <= 0:
        return []

    base = total_samples // n_items
    rem = total_samples % n_items
    out = [base] * n_items
    for i in range(rem):
        out[i] += 1
    return out


def _flush_ready_batches(
    x_buffer: list[np.ndarray],
    y_buffer: list[np.ndarray],
    batch_size: int,
    cache_dir: Path,
    batch_index: int,
):
    while len(x_buffer) >= batch_size:
        x_batch = np.stack(x_buffer[:batch_size], axis=0)
        y_batch = np.stack(y_buffer[:batch_size], axis=0)

        batch_path = cache_dir / f"batch_{batch_index:05d}.npz"
        np.savez_compressed(batch_path, x_batch=x_batch, y_batch=y_batch)

        del x_buffer[:batch_size]
        del y_buffer[:batch_size]
        batch_index += 1

    return batch_index


def _generate_samples_from_single_wsi(
    mode: str,
    pair: dict,
    samples_needed: int,
    img_size: int,
    batch_size: int,
    cpus: int,
):
    from wholeslidedata.iterators import create_batch_iterator

    if samples_needed <= 0:
        return [], []

    num_batches = math.ceil(samples_needed / batch_size)

    with tempfile.TemporaryDirectory(prefix=f"wsd_{mode}_") as tmpdir:
        config_path = Path(tmpdir) / "user_config.yml"
        create_user_config_for_pairs(
            mode=mode,
            pairs=[pair],
            config_path=config_path,
            img_size=img_size,
            batch_size=batch_size,
        )

        x_out = []
        y_out = []

        with create_batch_iterator(
            mode=mode,
            user_config=str(config_path),
            number_of_batches=num_batches,
            cpus=cpus,
        ) as iterator:
            for x_batch, y_batch, batch_info in iterator:
                x_batch, y_batch = preprocess_batch(x_batch, y_batch)
                x_compact, y_compact = encode_batch_for_disk(x_batch, y_batch)

                for i in range(x_compact.shape[0]):
                    x_out.append(x_compact[i])
                    y_out.append(y_compact[i])
                    if len(x_out) >= samples_needed:
                        return x_out, y_out

        if len(x_out) < samples_needed:
            raise RuntimeError(
                f"Не удалось набрать достаточно патчей для одного WSI в режиме {mode}: "
                f"requested={samples_needed}, got={len(x_out)}"
            )

        return x_out, y_out


def cache_mode_batches_balanced_by_wsi(
    mode: str,
    pairs: list[dict],
    number_of_batches: int,
    batch_size: int,
    img_size: int,
    cpus: int,
    cache_dir: Path,
    reuse_existing: bool,
    logger,
):
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(cache_dir.glob("batch_*.npz"))

    if reuse_existing and len(existing) == number_of_batches:
        logger.info(f"[{mode}] reuse cache: {cache_dir} ({len(existing)} batches)")
        return

    if existing:
        for path in existing:
            path.unlink()

    if not pairs:
        raise RuntimeError(f"[{mode}] пустой список WSI")

    total_samples = number_of_batches * batch_size
    samples_per_wsi = _distribute_samples_evenly(total_samples, len(pairs))

    logger.info(
        f"[{mode}] generate cache: {cache_dir} | "
        f"wsi={len(pairs)} total_samples={total_samples} "
        f"~{samples_per_wsi[0] if samples_per_wsi else 0} per WSI"
    )

    x_buffer = []
    y_buffer = []
    batch_index = 0

    for idx, (pair, n_samples) in enumerate(
        tqdm(list(zip(pairs, samples_per_wsi)), total=len(pairs), desc=f"WSI-balanced {mode}")
    ):
        if n_samples == 0:
            continue

        x_samples, y_samples = _generate_samples_from_single_wsi(
            mode=mode,
            pair=pair,
            samples_needed=n_samples,
            img_size=img_size,
            batch_size=batch_size,
            cpus=cpus,
        )

        x_buffer.extend(x_samples)
        y_buffer.extend(y_samples)

        batch_index = _flush_ready_batches(
            x_buffer=x_buffer,
            y_buffer=y_buffer,
            batch_size=batch_size,
            cache_dir=cache_dir,
            batch_index=batch_index,
        )

    if x_buffer or y_buffer:
        if len(x_buffer) != batch_size or len(y_buffer) != batch_size:
            raise RuntimeError(
                f"[{mode}] после генерации остался неполный батч: "
                f"x={len(x_buffer)} y={len(y_buffer)} batch_size={batch_size}"
            )
        batch_index = _flush_ready_batches(
            x_buffer=x_buffer,
            y_buffer=y_buffer,
            batch_size=batch_size,
            cache_dir=cache_dir,
            batch_index=batch_index,
        )

    saved = len(list(cache_dir.glob("batch_*.npz")))
    if saved != number_of_batches:
        raise RuntimeError(
            f"[{mode}] сохранено не то число батчей: expected={number_of_batches}, got={saved}"
        )

    logger.info(f"[{mode}] done: {saved} batches")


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
        default="/srv/data1/data_repository/BEETLE-ds/data/patches_smart_512_train_1000_val_200_batch_16",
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
    cache_root.mkdir(parents=True, exist_ok=True)

    for fold in folds:
        train_df = valid_df[valid_df["fold"] != fold].reset_index(drop=True)
        val_df = valid_df[valid_df["fold"] == fold].reset_index(drop=True)
        logger.info(f"Fold {fold}: train={len(train_df)} val={len(val_df)}")

        train_pairs = [row_to_pair(row, base_dir) for _, row in train_df.iterrows()]
        val_pairs = [row_to_pair(row, base_dir) for _, row in val_df.iterrows()]

        fold_cache = cache_root / f"fold_{fold}"

        cache_mode_batches_balanced_by_wsi(
            mode="training",
            pairs=train_pairs,
            number_of_batches=args.train_batches,
            batch_size=args.batch_size,
            img_size=args.img_size,
            cpus=args.num_workers,
            cache_dir=fold_cache / "train",
            reuse_existing=args.reuse_existing,
            logger=logger,
        )

        cache_mode_batches_balanced_by_wsi(
            mode="validation",
            pairs=val_pairs,
            number_of_batches=args.val_batches,
            batch_size=args.batch_size,
            img_size=args.img_size,
            cpus=args.num_workers,
            cache_dir=fold_cache / "val",
            reuse_existing=args.reuse_existing,
            logger=logger,
        )

    logger.info(f"Done. Cache root: {cache_root}")


if __name__ == "__main__":
    main()