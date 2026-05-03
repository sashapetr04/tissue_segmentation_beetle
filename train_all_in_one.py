#!/usr/bin/env python3
"""
U-Net 5-Fold Cross-Validation Training Script
Запуск:
python train_all_in_one.py --wsd-repo-path /path/to/wholeslidedata

Добавлено:
- Контроль GPU памяти
- Перехват CUDA OOM
- Аккуратная очистка памяти
- Controlled shutdown при достижении лимитов
- AMP (autocast + GradScaler) для CUDA
"""

import sys
import os
import gc
import json
import time
import random
import logging
import argparse
import traceback
import yaml
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch.utils.tensorboard import SummaryWriter
from torch.optim import Adam

from losses import CombinedLoss, calculate_dice_score


# =============================================================================
# 📦 ИМПОРТ ИЗ ЛОКАЛЬНОГО РЕПОЗИТОРИЯ
# =============================================================================
def setup_wsd_import(repo_path: str):
    """Добавляет локальный репозиторий в sys.path перед импортом wholeslidedata"""
    wsd_path = Path(repo_path).resolve()
    if not wsd_path.exists():
        raise FileNotFoundError(
            f"❌ Репозиторий wholeslidedata не найден: {wsd_path}\n"
            f"Укажите корректный путь через --wsd-repo-path"
        )

    sys.path.insert(0, str(wsd_path))
    print(f"✅ Импортируем wholeslidedata из: {wsd_path}")


# =============================================================================
# CONFIGURATION
# =============================================================================
class Config:
    BASE_DIR = Path('/srv/data1/data_repository/BEETLE-ds/data')
    CSV_PATH = Path('/srv/data1/data_repository/BEETLE-ds/data_overview.csv')
    WSD_REPO_PATH = '/home/a.petrova/beetle/test/pathology-whole-slide-data/wholeslidedata'

    EXP_NAME = '13_04_unet_3_layers_beetle_5fold_weighted'
    LOG_DIR = Path.home() / f'beetle/test/logs/{EXP_NAME}'
    CHECKPOINT_DIR = Path.home() / f'beetle/test/checkpoints/{EXP_NAME}'

    INPUT_CHANNELS = 3
    NUM_CLASSES = 5
    # Класс фона в маске (0): не входит в CrossEntropy и не усредняется в Dice в CombinedLoss
    BACKGROUND_CLASS_INDEX = 0
    IMG_SIZE = 256

    NUM_FOLDS = 5
    EPOCHS = 50
    BATCH_SIZE = 4
    NUM_WORKERS = 4
    LEARNING_RATE = 4e-5
    SEED = 42
    TRAIN_BATCHES = 2000
    VAL_BATCHES = 600
    PRECACHE_PATCHES = True
    REUSE_EXISTING_PATCH_CACHE = True
    PATCH_CACHE_ROOT = Path.home() / 'beetle/test/patch_cache'

    LOG_INTERVAL = 10
    DEVICE = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')

    # Защита от OOM
    MAX_RESERVED_FRAC_BEFORE_BATCH = 0.90
    MAX_RESERVED_FRAC_AFTER_BATCH = 0.92
    MAX_RESERVED_FRAC_AFTER_FORWARD = 0.94
    MAX_RESERVED_FRAC_AFTER_BACKWARD = 0.96
    MIN_FREE_MB_BEFORE_BATCH = 3000
    MIN_FREE_MB_AFTER_BATCH = 2500
    MIN_FREE_MB_AFTER_FORWARD = 2000
    MIN_FREE_MB_AFTER_BACKWARD = 1500
    # Проверка лимита VRAM не каждый батч (иначе много вызовов CUDA API). 0 = отключить.
    MEM_CHECK_EVERY_N_BATCHES = 50

    @classmethod
    def update(cls, args):
        if args.device:
            cls.DEVICE = torch.device(args.device)
        if args.epochs:
            cls.EPOCHS = args.epochs
        if args.batch_size:
            cls.BATCH_SIZE = args.batch_size
        if args.num_workers:
            cls.NUM_WORKERS = args.num_workers
        if args.exp_name:
            cls.EXP_NAME = args.exp_name
            cls.LOG_DIR = Path.home() / f'beetle/test/logs/{cls.EXP_NAME}'
            cls.CHECKPOINT_DIR = Path.home() / f'beetle/test/checkpoints/{cls.EXP_NAME}'
        if args.wsd_repo_path:
            cls.WSD_REPO_PATH = args.wsd_repo_path


# =============================================================================
# EXCEPTIONS
# =============================================================================
class MemoryLimitExceeded(Exception):
    """Исключение для controlled shutdown по лимиту памяти."""


# =============================================================================
# UTILS & LOGGING
# =============================================================================
def set_seed(seed=42, device=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # Только выбранная CUDA-карта, без manual_seed_all по всем GPU
    if torch.cuda.is_available() and device is not None and device.type == 'cuda':
        idx = get_cuda_device_index(device)
        if idx is not None:
            with torch.cuda.device(idx):
                torch.cuda.manual_seed(seed)


def setup_logger(name='Main', log_file=None):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    if not logger.handlers:
        formatter = logging.Formatter(
            '%(asctime)s | %(levelname)s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        if log_file:
            fh = logging.FileHandler(log_file)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)

    return logger


def is_cuda_oom(exc: Exception) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, RuntimeError) and (
        "cuda out of memory" in msg or
        ("cublas" in msg and "alloc" in msg) or
        ("cuda error" in msg and "out of memory" in msg)
    )


def get_cuda_device_index(device):
    """
    Индекс CUDA device. Без device не подставляем current_device() — только явный выбор.
    torch.device('cuda') без номера считается как cuda:0.
    """
    if not torch.cuda.is_available():
        return None
    if device is None:
        return None
    if isinstance(device, torch.device):
        if device.type != 'cuda':
            return None
        return device.index if device.index is not None else 0
    if isinstance(device, int):
        return device
    return None


def get_gpu_mem_stats(device):
    device_idx = get_cuda_device_index(device)
    if device_idx is None:
        return None

    props = torch.cuda.get_device_properties(device_idx)
    total_bytes = props.total_memory
    allocated = torch.cuda.memory_allocated(device_idx)
    reserved = torch.cuda.memory_reserved(device_idx)
    max_allocated = torch.cuda.max_memory_allocated(device_idx)
    max_reserved = torch.cuda.max_memory_reserved(device_idx)
    free_bytes_est = total_bytes - reserved

    return {
        "device": device_idx,
        "device_name": props.name,
        "total_mb": total_bytes / 1024**2,
        "allocated_mb": allocated / 1024**2,
        "reserved_mb": reserved / 1024**2,
        "max_allocated_mb": max_allocated / 1024**2,
        "max_reserved_mb": max_reserved / 1024**2,
        "free_mb_est": free_bytes_est / 1024**2,
        "allocated_frac": allocated / total_bytes,
        "reserved_frac": reserved / total_bytes,
    }


def log_gpu_mem(logger, prefix="", device=None):
    if device is None or device.type != 'cuda':
        return
    stats = get_gpu_mem_stats(device)
    if stats is None:
        return
    logger.info(
        f"{prefix} GPU{stats['device']} ({stats['device_name']}) | "
        f"alloc={stats['allocated_mb']:.1f} MB | "
        f"reserved={stats['reserved_mb']:.1f} MB | "
        f"max_alloc={stats['max_allocated_mb']:.1f} MB | "
        f"max_reserved={stats['max_reserved_mb']:.1f} MB | "
        f"free_est={stats['free_mb_est']:.1f} MB"
    )


def check_memory_limit(device, max_reserved_frac=0.90, min_free_mb=2048):
    if device is None or device.type != 'cuda':
        return
    stats = get_gpu_mem_stats(device)
    if stats is None:
        return

    if stats["reserved_frac"] >= max_reserved_frac:
        raise MemoryLimitExceeded(
            f"Reserved memory too high: "
            f"{stats['reserved_frac']:.3f} >= {max_reserved_frac:.3f}"
        )

    if stats["free_mb_est"] <= min_free_mb:
        raise MemoryLimitExceeded(
            f"Estimated free memory too low: "
            f"{stats['free_mb_est']:.1f} MB <= {min_free_mb:.1f} MB"
        )


def cleanup_cuda_memory(local_vars_dict=None, device=None, release_cuda_cache=True, run_gc=True):
    """
    Опционально удаляет ссылки в locals, empty_cache на выбранном GPU, gc.collect().
    На каждом батче не вызывать (run_gc/empty_cache) — сильно тормозит обучение.
    """
    if local_vars_dict is not None:
        for name in ("images", "masks", "outputs", "loss", "dice_scores", "preds"):
            if name in local_vars_dict:
                try:
                    del local_vars_dict[name]
                except Exception:
                    pass

    if release_cuda_cache and torch.cuda.is_available() and device is not None and device.type == 'cuda':
        idx = get_cuda_device_index(device)
        if idx is not None:
            with torch.cuda.device(idx):
                torch.cuda.empty_cache()
                try:
                    torch.cuda.ipc_collect()
                except Exception:
                    pass

    if run_gc:
        gc.collect()


def model_memory_report(model, logger=None):
    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    param_mb = param_count * 4 / 1024**2
    grad_mb = trainable_count * 4 / 1024**2
    adam_state_mb = param_mb * 2
    total_train_mb = param_mb + grad_mb + adam_state_mb

    msg = (
        f"🧠 Model params: {param_count:,} | "
        f"weights={param_mb:.2f} MB | "
        f"grads={grad_mb:.2f} MB | "
        f"adam≈{adam_state_mb:.2f} MB | "
        f"total_train_floor≈{total_train_mb:.2f} MB"
    )

    if logger:
        logger.info(msg)
    else:
        print(msg)


# =============================================================================
# ИМПОРТ ПОСЛЕ НАСТРОЙКИ ПУТЕЙ
# =============================================================================
def calculate_class_weights_from_annotations(df, base_dir, num_classes=5, n_samples=30):
    import numpy as np
    from wholeslidedata.annotation.wholeslideannotation import WholeSlideAnnotation
    from tqdm import tqdm
    import torch

    class_areas = np.zeros(num_classes)
    sample_df = df.sample(n=min(n_samples, len(df)), random_state=42)

    label_to_idx = {
        'other': 1,
        'non-invasive epithelium': 2,
        'invasive epithelium': 3,
        'necrosis': 4
    }

    print("📏 Оценка распределения классов по аннотациям...")
    debug_labels = set()

    for _, row in tqdm(sample_df.iterrows(), total=len(sample_df)):
        wsa_rel = row.get('annotation_xml_path', row.get('annotation_mask_path'))
        wsa_path = base_dir / wsa_rel
        if not wsa_path.exists():
            continue

        try:
            wsa = WholeSlideAnnotation(wsa_path)
            for ann in wsa.annotations:
                lbl = ann.label
                if hasattr(lbl, 'name'):
                    raw_label = str(lbl.name).strip().lower()
                elif hasattr(lbl, 'text'):
                    raw_label = str(lbl.text).strip().lower()
                elif hasattr(lbl, 'index'):
                    raw_label = str(lbl.index).strip().lower()
                else:
                    raw_label = str(lbl).strip().lower()

                debug_labels.add(raw_label)

                idx = label_to_idx.get(raw_label)

                if idx is None:
                    for key, val in label_to_idx.items():
                        if key in raw_label or raw_label in key:
                            idx = val
                            break

                if idx is None:
                    idx = 0

                class_areas[idx] += ann.area

        except Exception:
            continue

    print(f"🔍 Уникальные лейблы в данных: {debug_labels}")

    if class_areas.sum() == 0:
        print("⚠️ Площади = 0. Веса=1.0")
        return torch.ones(num_classes, dtype=torch.float32)

    fg_areas = class_areas[1:]
    fg_freq = fg_areas / fg_areas.sum()
    fg_freq = np.clip(fg_freq, 1e-6, None)

    median_freq = np.median(fg_freq)
    fg_weights = median_freq / fg_freq
    fg_weights = np.clip(fg_weights, 0.1, 8.0)

    weights = np.ones(num_classes)
    weights[1:] = fg_weights

    print(f"📊 Частоты (ткани): {np.round(fg_freq, 3)}")
    print(f"⚖️ Итоговые веса: {np.round(weights, 2)} (фон=1.0)")
    return torch.tensor(weights, dtype=torch.float32)


# =============================================================================
# DATA LOADING
# =============================================================================
def load_and_validate_data(config):
    df = pd.read_csv(config.CSV_PATH)
    df = df.dropna(subset=['wsi_path', 'annotation_mask_path']).reset_index(drop=True)

    df['wsi_exists'] = df['wsi_path'].apply(lambda x: (config.BASE_DIR / x).exists())
    df['mask_exists'] = df['annotation_mask_path'].apply(lambda x: (config.BASE_DIR / x).exists())

    valid_df = df[(df['wsi_exists']) & (df['mask_exists'])].reset_index(drop=True)
    valid_df['fold'] = valid_df['validation_fold'].apply(lambda x: int(x.split('fold')[1]))

    return valid_df


def create_user_config_for_fold(fold, train_df, val_df, config_path, config):
    train_pairs = [
        {
            'wsi': {'path': str(config.BASE_DIR / row['wsi_path'])},
            'wsa': {'path': str(config.BASE_DIR / row['annotation_xml_path'])}
        }
        for _, row in train_df.iterrows()
    ]

    val_pairs = [
        {
            'wsi': {'path': str(config.BASE_DIR / row['wsi_path'])},
            'wsa': {'path': str(config.BASE_DIR / row['annotation_xml_path'])}
        }
        for _, row in val_df.iterrows()
    ]

    yaml_config = {
        'wholeslidedata': {
            'default': {
                'yaml_source': {
                    'training': train_pairs,
                    'validation': val_pairs
                },
                'labels': {
                    'other': 1,
                    'non-invasive epithelium': 2,
                    'invasive epithelium': 3,
                    'necrosis': 4
                },
                'batch_shape': {
                    'shape': [config.IMG_SIZE, config.IMG_SIZE, 3],
                    'batch_size': config.BATCH_SIZE,
                    'spacing': 0.5
                },
                'image_backend': 'tiffslide',
                'label_sampler_name': 'BalancedLabelSampler',
                'annotation_sampler_name': 'BalancedAnnotationSampler'
            }
        }
    }

    with open(config_path, 'w') as f:
        yaml.dump(yaml_config, f, default_flow_style=False)

    return config_path


# =============================================================================
# DATASET WRAPPER
# =============================================================================
class WholeslideDataset:
    def __init__(self, mode, user_config_path, number_of_batches=1000, cpus=2, cached_batches_dir=None):
        self.mode = mode
        self.user_config_path = user_config_path
        self.number_of_batches = number_of_batches
        self.cpus = cpus
        self.cached_batches_dir = Path(cached_batches_dir) if cached_batches_dir else None
        self.iterator = None

    def close(self):
        if self.iterator is None:
            return
        stop_fn = getattr(self.iterator, "stop", None)
        if callable(stop_fn):
            try:
                stop_fn()
            except Exception:
                pass
        self.iterator = None

    @staticmethod
    def _preprocess_batch(x_batch, y_batch):
        if x_batch.shape[-1] == 3:
            x_batch = x_batch[:, :, :, ::-1].copy()

        if x_batch.max() > 1.0:
            x_batch = x_batch / 255.0

        x_batch = torch.from_numpy(x_batch).float().permute(0, 3, 1, 2)

        if y_batch.ndim == 4 and y_batch.shape[-1] > 1:
            y_batch = np.argmax(y_batch, axis=-1)

        y_batch = torch.from_numpy(y_batch).long()
        return x_batch, y_batch

    def _iter_cached_batches(self):
        batch_files = sorted(self.cached_batches_dir.glob('batch_*.pt'))
        if not batch_files:
            raise RuntimeError(f'Кэш патчей пуст: {self.cached_batches_dir}')

        for batch_file in batch_files:
            payload = torch.load(batch_file, map_location='cpu')
            yield payload['x_batch'], payload['y_batch'], payload.get('batch_info', None)

    def __iter__(self):
        if self.cached_batches_dir is not None:
            yield from self._iter_cached_batches()
            return

        from wholeslidedata.iterators import create_batch_iterator

        with create_batch_iterator(
            mode=self.mode,
            user_config=str(self.user_config_path),
            number_of_batches=self.number_of_batches,
            cpus=self.cpus
        ) as iterator:
            self.iterator = iterator
            try:
                for x_batch, y_batch, batch_info in iterator:
                    x_batch, y_batch = self._preprocess_batch(x_batch, y_batch)
                    yield x_batch, y_batch, batch_info
            finally:
                self.close()

    def __len__(self):
        if self.cached_batches_dir is not None:
            return len(list(self.cached_batches_dir.glob('batch_*.pt')))
        return self.number_of_batches


def cache_patches_to_disk(mode, user_config_path, number_of_batches, cpus, cache_dir, logger, reuse_existing=True):
    from wholeslidedata.iterators import create_batch_iterator

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    existing_files = sorted(cache_dir.glob('batch_*.pt'))

    if reuse_existing and len(existing_files) == number_of_batches:
        logger.info(f"📁 Используем существующий кэш патчей: {cache_dir} ({len(existing_files)} батчей)")
        return cache_dir

    if existing_files:
        for existing_file in existing_files:
            existing_file.unlink()

    logger.info(f"💾 Предварительно сохраняем патчи ({mode}) в: {cache_dir}")
    with create_batch_iterator(
        mode=mode,
        user_config=str(user_config_path),
        number_of_batches=number_of_batches,
        cpus=cpus
    ) as iterator:
        for batch_idx, (x_batch, y_batch, batch_info) in enumerate(
            tqdm(iterator, total=number_of_batches, desc=f'Caching {mode} patches')
        ):
            x_batch, y_batch = WholeslideDataset._preprocess_batch(x_batch, y_batch)
            batch_path = cache_dir / f'batch_{batch_idx:05d}.pt'
            torch.save(
                {
                    'x_batch': x_batch.cpu(),
                    'y_batch': y_batch.cpu(),
                    'batch_info': batch_info
                },
                batch_path
            )

    logger.info(f"✅ Патчи ({mode}) сохранены: {number_of_batches} батчей")
    return cache_dir


# =============================================================================
# MODEL & LOSS
# =============================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """Классическая U-Net (3 уровня, channels: 64-128-256-512)"""
    def __init__(self, in_channels=3, num_classes=5, features=(64, 128, 256, 512)):
        super().__init__()
        self.downs = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        for feature in features:
            self.downs.append(DoubleConv(in_channels, feature))
            in_channels = feature

        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        for feature in reversed(features):
            self.ups.append(nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2))
            self.ups.append(DoubleConv(feature * 2, feature))

        self.final_conv = nn.Conv2d(features[0], num_classes, kernel_size=1)

    def forward(self, x):
        skip_connections = []
        for down in self.downs:
            x = down(x)
            skip_connections.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        skip_connections = skip_connections[::-1]

        for idx in range(0, len(self.ups), 2):
            x = self.ups[idx](x)
            skip = skip_connections[idx // 2]

            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)

            x = torch.cat([skip, x], dim=1)
            x = self.ups[idx + 1](x)

        return self.final_conv(x)


class UNetPlusPlus(nn.Module):
    """
    UNet++ в стиле текущей реализации UNet.
    """
    def __init__(self, in_channels=3, num_classes=5, features=(64, 128, 256, 512), deep_supervision=False):
        super().__init__()
        self.deep_supervision = deep_supervision
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        f = features
        assert len(f) == 4, "Эта реализация ожидает features длины 4."

        self.conv0_0 = DoubleConv(in_channels, f[0])
        self.conv1_0 = DoubleConv(f[0], f[1])
        self.conv2_0 = DoubleConv(f[1], f[2])
        self.conv3_0 = DoubleConv(f[2], f[3])

        self.conv4_0 = DoubleConv(f[3], f[3] * 2)

        self.conv0_1 = DoubleConv(f[0] + f[1], f[0])
        self.conv1_1 = DoubleConv(f[1] + f[2], f[1])
        self.conv2_1 = DoubleConv(f[2] + f[3], f[2])
        self.conv3_1 = DoubleConv(f[3] + f[3] * 2, f[3])

        self.conv0_2 = DoubleConv(f[0] * 2 + f[1], f[0])
        self.conv1_2 = DoubleConv(f[1] * 2 + f[2], f[1])
        self.conv2_2 = DoubleConv(f[2] * 2 + f[3], f[2])

        self.conv0_3 = DoubleConv(f[0] * 3 + f[1], f[0])
        self.conv1_3 = DoubleConv(f[1] * 3 + f[2], f[1])

        self.conv0_4 = DoubleConv(f[0] * 4 + f[1], f[0])

        if self.deep_supervision:
            self.final1 = nn.Conv2d(f[0], num_classes, kernel_size=1)
            self.final2 = nn.Conv2d(f[0], num_classes, kernel_size=1)
            self.final3 = nn.Conv2d(f[0], num_classes, kernel_size=1)
            self.final4 = nn.Conv2d(f[0], num_classes, kernel_size=1)
        else:
            self.final_conv = nn.Conv2d(f[0], num_classes, kernel_size=1)

    def _upsample_like(self, x, ref):
        if x.shape[2:] != ref.shape[2:]:
            x = F.interpolate(x, size=ref.shape[2:], mode='bilinear', align_corners=False)
        return x

    def forward(self, x):
        x0_0 = self.conv0_0(x)
        x1_0 = self.conv1_0(self.pool(x0_0))
        x2_0 = self.conv2_0(self.pool(x1_0))
        x3_0 = self.conv3_0(self.pool(x2_0))
        x4_0 = self.conv4_0(self.pool(x3_0))

        x3_1 = self.conv3_1(torch.cat([x3_0, self._upsample_like(x4_0, x3_0)], dim=1))
        x2_1 = self.conv2_1(torch.cat([x2_0, self._upsample_like(x3_0, x2_0)], dim=1))
        x1_1 = self.conv1_1(torch.cat([x1_0, self._upsample_like(x2_0, x1_0)], dim=1))
        x0_1 = self.conv0_1(torch.cat([x0_0, self._upsample_like(x1_0, x0_0)], dim=1))

        x2_2 = self.conv2_2(torch.cat([
            x2_0,
            x2_1,
            self._upsample_like(x3_1, x2_0)
        ], dim=1))

        x1_2 = self.conv1_2(torch.cat([
            x1_0,
            x1_1,
            self._upsample_like(x2_1, x1_0)
        ], dim=1))

        x0_2 = self.conv0_2(torch.cat([
            x0_0,
            x0_1,
            self._upsample_like(x1_1, x0_0)
        ], dim=1))

        x1_3 = self.conv1_3(torch.cat([
            x1_0,
            x1_1,
            x1_2,
            self._upsample_like(x2_2, x1_0)
        ], dim=1))

        x0_3 = self.conv0_3(torch.cat([
            x0_0,
            x0_1,
            x0_2,
            self._upsample_like(x1_2, x0_0)
        ], dim=1))

        x0_4 = self.conv0_4(torch.cat([
            x0_0,
            x0_1,
            x0_2,
            x0_3,
            self._upsample_like(x1_3, x0_0)
        ], dim=1))

        if self.deep_supervision:
            out1 = self.final1(x0_1)
            out2 = self.final2(x0_2)
            out3 = self.final3(x0_3)
            out4 = self.final4(x0_4)
            return [out1, out2, out3, out4]

        return self.final_conv(x0_4)


# =============================================================================
# TRAINING & VALIDATION LOOPS
# =============================================================================
def train_one_epoch(model, dataset, optimizer, criterion, device, epoch, writer, fold, logger):
    model.train()
    running_loss, running_dice, batch_count = 0.0, 0.0, 0

    use_amp = device.type == 'cuda'
    scaler = GradScaler('cuda', enabled=use_amp)

    if torch.cuda.is_available():
        device_idx = get_cuda_device_index(device)
        if device_idx is not None:
            torch.cuda.reset_peak_memory_stats(device_idx)

    pbar = tqdm(dataset, desc=f'Fold {fold} | Epoch {epoch} | Train', total=len(dataset))

    mem_n = getattr(Config, 'MEM_CHECK_EVERY_N_BATCHES', 0)

    for batch_idx, (images, masks, _) in enumerate(pbar):
        try:
            if mem_n and batch_idx % mem_n == 0:
                check_memory_limit(
                    device=device,
                    max_reserved_frac=Config.MAX_RESERVED_FRAC_BEFORE_BATCH,
                    min_free_mb=Config.MIN_FREE_MB_BEFORE_BATCH,
                )

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(device_type='cuda', enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if mem_n and batch_idx % mem_n == 0:
                check_memory_limit(
                    device=device,
                    max_reserved_frac=Config.MAX_RESERVED_FRAC_AFTER_BACKWARD,
                    min_free_mb=Config.MIN_FREE_MB_AFTER_BACKWARD,
                )

            with torch.no_grad():
                dice_scores = calculate_dice_score(
                    outputs.detach(),
                    masks,
                    num_classes=Config.NUM_CLASSES,
                    exclude_class=Config.BACKGROUND_CLASS_INDEX,
                )
                mean_dice = float(np.nanmean(dice_scores))

            running_loss += loss.item()
            running_dice += mean_dice
            batch_count += 1

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'dice': f'{mean_dice:.4f}'
            })

            if batch_idx % Config.LOG_INTERVAL == 0:
                step = epoch * len(dataset) + batch_idx
                writer.add_scalar(f'Fold_{fold}/train/loss', loss.item(), step)
                writer.add_scalar(f'Fold_{fold}/train/dice', mean_dice, step)
                log_gpu_mem(
                    logger,
                    prefix=f'[Fold {fold}][Epoch {epoch}][Batch {batch_idx}]',
                    device=device
                )

        except MemoryLimitExceeded as e:
            logger.error(f"⛔ Early stop due to memory limit at epoch={epoch}, batch={batch_idx}: {e}")
            log_gpu_mem(logger, prefix='[MEMORY LIMIT HIT]', device=device)
            cleanup_cuda_memory(locals(), device=device)
            raise

        except RuntimeError as e:
            if is_cuda_oom(e):
                logger.error(f"💥 CUDA OOM at epoch={epoch}, batch={batch_idx}: {e}")
                log_gpu_mem(logger, prefix='[CUDA OOM BEFORE CLEANUP]', device=device)
                cleanup_cuda_memory(locals(), device=device)
                log_gpu_mem(logger, prefix='[CUDA OOM AFTER CLEANUP]', device=device)
                raise MemoryLimitExceeded("CUDA OOM caught and converted to controlled stop") from e
            raise

    if batch_count == 0:
        raise RuntimeError("Ни один train batch не был успешно обработан.")

    log_gpu_mem(logger, prefix=f'[Fold {fold}][Epoch {epoch}] TRAIN END', device=device)
    return running_loss / batch_count, running_dice / batch_count


@torch.no_grad()
def validate(model, dataset, criterion, device, epoch, writer, fold, logger):
    model.eval()
    running_loss, all_dice_scores, batch_count = 0.0, [], 0

    use_amp = device.type == 'cuda'

    if torch.cuda.is_available():
        device_idx = get_cuda_device_index(device)
        if device_idx is not None:
            torch.cuda.reset_peak_memory_stats(device_idx)

    pbar = tqdm(dataset, desc=f'Fold {fold} | Epoch {epoch} | Val', total=len(dataset))

    mem_n = getattr(Config, 'MEM_CHECK_EVERY_N_BATCHES', 0)

    for batch_idx, (images, masks, _) in enumerate(pbar):
        try:
            if mem_n and batch_idx % mem_n == 0:
                check_memory_limit(
                    device=device,
                    max_reserved_frac=Config.MAX_RESERVED_FRAC_BEFORE_BATCH,
                    min_free_mb=Config.MIN_FREE_MB_BEFORE_BATCH,
                )

            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with autocast(device_type='cuda', enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, masks)

            running_loss += loss.item()
            all_dice_scores.append(
                calculate_dice_score(
                    outputs.detach(),
                    masks,
                    num_classes=Config.NUM_CLASSES,
                    exclude_class=Config.BACKGROUND_CLASS_INDEX,
                )
            )
            batch_count += 1

            if batch_idx % Config.LOG_INTERVAL == 0:
                log_gpu_mem(
                    logger,
                    prefix=f'[Fold {fold}][Epoch {epoch}][Val batch {batch_idx}]',
                    device=device
                )

        except MemoryLimitExceeded as e:
            logger.error(f"⛔ Validation stop due to memory limit at epoch={epoch}, batch={batch_idx}: {e}")
            log_gpu_mem(logger, prefix='[VAL MEMORY LIMIT HIT]', device=device)
            cleanup_cuda_memory(locals(), device=device)
            raise

        except RuntimeError as e:
            if is_cuda_oom(e):
                logger.error(f"💥 CUDA OOM during validation at epoch={epoch}, batch={batch_idx}: {e}")
                log_gpu_mem(logger, prefix='[VAL CUDA OOM BEFORE CLEANUP]', device=device)
                cleanup_cuda_memory(locals(), device=device)
                log_gpu_mem(logger, prefix='[VAL CUDA OOM AFTER CLEANUP]', device=device)
                raise MemoryLimitExceeded("CUDA OOM during validation") from e
            raise

    if batch_count == 0:
        raise RuntimeError("Ни один validation batch не был успешно обработан.")

    epoch_loss = running_loss / batch_count
    mean_dice_per_class = np.nanmean(all_dice_scores, axis=0)
    mean_dice = float(np.nanmean(mean_dice_per_class))

    writer.add_scalar(f'Fold_{fold}/val/loss', epoch_loss, epoch)
    writer.add_scalar(f'Fold_{fold}/val/dice', mean_dice, epoch)

    for cls_idx, dice in enumerate(mean_dice_per_class):
        if np.isfinite(dice):
            writer.add_scalar(f'Fold_{fold}/val/dice_class_{cls_idx}', float(dice), epoch)

    log_gpu_mem(logger, prefix=f'[Fold {fold}][Epoch {epoch}] VAL END', device=device)
    return epoch_loss, mean_dice, mean_dice_per_class


def train_fold(fold, train_df, val_df, config, main_logger):
    fold_logger = setup_logger(
        name=f'Fold_{fold}',
        log_file=config.LOG_DIR / f'train_fold_{fold}.log'
    )

    fold_logger.info(f"\n{'='*50}\n🎯 Начало обучения Fold {fold}\n{'='*50}")
    fold_logger.info(f"📊 Train samples: {len(train_df)}, Val samples: {len(val_df)}")

    writer = SummaryWriter(log_dir=str(config.LOG_DIR / f'tensorboard/fold_{fold}'))
    user_config_path = create_user_config_for_fold(
        fold,
        train_df,
        val_df,
        config.LOG_DIR / f'user_config_fold_{fold}.yml',
        config
    )

    train_cache_dir = None
    val_cache_dir = None
    if config.PRECACHE_PATCHES:
        fold_cache_root = config.PATCH_CACHE_ROOT / config.EXP_NAME / f'fold_{fold}'
        train_cache_dir = cache_patches_to_disk(
            mode='training',
            user_config_path=user_config_path,
            number_of_batches=config.TRAIN_BATCHES,
            cpus=config.NUM_WORKERS,
            cache_dir=fold_cache_root / 'train',
            logger=fold_logger,
            reuse_existing=config.REUSE_EXISTING_PATCH_CACHE
        )
        val_cache_dir = cache_patches_to_disk(
            mode='validation',
            user_config_path=user_config_path,
            number_of_batches=config.VAL_BATCHES,
            cpus=config.NUM_WORKERS,
            cache_dir=fold_cache_root / 'val',
            logger=fold_logger,
            reuse_existing=config.REUSE_EXISTING_PATCH_CACHE
        )

    train_dataset = WholeslideDataset(
        mode='training',
        user_config_path=user_config_path,
        number_of_batches=config.TRAIN_BATCHES,
        cpus=config.NUM_WORKERS,
        cached_batches_dir=train_cache_dir
    )

    val_dataset = WholeslideDataset(
        mode='validation',
        user_config_path=user_config_path,
        number_of_batches=config.VAL_BATCHES,
        cpus=config.NUM_WORKERS,
        cached_batches_dir=val_cache_dir
    )

    model = UNet(
        in_channels=config.INPUT_CHANNELS,
        num_classes=config.NUM_CLASSES,
        features=(64, 128, 256),
    ).to(config.DEVICE)

    model_memory_report(model, logger=fold_logger)

    optimizer = Adam(model.parameters(), lr=config.LEARNING_RATE)

    class_weights = calculate_class_weights_from_annotations(
        df=train_df,
        base_dir=Config.BASE_DIR,
        num_classes=Config.NUM_CLASSES,
        n_samples=min(30, len(train_df))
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

    fold_logger.info(f"⚖️ Class weights: {class_weights.tolist()}")
    log_gpu_mem(fold_logger, prefix='[FOLD INIT]', device=config.DEVICE)

    best_val_dice = 0.0
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_dice': [],
        'val_dice': [],
        'val_dice_per_class': []
    }

    try:
        for epoch in range(config.EPOCHS):
            start_time = time.time()

            train_loss, train_dice = train_one_epoch(
                model=model,
                dataset=train_dataset,
                optimizer=optimizer,
                criterion=criterion,
                device=config.DEVICE,
                epoch=epoch,
                writer=writer,
                fold=fold,
                logger=fold_logger
            )

            val_loss, val_dice, val_dice_per_class = validate(
                model=model,
                dataset=val_dataset,
                criterion=criterion,
                device=config.DEVICE,
                epoch=epoch,
                writer=writer,
                fold=fold,
                logger=fold_logger
            )

            history['train_loss'].append(train_loss)
            history['val_loss'].append(val_loss)
            history['train_dice'].append(train_dice)
            history['val_dice'].append(val_dice)
            history['val_dice_per_class'].append([
                None if not np.isfinite(v) else float(v)
                for v in np.asarray(val_dice_per_class, dtype=float)
            ])

            fold_logger.info(
                f"Epoch {epoch+1}/{config.EPOCHS} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Train Dice: {train_dice:.4f} | "
                f"Val Dice: {val_dice:.4f} | "
                f"Time: {time.time()-start_time:.1f}s"
            )

            if val_dice > best_val_dice:
                best_val_dice = val_dice
                torch.save(
                    {
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'val_dice': val_dice,
                        'val_loss': val_loss,
                    },
                    config.CHECKPOINT_DIR / f'best_model_fold_{fold}.pth'
                )
                fold_logger.info(f"💾 Saved best model (Dice: {val_dice:.4f})")

        with open(config.LOG_DIR / f'history_fold_{fold}.json', 'w') as f:
            json.dump(history, f, indent=2)

        fold_logger.info(f"✅ Fold {fold} завершён | Best Val Dice: {best_val_dice:.4f}")

    except MemoryLimitExceeded as e:
        fold_logger.error(f"⛔ Fold {fold} stopped safely due to memory limit: {e}")

        emergency_path = config.CHECKPOINT_DIR / f'emergency_stop_fold_{fold}.pth'
        torch.save(
            {
                'fold': fold,
                'best_val_dice': best_val_dice,
                'history': history,
                'reason': str(e),
            },
            emergency_path
        )
        fold_logger.info(f"📝 Emergency checkpoint saved to: {emergency_path}")

        raise

    finally:
        writer.close()
        train_dataset.close()
        val_dataset.close()
        cleanup_cuda_memory(device=config.DEVICE)
        del model, optimizer, criterion, class_weights, train_dataset, val_dataset
        cleanup_cuda_memory(device=config.DEVICE)

    return history, best_val_dice


# =============================================================================
# MAIN
# =============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description="U-Net 5-Fold CV Training")
    parser.add_argument('--device', type=str, default=None, help='Device (cuda:0, cpu)')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size')
    parser.add_argument('--num-workers', type=int, default=None, help='DataLoader workers')
    parser.add_argument('--exp-name', type=str, default=None, help='Experiment name')
    parser.add_argument(
        '--wsd-repo-path',
        type=str,
        required=True,
        help='Путь к клонированному репозиторию wholeslidedata'
    )
    return parser.parse_args()


if __name__ == '__main__':
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

    args = parse_args()

    setup_wsd_import(args.wsd_repo_path)
    from wholeslidedata.iterators import create_batch_iterator  # noqa: F401

    Config.update(args)

    if Config.DEVICE.type == 'cuda':
        _dev_idx = get_cuda_device_index(Config.DEVICE)
        if _dev_idx is not None:
            torch.cuda.set_device(_dev_idx)

    set_seed(Config.SEED, device=Config.DEVICE)

    if Config.DEVICE.type == 'cuda':
        cleanup_cuda_memory(device=Config.DEVICE)

    Config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    Config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    main_logger = setup_logger(log_file=Config.LOG_DIR / 'train.log')

    try:
        main_logger.info(f"🔥 PyTorch {torch.__version__} | Device: {Config.DEVICE}")

        if torch.cuda.is_available():
            dev_idx = get_cuda_device_index(Config.DEVICE)
            main_logger.info(f"🖥️ CUDA current device: {dev_idx}")
            main_logger.info(f"🖥️ CUDA device name: {torch.cuda.get_device_name(dev_idx)}")

        main_logger.info(f"🚀 Запуск обучения {Config.EXP_NAME}")
        main_logger.info(f"📦 wholeslidedata загружен из: {Config.WSD_REPO_PATH}")

        valid_df = load_and_validate_data(Config)
        main_logger.info(f"✅ Найдено {len(valid_df)} валидных пар")

        all_fold_histories, all_fold_scores = [], []

        for fold in range(Config.NUM_FOLDS):
            train_df = valid_df[valid_df['fold'] != fold].reset_index(drop=True)
            val_df = valid_df[valid_df['fold'] == fold].reset_index(drop=True)

            history, best_dice = train_fold(fold, train_df, val_df, Config, main_logger)
            all_fold_histories.append(history)
            all_fold_scores.append(best_dice)

            main_logger.info(f"\n📈 Fold {fold} Best Dice: {best_dice:.4f}")

        if all_fold_scores:
            main_logger.info(
                f"🏁 CV finished | Mean best Dice: {np.mean(all_fold_scores):.4f} | "
                f"Std: {np.std(all_fold_scores):.4f}"
            )

        main_logger.info("✅ Training finished successfully")
        sys.exit(0)

    except MemoryLimitExceeded as e:
        main_logger.error(f"⛔ Training stopped safely due to memory limit: {e}")
        cleanup_cuda_memory(device=Config.DEVICE)
        sys.exit(2)

    except Exception as e:
        main_logger.error(f"❌ Unexpected error: {e}")
        main_logger.error(traceback.format_exc())
        cleanup_cuda_memory(device=Config.DEVICE)
        sys.exit(1)