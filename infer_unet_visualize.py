#!/usr/bin/env python3
"""
Inference + visualization for trained UNet checkpoint.

Пример запуска:
python infer_unet_visualize.py \
    --wsd-repo-path /home/a.petrova/beetle/test/pathology-whole-slide-data/wholeslidedata \
    --checkpoint /home/a.petrova/beetle/test/checkpoints/unet_experiment/best_model_fold_0.pth \
    --fold 0 \
    --num-samples 6 \
    --device cpu \
    --out-dir /home/a.petrova/beetle/test/inference_vis/fold_0
"""

import sys
import argparse
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    BASE_DIR = Path('/srv/data1/data_repository/BEETLE-ds/data')
    CSV_PATH = Path('/srv/data1/data_repository/BEETLE-ds/data_overview.csv')

    INPUT_CHANNELS = 3
    NUM_CLASSES = 5
    IMG_SIZE = 256
    NUM_WORKERS = 4

    DEVICE = torch.device('cpu')


def setup_wsd_import(repo_path: str):
    wsd_path = Path(repo_path).resolve()
    if not wsd_path.exists():
        raise FileNotFoundError(f"Репозиторий wholeslidedata не найден: {wsd_path}")
    sys.path.insert(0, str(wsd_path))
    print(f"✅ wholeslidedata импортируется из: {wsd_path}")


def load_and_validate_data():
    df = pd.read_csv(Config.CSV_PATH)
    df = df.dropna(subset=['wsi_path', 'annotation_xml_path']).reset_index(drop=True)

    df['wsi_exists'] = df['wsi_path'].apply(lambda x: (Config.BASE_DIR / x).exists())
    df['xml_exists'] = df['annotation_xml_path'].apply(lambda x: (Config.BASE_DIR / x).exists())

    valid_df = df[(df['wsi_exists']) & (df['xml_exists'])].reset_index(drop=True)
    valid_df['fold'] = valid_df['validation_fold'].apply(lambda x: int(str(x).split('fold')[1]))
    return valid_df


def create_user_config_for_fold(fold, train_df, val_df, config_path):
    train_pairs = [
        {
            'wsi': {'path': str(Config.BASE_DIR / row['wsi_path'])},
            'wsa': {'path': str(Config.BASE_DIR / row['annotation_xml_path'])},
        }
        for _, row in train_df.iterrows()
    ]

    val_pairs = [
        {
            'wsi': {'path': str(Config.BASE_DIR / row['wsi_path'])},
            'wsa': {'path': str(Config.BASE_DIR / row['annotation_xml_path'])},
        }
        for _, row in val_df.iterrows()
    ]

    yaml_config = {
        'wholeslidedata': {
            'default': {
                'yaml_source': {
                    'training': train_pairs,
                    'validation': val_pairs,
                },
                'labels': {
                    'other': 1,
                    'non-invasive epithelium': 2,
                    'invasive epithelium': 3,
                    'necrosis': 4,
                },
                'batch_shape': {
                    'shape': [Config.IMG_SIZE, Config.IMG_SIZE, 3],
                    'batch_size': 1,
                    'spacing': 0.5,
                },
                'image_backend': 'tiffslide',
                'label_sampler_name': 'BalancedLabelSampler',
                'annotation_sampler_name': 'BalancedAnnotationSampler',
            }
        }
    }

    with open(config_path, 'w') as f:
        yaml.dump(yaml_config, f, default_flow_style=False)

    return config_path


class WholeslideDataset:
    def __init__(self, mode, user_config_path, number_of_batches=20, cpus=4):
        self.mode = mode
        self.user_config_path = user_config_path
        self.number_of_batches = number_of_batches
        self.cpus = cpus

    def __iter__(self):
        from wholeslidedata.iterators import create_batch_iterator

        iterator = create_batch_iterator(
            mode=self.mode,
            user_config=str(self.user_config_path),
            number_of_batches=self.number_of_batches,
            cpus=self.cpus
        )

        for x_batch, y_batch, batch_info in iterator:
            if x_batch.shape[-1] == 3:
                x_batch = x_batch[:, :, :, ::-1].copy()

            if x_batch.max() > 1.0:
                x_batch = x_batch / 255.0

            x_batch = torch.from_numpy(x_batch).float().permute(0, 3, 1, 2)

            if y_batch.ndim == 4 and y_batch.shape[-1] > 1:
                y_batch = np.argmax(y_batch, axis=-1)

            y_batch = torch.from_numpy(y_batch).long()

            yield x_batch, y_batch, batch_info

    def __len__(self):
        return self.number_of_batches


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if mid_channels is None:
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
    """Классическая U-Net"""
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
            self.ups.append(
                nn.ConvTranspose2d(feature * 2, feature, kernel_size=2, stride=2)
            )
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


CLASS_COLORS = np.array([
    [0.0, 0.0, 0.0],
    [0.7, 0.7, 0.7],
    [0.2, 0.8, 0.2],
    [0.9, 0.2, 0.2],
    [1.0, 0.85, 0.1],
], dtype=np.float32)


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    return CLASS_COLORS[mask.astype(np.int64)]


def overlay_mask(image: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    return np.clip((1 - alpha) * image + alpha * mask_rgb, 0, 1)


def save_visualization(image, gt_mask, pred_mask, out_path: Path, title: str = ""):
    image = np.clip(image, 0, 1)
    gt_rgb = colorize_mask(gt_mask)
    pred_rgb = colorize_mask(pred_mask)

    gt_overlay = overlay_mask(image, gt_rgb, alpha=0.4)
    pred_overlay = overlay_mask(image, pred_rgb, alpha=0.4)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    axes[0, 0].imshow(image)
    axes[0, 0].set_title("Image")
    axes[0, 0].axis("off")

    axes[0, 1].imshow(gt_rgb)
    axes[0, 1].set_title("GT mask")
    axes[0, 1].axis("off")

    axes[0, 2].imshow(pred_rgb)
    axes[0, 2].set_title("Pred mask")
    axes[0, 2].axis("off")

    axes[1, 0].imshow(gt_overlay)
    axes[1, 0].set_title("GT overlay")
    axes[1, 0].axis("off")

    axes[1, 1].imshow(pred_overlay)
    axes[1, 1].set_title("Pred overlay")
    axes[1, 1].axis("off")

    diff = (gt_mask != pred_mask).astype(np.float32)
    axes[1, 2].imshow(diff, cmap="gray")
    axes[1, 2].set_title("Error map")
    axes[1, 2].axis("off")

    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def load_checkpoint(model, checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    return model


@torch.no_grad()
def run_inference_and_save(model, dataset, out_dir: Path, device: torch.device, num_samples: int):
    model.eval()
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    for images, masks, batch_info in dataset:
        images = images.to(device)
        logits = model(images)
        preds = torch.argmax(logits, dim=1)

        image_np = images[0].cpu().permute(1, 2, 0).numpy()
        gt_np = masks[0].numpy()
        pred_np = preds[0].cpu().numpy()

        save_path = out_dir / f"sample_{saved:03d}.png"
        save_visualization(
            image=image_np,
            gt_mask=gt_np,
            pred_mask=pred_np,
            out_path=save_path,
            title=f"sample_{saved} | batch_info={batch_info}"
        )
        print(f"💾 Saved: {save_path}")

        saved += 1
        if saved >= num_samples:
            break

    print(f"✅ Done. Saved {saved} visualizations to: {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser(description="UNet inference + visualization")
    parser.add_argument('--wsd-repo-path', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--num-samples', type=int, default=6)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--features', type=int, nargs='+', default=[64, 128, 256, 512])
    return parser.parse_args()


def main():
    args = parse_args()
    Config.DEVICE = torch.device(args.device)
    Config.NUM_WORKERS = args.num_workers

    setup_wsd_import(args.wsd_repo_path)
    from wholeslidedata.iterators import create_batch_iterator  # noqa: F401

    valid_df = load_and_validate_data()
    fold = args.fold

    train_df = valid_df[valid_df['fold'] != fold].reset_index(drop=True)
    val_df = valid_df[valid_df['fold'] == fold].reset_index(drop=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    user_config_path = out_dir / f"user_config_fold_{fold}.yml"
    create_user_config_for_fold(fold, train_df, val_df, user_config_path)

    dataset = WholeslideDataset(
        mode='validation',
        user_config_path=user_config_path,
        number_of_batches=max(args.num_samples * 2, 10),
        cpus=Config.NUM_WORKERS,
    )

    model = UNet(
        in_channels=Config.INPUT_CHANNELS,
        num_classes=Config.NUM_CLASSES,
        features=tuple(args.features),
    ).to(Config.DEVICE)

    load_checkpoint(model, Path(args.checkpoint), Config.DEVICE)
    print(f"✅ Loaded UNet checkpoint: {args.checkpoint}")

    run_inference_and_save(
        model=model,
        dataset=dataset,
        out_dir=out_dir,
        device=Config.DEVICE,
        num_samples=args.num_samples,
    )


if __name__ == '__main__':
    main()