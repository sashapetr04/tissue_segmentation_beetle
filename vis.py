#!/usr/bin/env python3
import json
from pathlib import Path

import cv2
import numpy as np


PALETTE = {
    0: (0, 0, 0),         # background
    1: (255, 0, 0),       # class 1
    2: (0, 255, 0),       # class 2
    3: (0, 0, 255),       # class 3
    4: (255, 255, 0),     # class 4
}


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for cls, color in PALETTE.items():
        out[mask == cls] = color
    return out


def overlay(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colored = colorize_mask(mask)
    return cv2.addWeighted(image_rgb, 1 - alpha, colored, alpha, 0)


def read_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path: Path) -> np.ndarray:
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(f"Cannot read mask: {path}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask


def add_title(img: np.ndarray, title: str) -> np.ndarray:
    out = img.copy()
    cv2.putText(
        out,
        title,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def make_panel(image_path: Path, gt_path: Path, pred_path: Path, out_path: Path):
    image = read_rgb(image_path)
    gt = read_mask(gt_path)
    pred = read_mask(pred_path)

    gt_overlay = overlay(image, gt)
    pred_overlay = overlay(image, pred)

    panels = [
        add_title(image, "image"),
        add_title(gt_overlay, "gt overlay"),
        add_title(pred_overlay, "pred overlay"),
    ]

    h = max(p.shape[0] for p in panels)
    padded = []
    for p in panels:
        if p.shape[0] != h:
            pad = h - p.shape[0]
            p = np.pad(p, ((0, pad), (0, 0), (0, 0)), mode="constant")
        padded.append(p)

    canvas = np.concatenate(padded, axis=1)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main():
    dataset_id = "Dataset2560_BEETLE_256"
    case_id = "va_016400"

    raw_dir = Path("/srv/data1/data_repository/BEETLE-ds/data/nnUNet_raw") / dataset_id / "imagesTr"
    pred_dir = Path("/srv/data1/data_repository/BEETLE-ds/data/nnUNet_results") / dataset_id / "nnUNetTrainer__nnUNetPlans__2d" / "fold_0" / "validation"
    gt_dir = Path("/srv/data1/data_repository/BEETLE-ds/data/nnUNet_preprocessed") / dataset_id / "gt_segmentations"

    image_path = raw_dir / f"{case_id}_0000.png"
    gt_path = gt_dir / f"{case_id}.png"
    pred_path = pred_dir / f"{case_id}.png"

    out_dir = Path("viz")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"{case_id}_panel.png"

    make_panel(image_path, gt_path, pred_path, out_path)
    print(f"Saved: {out_path.resolve()}")


if __name__ == "__main__":
    main()