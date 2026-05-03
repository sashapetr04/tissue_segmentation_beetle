#!/usr/bin/env python3
"""
Convert cached WSI patch batches (.npz) to nnUNet v2 2D dataset format.

Input cache layout (produced by precache_patches.py):
  <patches_root>/fold_<k>/train/batch_*.npz
  <patches_root>/fold_<k>/val/batch_*.npz

Output layout:
  <nnunet_raw>/DatasetXXX_<name>/
    imagesTr/<case_id>_0000.png
    labelsTr/<case_id>.png
    dataset.json
  <nnunet_preprocessed>/DatasetXXX_<name>/splits_final.json
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_LABELS = {
    "background": 0,
    "other": 1,
    "non-invasive epithelium": 2,
    "invasive epithelium": 3,
    "necrosis": 4,
}


def _read_npz_batches(cache_dir: Path):
    batch_files = sorted(cache_dir.glob("batch_*.npz"))
    if not batch_files:
        raise RuntimeError(f"No cached batches found in: {cache_dir}")

    for batch_file in batch_files:
        with np.load(batch_file) as payload:
            x_batch = payload["x_batch"]  # expected uint8, NCHW
            y_batch = payload["y_batch"]  # expected uint8/uint16, NHW
        yield batch_file, x_batch, y_batch


def _save_rgb_png(path: Path, nchw_image: np.ndarray):
    if nchw_image.ndim != 3 or nchw_image.shape[0] != 3:
        raise ValueError(f"Expected image shape [3,H,W], got {tuple(nchw_image.shape)}")
    hwc_rgb = np.transpose(nchw_image, (1, 2, 0))
    hwc_bgr = cv2.cvtColor(hwc_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(path), hwc_bgr)
    if not ok:
        raise RuntimeError(f"Failed to write image: {path}")


def _save_mask_png(path: Path, mask: np.ndarray):
    if mask.ndim != 2:
        raise ValueError(f"Expected mask shape [H,W], got {tuple(mask.shape)}")
    if mask.dtype not in (np.uint8, np.uint16):
        mask = mask.astype(np.uint16 if int(mask.max()) > 255 else np.uint8)
    ok = cv2.imwrite(str(path), mask)
    if not ok:
        raise RuntimeError(f"Failed to write mask: {path}")


def _convert_subset(
    subset_name: str,
    source_dir: Path,
    images_tr_dir: Path,
    labels_tr_dir: Path,
    start_index: int,
    max_cases: int | None = None,
):
    case_ids = []
    case_index = start_index

    for batch_file, x_batch, y_batch in _read_npz_batches(source_dir):
        if x_batch.shape[0] != y_batch.shape[0]:
            raise ValueError(
                f"Batch size mismatch in {batch_file}: "
                f"x_batch={x_batch.shape[0]}, y_batch={y_batch.shape[0]}"
            )

        for sample_idx in range(x_batch.shape[0]):
            if max_cases is not None and len(case_ids) >= max_cases:
                return case_ids, case_index

            case_id = f"{subset_name}_{case_index:06d}"
            img_path = images_tr_dir / f"{case_id}_0000.png"
            lbl_path = labels_tr_dir / f"{case_id}.png"

            _save_rgb_png(img_path, x_batch[sample_idx])
            _save_mask_png(lbl_path, y_batch[sample_idx])

            case_ids.append(case_id)
            case_index += 1

    return case_ids, case_index


def _write_dataset_json(dataset_dir: Path, labels: dict[str, int], num_training: int):
    payload = {
        "channel_names": {
            "0": "R",
            "1": "G",
            "2": "B"
        },
        "labels": labels,
        "numTraining": num_training,
        "file_ending": ".png",
        "overwrite_image_reader_writer": "NaturalImage2DIO",
    }
    out_path = dataset_dir / "dataset.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_manual_split(preprocessed_dataset_dir: Path, train_case_ids: list[str], val_case_ids: list[str]):
    preprocessed_dataset_dir.mkdir(parents=True, exist_ok=True)
    split_payload = [{"train": train_case_ids, "val": val_case_ids}]
    split_path = preprocessed_dataset_dir / "splits_final.json"
    split_path.write_text(json.dumps(split_payload, indent=2), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare nnUNet-for-pathology dataset from cached patch batches"
    )
    parser.add_argument(
        "--patches-root",
        type=str,
        default="/srv/data1/data_repository/BEETLE-ds/data/patches",
        help="Root directory with fold_<k>/train|val/batch_*.npz",
    )
    parser.add_argument("--fold", type=int, required=True, help="Fold index to export")
    parser.add_argument(
        "--nnunet-raw",
        type=str,
        required=True,
        help="Path for nnUNet_raw directory",
    )
    parser.add_argument(
        "--nnunet-preprocessed",
        type=str,
        required=True,
        help="Path for nnUNet_preprocessed directory (for splits_final.json)",
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        default=501,
        help="nnUNet dataset id (three digits in folder name)",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="BEETLEPatches",
        help="Dataset name suffix in DatasetXXX_<name>",
    )
    parser.add_argument(
        "--max-train-cases",
        type=int,
        default=None,
        help="Optional limit for number of train cases (for quick smoke tests)",
    )
    parser.add_argument(
        "--max-val-cases",
        type=int,
        default=None,
        help="Optional limit for number of validation cases (for quick smoke tests)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    fold_root = Path(args.patches_root) / f"fold_{args.fold}"
    train_source = fold_root / "train"
    val_source = fold_root / "val"

    dataset_folder = f"Dataset{args.dataset_id:03d}_{args.dataset_name}"
    raw_dataset_dir = Path(args.nnunet_raw) / dataset_folder
    images_tr_dir = raw_dataset_dir / "imagesTr"
    labels_tr_dir = raw_dataset_dir / "labelsTr"

    images_tr_dir.mkdir(parents=True, exist_ok=True)
    labels_tr_dir.mkdir(parents=True, exist_ok=True)

    train_case_ids, next_idx = _convert_subset(
        subset_name="tr",
        source_dir=train_source,
        images_tr_dir=images_tr_dir,
        labels_tr_dir=labels_tr_dir,
        start_index=0,
        max_cases=args.max_train_cases,
    )
    val_case_ids, _ = _convert_subset(
        subset_name="va",
        source_dir=val_source,
        images_tr_dir=images_tr_dir,
        labels_tr_dir=labels_tr_dir,
        start_index=next_idx,
        max_cases=args.max_val_cases,
    )

    _write_dataset_json(
        dataset_dir=raw_dataset_dir,
        labels=DEFAULT_LABELS,
        num_training=len(train_case_ids) + len(val_case_ids),
    )

    preprocessed_dataset_dir = Path(args.nnunet_preprocessed) / dataset_folder
    _write_manual_split(
        preprocessed_dataset_dir=preprocessed_dataset_dir,
        train_case_ids=train_case_ids,
        val_case_ids=val_case_ids,
    )

    print(f"Dataset exported: {raw_dataset_dir}")
    print(
        f"Cases: train={len(train_case_ids)} val={len(val_case_ids)} "
        f"total={len(train_case_ids) + len(val_case_ids)}"
    )
    print(f"Manual split saved: {preprocessed_dataset_dir / 'splits_final.json'}")


if __name__ == "__main__":
    main()
