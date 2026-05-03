# Tissue Segmentation (BEETLE)

Набор скриптов для подготовки патчей, обучения сегментации ткани и конвертации датасета в формат `nnUNet v2`.

## Что есть в проекте

- `precache_patches.py` и `precache_patches_smart_sampling.py` — подготовка/кеширование патчей.
- `train.py` и `train_all_in_one.py` — обучение U-Net пайплайнов.
- `prepare_nnunet_pathology_dataset.py` — экспорт подготовленных патчей в структуру `nnUNet`.
- `infer_unet_visualize.py`, `vis.py` — инференс и визуализация результатов.
- `NNUNET_PATHOLOGY_QUICKSTART.md` — быстрый старт по запуску `nnUNet`.

## Быстрый старт

1. Установите зависимости проекта (минимум: `torch`, `numpy`, `opencv-python`, `matplotlib`, `tqdm`, `Pillow`, `wholeslidedata`).
2. Подготовьте патчи одним из скриптов `precache_*`.
3. Обучите baseline через `train.py` или `train_all_in_one.py`.
4. Для `nnUNet` используйте `prepare_nnunet_pathology_dataset.py` и шаги из `NNUNET_PATHOLOGY_QUICKSTART.md`.

## Примечание по nnUNet

Если нужен прямой экспорт патчей для `nnUNet` в размере `512x512` без промежуточного `.npy`, настраивайте это в скрипте подготовки патчей и/или конвертации датасета.

