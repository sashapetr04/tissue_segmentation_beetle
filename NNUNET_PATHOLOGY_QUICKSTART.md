# nnUNet-for-pathology quickstart for BEETLE

Ниже минимальный путь, чтобы обучать сегментацию на ваших уже закэшированных патчах.

## 1) Установка nnUNet-for-pathology

Репозиторий `j-figue/nnUNet-for-pathology` в `master` сейчас является заглушкой на базе `nnUNet v2`,
поэтому используем стандартный workflow `nnUNet v2`.

```bash
git clone https://github.com/j-figue/nnUNet-for-pathology.git
cd nnUNet-for-pathology
pip install -e .
```

## 2) Подготовка переменных окружения nnUNet

```bash
export nnUNet_raw=/path/to/nnunet_raw
export nnUNet_preprocessed=/path/to/nnunet_preprocessed
export nnUNet_results=/path/to/nnunet_results
```

## 3) Конвертация вашего cache в формат nnUNet

Из папки с вашими скриптами (`tissue_segmentation`) запустите:

```bash
python prepare_nnunet_pathology_dataset.py \
  --patches-root /srv/data1/data_repository/BEETLE-ds/data/patches \
  --fold 0 \
  --nnunet-raw "$nnUNet_raw" \
  --nnunet-preprocessed "$nnUNet_preprocessed" \
  --dataset-id 501 \
  --dataset-name BEETLEPatches
```

Что делает скрипт:
- берет `fold_0/train` как train и `fold_0/val` как val;
- пишет `imagesTr/*.png`, `labelsTr/*.png`, `dataset.json`;
- создает `splits_final.json` с вашим фиксированным train/val split.

## 4) Планирование и препроцессинг

```bash
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
```

## 5) Обучение на вашем split

```bash
nnUNetv2_train 501 2d 0
```

`0` здесь это индекс split из `splits_final.json` (он один, и он соответствует вашему fold).

## 6) Инференс

Подготовьте `imagesTs` (имена как `<case_id>_0000.png`) и запустите:

```bash
nnUNetv2_predict \
  -i "$nnUNet_raw"/Dataset501_BEETLEPatches/imagesTs \
  -o /path/to/preds \
  -d 501 \
  -c 2d \
  -f 0
```
