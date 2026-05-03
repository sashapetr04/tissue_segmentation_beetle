import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Multi-class Dice loss over softmax probabilities.

    exclude_class:
        Класс, который исключается из усреднения по каналам Dice.
        Для вашей задачи это фон (0).
    """

    def __init__(self, smooth: float = 1.0, num_classes: int = 5, exclude_class: int | None = None):
        super().__init__()
        self.smooth = smooth
        self.num_classes = num_classes
        self.exclude_class = exclude_class

        if self.exclude_class is not None and not (0 <= self.exclude_class < self.num_classes):
            raise ValueError(
                f"exclude_class={self.exclude_class} вне диапазона [0, {self.num_classes - 1}]"
            )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   [B, C, H, W] logits
            target: [B, H, W] class indices in [0, C-1]

        Returns:
            scalar loss
        """
        if pred.ndim != 4:
            raise ValueError(f"pred должен иметь форму [B, C, H, W], получено {tuple(pred.shape)}")
        if target.ndim != 3:
            raise ValueError(f"target должен иметь форму [B, H, W], получено {tuple(target.shape)}")
        if pred.shape[0] != target.shape[0] or pred.shape[2:] != target.shape[1:]:
            raise ValueError(
                f"Несовместимые формы pred={tuple(pred.shape)} и target={tuple(target.shape)}"
            )
        if pred.shape[1] != self.num_classes:
            raise ValueError(
                f"Количество каналов pred ({pred.shape[1]}) != num_classes ({self.num_classes})"
            )

        pred = F.softmax(pred, dim=1)
        target_onehot = F.one_hot(target, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        intersection = (pred * target_onehot).sum(dim=(2, 3))
        union = pred.sum(dim=(2, 3)) + target_onehot.sum(dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)

        loss_per_class = 1.0 - dice

        if self.exclude_class is not None:
            keep = [c for c in range(self.num_classes) if c != self.exclude_class]
            loss_per_class = loss_per_class[:, keep]

        return loss_per_class.mean()


class CombinedLoss(nn.Module):
    """
    Комбинация CrossEntropy + Dice.

    ce_ignore_index:
        Индекс класса, пиксели которого полностью игнорируются в CrossEntropy.
        Для вашей задачи это фон (0).

    dice_exclude_class:
        Класс, который исключается из усреднения Dice-loss.
        Для вашей задачи это тоже фон (0).
    """

    def __init__(
        self,
        ce_weight: float = 0.1,
        dice_weight: float = 0.9,
        num_classes: int = 5,
        class_weights: torch.Tensor | None = None,
        ce_ignore_index: int | None = None,
        dice_exclude_class: int | None = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()

        if ce_weight < 0 or dice_weight < 0:
            raise ValueError("ce_weight и dice_weight должны быть >= 0")
        if ce_weight == 0 and dice_weight == 0:
            raise ValueError("Хотя бы один из весов должен быть > 0")

        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

        ce_kwargs = {
            "label_smoothing": label_smoothing,
        }
        if ce_ignore_index is not None:
            ce_kwargs["ignore_index"] = ce_ignore_index

        if class_weights is not None:
            if not torch.is_tensor(class_weights):
                raise TypeError("class_weights должен быть torch.Tensor")
            self.ce = nn.CrossEntropyLoss(weight=class_weights, **ce_kwargs)
        else:
            self.ce = nn.CrossEntropyLoss(**ce_kwargs)

        self.dice = DiceLoss(
            smooth=1.0,
            num_classes=num_classes,
            exclude_class=dice_exclude_class,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(pred, target)
        dice_loss = self.dice(pred, target)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


@torch.no_grad()
def calculate_dice_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int = 5,
    smooth: float = 1.0,
    exclude_class: int | None = None,
) -> list[float]:
    """
    Per-class Dice по argmax prediction.

    Правила:
    - exclude_class -> возвращается math.nan
    - если класса нет и в prediction, и в target -> тоже math.nan
      (чтобы не завышать среднее)
    """
    if pred.ndim != 4:
        raise ValueError(f"pred должен иметь форму [B, C, H, W], получено {tuple(pred.shape)}")
    if target.ndim != 3:
        raise ValueError(f"target должен иметь форму [B, H, W], получено {tuple(target.shape)}")
    if pred.shape[0] != target.shape[0] or pred.shape[2:] != target.shape[1:]:
        raise ValueError(
            f"Несовместимые формы pred={tuple(pred.shape)} и target={tuple(target.shape)}"
        )
    if pred.shape[1] != num_classes:
        raise ValueError(
            f"Количество каналов pred ({pred.shape[1]}) != num_classes ({num_classes})"
        )

    if exclude_class is not None and not (0 <= exclude_class < num_classes):
        raise ValueError(f"exclude_class={exclude_class} вне диапазона [0, {num_classes - 1}]")

    pred_classes = torch.argmax(pred, dim=1)
    dice_scores: list[float] = []

    for cls in range(num_classes):
        if exclude_class is not None and cls == exclude_class:
            dice_scores.append(math.nan)
            continue

        pred_cls = pred_classes == cls
        target_cls = target == cls

        intersection = (pred_cls & target_cls).sum().float()
        union = pred_cls.sum().float() + target_cls.sum().float()

        if union.item() == 0:
            dice_scores.append(math.nan)
            continue

        dice = (2.0 * intersection + smooth) / (union + smooth)
        dice_scores.append(float(dice.item()))

    return dice_scores