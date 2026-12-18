"""Loss functions for controlled surgical segmentation ablation.

Supports:
1. ce                  - Standard unweighted Cross-Entropy (Phase 1 baseline)
2. dice_focal          - Multi-class Soft Dice + Focal Loss for severe class imbalance
3. dice_focal_boundary - Adds morphological boundary-weighted loss for crisp organ/tool edges
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiClassSoftDiceLoss(nn.Module):
    """Macro Soft Dice Loss computed over classes present in the target batch."""

    def __init__(
        self,
        num_classes: int = 13,
        smooth: float = 1.0,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Compute in float32 for numerical stability under AMP
        probs = F.softmax(logits.float(), dim=1)
        targets_oh = F.one_hot(targets.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_oh, dim=dims)
        cardinality = torch.sum(probs + targets_oh, dim=dims)
        gt_present = torch.sum(targets_oh, dim=dims) > 0

        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        loss_per_class = 1.0 - dice

        if self.class_weights is not None:
            weights = self.class_weights[gt_present]
            return torch.sum(loss_per_class[gt_present] * weights) / (weights.sum() + 1e-6)
        return loss_per_class[gt_present].mean()


class MultiClassFocalLoss(nn.Module):
    """Multi-class Focal Loss focusing optimization on hard / rare surgical pixels."""

    def __init__(
        self,
        gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.gamma = gamma
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_l = targets.long()
        ce = F.cross_entropy(logits_f, targets_l, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1.0 - pt) ** self.gamma) * ce

        if self.class_weights is not None:
            w = self.class_weights[targets_l]
            focal = focal * w
        return focal.mean()


class MorphologicalBoundaryLoss(nn.Module):
    """Pure boundary-localized cross-entropy emphasizing organ and instrument edges.

    Extracts multi-class semantic boundaries directly on GPU via morphological gradient
    (max_pool dilation != min_pool erosion) and computes Cross-Entropy strictly over the
    transition band, normalized by the number of boundary pixels so interior pixels never
    dilute boundary gradients.
    """

    def __init__(
        self,
        kernel_size: int = 5,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd"
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    @torch.no_grad()
    def extract_boundary_mask(self, targets: torch.Tensor) -> torch.Tensor:
        """Return float32 binary mask [B, H, W] where 1.0 indicates a class transition pixel."""
        t = targets.float().unsqueeze(1)
        dilated = F.max_pool2d(t, kernel_size=self.kernel_size, stride=1, padding=self.pad)
        eroded = -F.max_pool2d(-t, kernel_size=self.kernel_size, stride=1, padding=self.pad)
        boundary = (dilated != eroded).squeeze(1).float()
        return boundary

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        boundary = self.extract_boundary_mask(targets)
        targets_l = targets.long()
        pixel_ce = F.cross_entropy(logits.float(), targets_l, reduction="none")
        if self.class_weights is not None:
            pixel_ce = pixel_ce * self.class_weights[targets_l]
        denom = boundary.sum().clamp_min(1.0)
        return (pixel_ce * boundary).sum() / denom


class CompositeSurgicalLoss(nn.Module):
    """Modular composite loss supporting clean 3-way ablation."""

    def __init__(
        self,
        num_classes: int = 13,
        use_dice: bool = True,
        use_focal: bool = True,
        use_boundary: bool = False,
        dice_weight: float = 1.0,
        focal_weight: float = 2.0,
        boundary_weight: float = 0.35,
        focal_gamma: float = 2.0,
        boundary_kernel: int = 5,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight if use_dice else 0.0
        self.focal_weight = focal_weight if use_focal else 0.0
        self.boundary_weight = boundary_weight if use_boundary else 0.0

        self.dice_loss = MultiClassSoftDiceLoss(num_classes=num_classes, class_weights=class_weights) if use_dice else None
        self.focal_loss = MultiClassFocalLoss(gamma=focal_gamma, class_weights=class_weights) if use_focal else None
        self.boundary_loss = (
            MorphologicalBoundaryLoss(kernel_size=boundary_kernel, class_weights=class_weights)
            if use_boundary
            else None
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        total = logits.new_tensor(0.0, dtype=torch.float32)
        if self.dice_loss is not None:
            total = total + self.dice_weight * self.dice_loss(logits, targets)
        if self.focal_loss is not None:
            total = total + self.focal_weight * self.focal_loss(logits, targets)
        if self.boundary_loss is not None:
            total = total + self.boundary_weight * self.boundary_loss(logits, targets)
        return total


def build_loss(
    loss_name: str,
    num_classes: int = 13,
    class_weights: Optional[torch.Tensor] = None,
) -> nn.Module:
    """Factory returning one of the 3 controlled ablation loss functions.

    Design note: Soft Dice is inherently area-normalized (scale-invariant across class
    sizes), so applying heavy inverse-frequency weights on top of Soft Dice double-weights
    rare classes and destabilizes generalization across unseen surgical videos.
    We therefore keep Soft Dice unweighted and pair it with calibrated Focal (gamma=1.5),
    then add unweighted Morphological Boundary CE strictly on the 5px transition band.
    """
    key = loss_name.strip().lower()
    if key == "ce":
        return nn.CrossEntropyLoss()
    if key == "dice_focal":
        return CompositeSurgicalLoss(
            num_classes=num_classes,
            use_dice=True,
            use_focal=True,
            use_boundary=False,
            dice_weight=0.5,
            focal_weight=0.5,
            focal_gamma=1.5,
            class_weights=None,
        )
    if key == "dice_focal_boundary":
        return CompositeSurgicalLoss(
            num_classes=num_classes,
            use_dice=True,
            use_focal=True,
            use_boundary=True,
            dice_weight=0.5,
            focal_weight=0.5,
            boundary_weight=0.25,
            focal_gamma=1.5,
            boundary_kernel=5,
            class_weights=None,
        )
    raise ValueError(f"Unsupported loss '{loss_name}'. Choose from: ce, dice_focal, dice_focal_boundary.")
