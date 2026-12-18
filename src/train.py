"""Single-GPU AMP training, evaluation, and worst-case error inspection for CholecSeg8k."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import (
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INSTRUMENT_CLASS_IDS,
    NUM_CLASSES,
    CholecSeg8kDataset,
    colorize_mask,
    overlay_mask,
)
from losses import build_loss


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def build_model(
    arch: str = "unetplusplus",
    encoder: str = "resnet34",
    encoder_weights: str | None = "imagenet",
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    arch_l = arch.lower()
    if arch_l == "unetplusplus":
        return smp.UnetPlusPlus(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
        )
    if arch_l == "segformer":
        return smp.Segformer(
            encoder_name=encoder,
            encoder_weights=encoder_weights,
            in_channels=3,
            classes=num_classes,
        )
    raise ValueError(f"Unsupported architecture '{arch}'.")


def compute_boundary_f1_single(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tolerance_px: int = 2,
) -> Tuple[int, int, int, int]:
    """Compute boundary precision/recall match counts across all semantic class transitions.

    Uses morphological gradient (dilate != erode) to extract semantic boundary pixels
    and a tolerance disk of radius `tolerance_px` (standard Berkeley/DAVIS boundary F1).
    """
    k3 = np.ones((3, 3), dtype=np.uint8)
    gt_u8 = gt_mask.astype(np.uint8)
    pr_u8 = pred_mask.astype(np.uint8)

    gt_b = cv2.dilate(gt_u8, k3) != cv2.erode(gt_u8, k3)
    pr_b = cv2.dilate(pr_u8, k3) != cv2.erode(pr_u8, k3)

    gt_count = int(gt_b.sum())
    pr_count = int(pr_b.sum())
    if gt_count == 0 and pr_count == 0:
        return 0, 0, 0, 0

    tk = 2 * tolerance_px + 1
    tol_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tk, tk))
    gt_dil = cv2.dilate(gt_b.astype(np.uint8), tol_kernel) > 0
    pr_dil = cv2.dilate(pr_b.astype(np.uint8), tol_kernel) > 0

    pr_matched = int((pr_b & gt_dil).sum())
    gt_matched = int((gt_b & pr_dil).sum())
    return pr_matched, pr_count, gt_matched, gt_count


def update_confusion_matrix(
    cm: np.ndarray,
    preds: np.ndarray,
    targets: np.ndarray,
    num_classes: int = NUM_CLASSES,
) -> None:
    """Fast vectorized confusion matrix update (rows=GT, cols=Pred)."""
    valid = (targets >= 0) & (targets < num_classes)
    idx = targets[valid].astype(np.int64) * num_classes + preds[valid].astype(np.int64)
    cm += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def summarize_metrics(
    cm: np.ndarray,
    bf1_counts: Tuple[int, int, int, int],
) -> Dict[str, object]:
    """Compute exact dataset-level IoU, Dice, Instrument Dice, and Boundary F1."""
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    gt_pixels = cm.sum(axis=1).astype(np.int64)

    per_class_iou: Dict[int, float | None] = {}
    per_class_dice: Dict[int, float | None] = {}

    present_ious: List[float] = []
    present_dices: List[float] = []
    fg_dices: List[float] = []
    inst_dices: List[float] = []

    for c in range(NUM_CLASSES):
        if gt_pixels[c] == 0:
            per_class_iou[c] = None
            per_class_dice[c] = None
            continue
        denom_iou = tp[c] + fp[c] + fn[c]
        denom_dice = 2.0 * tp[c] + fp[c] + fn[c]
        iou = float(tp[c] / denom_iou) if denom_iou > 0 else 0.0
        dice = float(2.0 * tp[c] / denom_dice) if denom_dice > 0 else 0.0
        per_class_iou[c] = iou
        per_class_dice[c] = dice
        present_ious.append(iou)
        present_dices.append(dice)
        if c > 0:
            fg_dices.append(dice)
        if c in INSTRUMENT_CLASS_IDS:
            inst_dices.append(dice)

    pr_m, pr_tot, gt_m, gt_tot = bf1_counts
    b_prec = pr_m / pr_tot if pr_tot > 0 else 0.0
    b_rec = gt_m / gt_tot if gt_tot > 0 else 0.0
    boundary_f1 = (2.0 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) > 0 else 0.0

    return {
        "mIoU": float(np.mean(present_ious)) if present_ious else 0.0,
        "mDice": float(np.mean(present_dices)) if present_dices else 0.0,
        "fg_mDice": float(np.mean(fg_dices)) if fg_dices else 0.0,
        "instrument_dice": float(np.mean(inst_dices)) if inst_dices else 0.0,
        "boundary_f1": float(boundary_f1),
        "boundary_precision": float(b_prec),
        "boundary_recall": float(b_rec),
        "per_class_iou": per_class_iou,
        "per_class_dice": per_class_dice,
        "gt_pixels": {c: int(gt_pixels[c]) for c in range(NUM_CLASSES)},
    }


def frame_foreground_dice(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, Dict[int, float]]:
    """Per-frame foreground macro Dice over foreground classes present in GT."""
    dices: Dict[int, float] = {}
    for c in range(1, NUM_CLASSES):
        gt_c = gt == c
        gt_sum = int(gt_c.sum())
        if gt_sum == 0:
            continue
        pr_c = pred == c
        inter = int((gt_c & pr_c).sum())
        denom = gt_sum + int(pr_c.sum())
        dices[c] = (2.0 * inter / denom) if denom > 0 else 0.0
    mean_d = float(np.mean(list(dices.values()))) if dices else 1.0
    return mean_d, dices


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype,
    collect_frame_scores: bool = False,
) -> Tuple[float, Dict[str, object], List[Dict[str, object]]]:
    model.eval()
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    bf1_pr_m = bf1_pr_tot = bf1_gt_m = bf1_gt_tot = 0
    total_loss = 0.0
    num_batches = 0
    frame_records: List[Dict[str, object]] = []

    for batch in loader:
        if len(batch) == 3:
            imgs, masks, metas = batch
        else:
            imgs, masks = batch
            metas = None

        imgs = imgs.to(device, non_blocking=True, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits = model(imgs)
            loss = criterion(logits, masks)

        total_loss += float(loss.item())
        num_batches += 1

        preds_np = logits.argmax(dim=1).cpu().numpy()
        masks_np = masks.cpu().numpy()
        update_confusion_matrix(cm, preds_np, masks_np)

        for i in range(preds_np.shape[0]):
            pm, pt, gm, gt = compute_boundary_f1_single(preds_np[i], masks_np[i])
            bf1_pr_m += pm
            bf1_pr_tot += pt
            bf1_gt_m += gm
            bf1_gt_tot += gt

            if collect_frame_scores and metas is not None:
                f_dice, cls_dices = frame_foreground_dice(preds_np[i], masks_np[i])
                frame_records.append(
                    {
                        "video_id": metas["video_id"][i],
                        "clip_id": metas["clip_id"][i],
                        "frame_name": metas["frame_name"][i],
                        "image_path": metas["image_path"][i],
                        "mask_path": metas["mask_path"][i],
                        "fg_mDice": f_dice,
                        "cls_dices": cls_dices,
                        "bf1": (
                            2.0 * (pm / pt) * (gm / gt) / ((pm / pt) + (gm / gt))
                            if (pt > 0 and gt > 0 and (pm > 0 or gm > 0))
                            else 0.0
                        ),
                    }
                )

    metrics = summarize_metrics(cm, (bf1_pr_m, bf1_pr_tot, bf1_gt_m, bf1_gt_tot))
    avg_loss = total_loss / max(num_batches, 1)
    return avg_loss, metrics, frame_records


@torch.no_grad()
def save_worst_error_grid(
    model: nn.Module,
    frame_records: List[Dict[str, object]],
    out_path: Path,
    device: torch.device,
    amp_dtype: torch.dtype,
    height: int = 384,
    width: int = 640,
    top_k: int = 5,
    loss_label: str = "CE",
) -> List[Dict[str, object]]:
    """Save 5 worst-performing test frames from distinct clips: Input | GT | Pred | Error."""
    sorted_recs = sorted(frame_records, key=lambda r: r["fg_mDice"])

    # Select worst frames across distinct clips first so we inspect 5 distinct failure cases
    selected: List[Dict[str, object]] = []
    seen_clips = set()
    for r in sorted_recs:
        if r["clip_id"] not in seen_clips:
            selected.append(r)
            seen_clips.add(r["clip_id"])
            if len(selected) == top_k:
                break
    # Fallback if fewer than top_k distinct clips exist
    if len(selected) < top_k:
        for r in sorted_recs:
            if r not in selected:
                selected.append(r)
                if len(selected) == top_k:
                    break

    model.eval()
    fig, axes = plt.subplots(top_k, 4, figsize=(20, 3.6 * top_k), dpi=135)
    fig.suptitle(
        f"Top-{top_k} Worst Test Predictions ({loss_label} Baseline, Distinct Surgical Clips)",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    col_titles = ["Input Frame", "Ground Truth Overlay", f"{loss_label} Prediction Overlay", "Error Map (Red = Wrong)"]

    for row, rec in enumerate(selected):
        img_bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (width, height), interpolation=cv2.INTER_LINEAR)

        # Load & resize GT mask identically to eval dataset
        from dataset import load_watershed_mask

        gt_mask = cv2.resize(load_watershed_mask(rec["mask_path"]), (width, height), interpolation=cv2.INTER_NEAREST)

        inp = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        inp_t = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1))).unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            pred_mask = model(inp_t).argmax(dim=1)[0].cpu().numpy()

        gt_ov = overlay_mask(img_rgb, gt_mask, alpha=0.48)
        pr_ov = overlay_mask(img_rgb, pred_mask, alpha=0.48)

        err_vis = (img_rgb.astype(np.float32) * 0.45).astype(np.uint8)
        wrong = pred_mask != gt_mask
        err_vis[wrong] = np.array([235, 40, 40], dtype=np.uint8)

        # Format worst-class summary string
        cls_dices: Dict[int, float] = rec["cls_dices"]
        worst_cls = sorted(cls_dices.items(), key=lambda kv: kv[1])[:3]
        worst_str = ", ".join(f"{CLASS_NAMES[c]}:{100*d:.0f}%" for c, d in worst_cls)

        imgs_row = [img_rgb, gt_ov, pr_ov, err_vis]
        for col, panel in enumerate(imgs_row):
            ax = axes[row, col]
            ax.imshow(panel)
            ax.axis("off")
            if row == 0:
                ax.set_title(col_titles[col], fontsize=11, fontweight="bold")
        axes[row, 0].set_ylabel(
            f"{rec['video_id']}\n{rec['frame_name'].replace('_endo.png', '')}\nfg-mDice: {100*rec['fg_mDice']:.1f}%",
            fontsize=8.5,
            rotation=0,
            labelpad=55,
            va="center",
        )
        axes[row, 3].text(
            8,
            24,
            f"fg-mDice {100*rec['fg_mDice']:.1f}% | BF1 {100*rec['bf1']:.1f}%\nLow: {worst_str}",
            color="white",
            fontsize=8,
            bbox=dict(facecolor="black", alpha=0.72, pad=3, edgecolor="none"),
        )

    plt.tight_layout(rect=[0.04, 0, 1, 0.985])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved worst-{top_k} error inspection grid -> {out_path}")
    return selected


def print_metrics_table(title: str, metrics: Dict[str, object]) -> None:
    print(f"\n{'=' * 74}")
    print(title)
    print(f"{'=' * 74}")
    print(
        f"  Overall mIoU      : {100.0 * metrics['mIoU']:6.2f}%\n"
        f"  Overall mDice     : {100.0 * metrics['mDice']:6.2f}%\n"
        f"  Foreground mDice  : {100.0 * metrics['fg_mDice']:6.2f}%\n"
        f"  Instrument Dice   : {100.0 * metrics['instrument_dice']:6.2f}%  (Grasper + L-hook)\n"
        f"  Boundary F1 (2px) : {100.0 * metrics['boundary_f1']:6.2f}%  "
        f"(P={100.0 * metrics['boundary_precision']:.1f}%, R={100.0 * metrics['boundary_recall']:.1f}%)"
    )
    print("\n  Per-Class Test Results (present classes):")
    print(f"  {'ID':>2s}  {'Class Name':<24s}  {'IoU %':>7s}  {'Dice %':>7s}  {'GT Pixels':>12s}")
    print("  " + "-" * 60)
    for c in range(NUM_CLASSES):
        d = metrics["per_class_dice"][c]
        iou = metrics["per_class_iou"][c]
        px = metrics["gt_pixels"][c]
        if d is None:
            print(f"  {c:2d}  {CLASS_NAMES[c]:<24s}  {'N/A':>7s}  {'N/A':>7s}  {px:12,d}  (absent in split)")
        else:
            tag = " [TOOL]" if c in INSTRUMENT_CLASS_IDS else ""
            print(f"  {c:2d}  {CLASS_NAMES[c]:<24s}  {100*iou:7.2f}  {100*d:7.2f}  {px:12,d}{tag}")


def compute_train_class_weights(results_dir: Path) -> torch.Tensor | None:
    """Compute bounded inverse-sqrt class weights from split_audit.csv if present."""
    audit_csv = results_dir / "split_audit.csv"
    if not audit_csv.exists():
        return None
    df = pd.read_csv(audit_csv).sort_values("class_id")
    px = df["train_pixels"].to_numpy(dtype=np.float64)
    freq = np.maximum(px, 1.0) / px.sum()
    # Mild inverse-sqrt weighting clipped to [0.5, 5.0] to prevent gradient instability
    w = 1.0 / np.sqrt(freq)
    w = w / np.median(w)
    w = np.clip(w, 0.5, 5.0)
    return torch.tensor(w, dtype=torch.float32)


def update_ablation_csv(
    results_dir: Path,
    run_name: str,
    loss_name: str,
    arch: str,
    encoder: str,
    epochs: int,
    seed: int,
    metrics: Dict[str, object],
) -> None:
    csv_path = results_dir / "loss_ablation.csv"
    row = {
        "run_name": run_name,
        "loss": loss_name,
        "arch": arch,
        "encoder": encoder,
        "epochs": epochs,
        "seed": seed,
        "mIoU_pct": round(100.0 * metrics["mIoU"], 2),
        "mDice_pct": round(100.0 * metrics["mDice"], 2),
        "fg_mDice_pct": round(100.0 * metrics["fg_mDice"], 2),
        "instrument_dice_pct": round(100.0 * metrics["instrument_dice"], 2),
        "boundary_f1_pct": round(100.0 * metrics["boundary_f1"], 2),
        "grasper_dice_pct": round(100.0 * (metrics["per_class_dice"][5] or 0.0), 2),
        "lhook_dice_pct": round(100.0 * (metrics["per_class_dice"][9] or 0.0), 2),
        "cystic_duct_dice_pct": round(100.0 * (metrics["per_class_dice"][8] or 0.0), 2),
        "gi_tract_dice_pct": round(100.0 * (metrics["per_class_dice"][3] or 0.0), 2),
        "gallbladder_dice_pct": round(100.0 * (metrics["per_class_dice"][10] or 0.0), 2),
    }
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        df = df[df["run_name"] != run_name]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(csv_path, index=False)
    print(f"Updated ablation table -> {csv_path}")


def compute_instrument_boundary_f1_single(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    tolerance_px: int = 2,
) -> Tuple[int, int, int, int]:
    """Boundary F1 match counts restricted to surgical instrument contours (Grasper + L-hook)."""
    k3 = np.ones((3, 3), dtype=np.uint8)
    gt_inst = np.isin(gt_mask, INSTRUMENT_CLASS_IDS).astype(np.uint8)
    pr_inst = np.isin(pred_mask, INSTRUMENT_CLASS_IDS).astype(np.uint8)

    gt_b = cv2.dilate(gt_inst, k3) != cv2.erode(gt_inst, k3)
    pr_b = cv2.dilate(pr_inst, k3) != cv2.erode(pr_inst, k3)

    gt_count = int(gt_b.sum())
    pr_count = int(pr_b.sum())
    if gt_count == 0 and pr_count == 0:
        return 0, 0, 0, 0

    tk = 2 * tolerance_px + 1
    tol_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tk, tk))
    gt_dil = cv2.dilate(gt_b.astype(np.uint8), tol_kernel) > 0
    pr_dil = cv2.dilate(pr_b.astype(np.uint8), tol_kernel) > 0

    return int((pr_b & gt_dil).sum()), pr_count, int((gt_b & pr_dil).sum()), gt_count


@torch.no_grad()
def run_ablation_comparison(
    data_root: Path,
    results_dir: Path,
    checkpoint_dir: Path,
    arch: str = "unetplusplus",
    encoder: str = "resnet34",
    height: int = 384,
    width: int = 640,
    amp_dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Compare CE vs. Dice+Focal vs. Dice+Focal+Boundary qualitatively and quantitatively."""
    from dataset import load_watershed_mask

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = [
        ("ce", "1. CE (Baseline)"),
        ("dice_focal", "2. Dice + Focal"),
        ("dice_focal_boundary", "3. Dice + Focal + Boundary"),
    ]
    models: Dict[str, nn.Module] = {}
    val_summaries: Dict[str, Dict[str, float]] = {}

    for key, _ in variants:
        run_name = f"{arch}_{encoder}_{key}"
        ckpt_path = checkpoint_dir / f"{run_name}_best.pt"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        m = build_model(arch=arch, encoder=encoder, encoder_weights=None, num_classes=NUM_CLASSES).to(device)
        m.load_state_dict(ckpt["model_state_dict"])
        if device.type == "cuda":
            m = m.to(memory_format=torch.channels_last)
        m.eval()
        models[key] = m
        vm = ckpt.get("val_metrics", {})
        val_summaries[key] = {
            "val_mDice_pct": round(100.0 * vm.get("mDice", 0.0), 2),
            "val_mIoU_pct": round(100.0 * vm.get("mIoU", 0.0), 2),
            "val_inst_dice_pct": round(100.0 * vm.get("instrument_dice", 0.0), 2),
            "val_bf1_pct": round(100.0 * vm.get("boundary_f1", 0.0), 2),
        }

    test_ds = CholecSeg8kDataset(data_root, split="test", height=height, width=width, augment=False, return_meta=True)
    loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    inst_bf1_acc = {k: [0, 0, 0, 0] for k, _ in variants}
    per_frame_info: List[Dict[str, object]] = []

    for imgs, masks, metas in tqdm(loader, desc="Comparing 3 ablation checkpoints"):
        imgs_dev = imgs.to(
            device,
            non_blocking=True,
            memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format,
        )
        masks_np = masks.numpy()

        batch_preds: Dict[str, np.ndarray] = {}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            for key, _ in variants:
                batch_preds[key] = models[key](imgs_dev).argmax(dim=1).cpu().numpy()

        for i in range(masks_np.shape[0]):
            gt_i = masks_np[i]
            rec: Dict[str, object] = {
                "video_id": metas["video_id"][i],
                "clip_id": metas["clip_id"][i],
                "frame_name": metas["frame_name"][i],
                "image_path": metas["image_path"][i],
                "mask_path": metas["mask_path"][i],
                "has_lhook": bool((gt_i == 9).sum() > 200),
                "has_grasper": bool((gt_i == 5).sum() > 200),
            }
            for key, _ in variants:
                pr_i = batch_preds[key][i]
                pm, pt, gm, gt = compute_instrument_boundary_f1_single(pr_i, gt_i)
                acc = inst_bf1_acc[key]
                acc[0] += pm
                acc[1] += pt
                acc[2] += gm
                acc[3] += gt

                fg_d, cls_d = frame_foreground_dice(pr_i, gt_i)
                inst_vals = [cls_d[c] for c in INSTRUMENT_CLASS_IDS if c in cls_d]
                rec[f"{key}_fg_dice"] = fg_d
                rec[f"{key}_inst_dice"] = float(np.mean(inst_vals)) if inst_vals else None
                rec[f"{key}_lhook_dice"] = cls_d.get(9, None)
            per_frame_info.append(rec)

    # Compute dataset-level Instrument Boundary F1 and enrich loss_ablation.csv
    inst_bf1_scores: Dict[str, float] = {}
    for key, label in variants:
        pm, pt, gm, gt = inst_bf1_acc[key]
        bp = pm / pt if pt > 0 else 0.0
        br = gm / gt if gt > 0 else 0.0
        bf1 = (2.0 * bp * br / (bp + br)) if (bp + br) > 0 else 0.0
        inst_bf1_scores[key] = round(100.0 * bf1, 2)
        print(f"{label:<28s} | Instrument Boundary F1 (2px): {inst_bf1_scores[key]:5.2f}% (P={100*bp:.1f}%, R={100*br:.1f}%)")

    csv_path = results_dir / "loss_ablation.csv"
    df = pd.read_csv(csv_path)
    for key, _ in variants:
        run_name = f"{arch}_{encoder}_{key}"
        mask_row = df["run_name"] == run_name
        df.loc[mask_row, "val_mDice_pct"] = val_summaries[key]["val_mDice_pct"]
        df.loc[mask_row, "val_boundary_f1_pct"] = val_summaries[key]["val_bf1_pct"]
        df.loc[mask_row, "instrument_bf1_pct"] = inst_bf1_scores[key]
    df.to_csv(csv_path, index=False)
    print(f"Enriched ablation CSV -> {csv_path}")

    # Pick 6 diverse distinct-clip test frames for qualitative side-by-side grid:
    # 1-2: Signature CE instrument failures from Day 4 (video52_02746/frame_2761, video20_03260/frame_3330)
    # 3-5: Top 3 distinct-clip frames where Dice+Focal+Boundary delivers the biggest instrument gain over CE
    # 6  : Hard rare-class / boundary frame (video17_01643/frame_1643)
    by_key = {(r["clip_id"], r["frame_name"]): r for r in per_frame_info}
    chosen: List[Tuple[str, Dict[str, object]]] = []
    used_clips = set()

    pinned = [
        ("CE L-hook->Grasper Failure", ("video52_02746", "frame_2761_endo.png")),
        ("Dark L-hook Shaft", ("video20_03260", "frame_3330_endo.png")),
    ]
    for tag, k in pinned:
        if k in by_key:
            chosen.append((tag, by_key[k]))
            used_clips.add(k[0])

    # Rank remaining distinct clips by instrument Dice improvement (Boundary - CE)
    gain_candidates = [
        r for r in per_frame_info
        if r["clip_id"] not in used_clips
        and r["ce_inst_dice"] is not None
        and r["dice_focal_boundary_inst_dice"] is not None
        and (r["has_lhook"] or r["has_grasper"])
    ]
    gain_candidates.sort(
        key=lambda r: (r["dice_focal_boundary_inst_dice"] - r["ce_inst_dice"])
        + 0.3 * (r["dice_focal_boundary_fg_dice"] - r["ce_fg_dice"]),
        reverse=True,
    )
    for r in gain_candidates:
        if r["clip_id"] in used_clips:
            continue
        delta = 100.0 * (r["dice_focal_boundary_inst_dice"] - r["ce_inst_dice"])
        chosen.append((f"Tool Gain (+{delta:.0f}%)", r))
        used_clips.add(r["clip_id"])
        if len(chosen) == 5:
            break

    if ("video17_01643", "frame_1643_endo.png") in by_key:
        chosen.append(("Hard Rare Class (Cystic Duct)", by_key[("video17_01643", "frame_1643_endo.png")]))

    # Render 5-column side-by-side comparison grid
    n_rows = len(chosen)
    fig, axes = plt.subplots(n_rows, 5, figsize=(24, 3.45 * n_rows), dpi=135)
    fig.suptitle(
        "Controlled 3-Way Loss Ablation on Held-Out Test Videos (UNet++ ResNet34, Seed 42)",
        fontsize=15,
        fontweight="bold",
        y=0.995,
    )
    col_headers = [
        "Input Frame",
        "Ground Truth",
        "1. Standard CE",
        "2. Dice + Focal",
        "3. Dice + Focal + Boundary",
    ]

    for row, (tag, rec) in enumerate(chosen):
        img_bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        img_rgb = cv2.resize(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), (width, height), interpolation=cv2.INTER_LINEAR)
        gt_mask = cv2.resize(load_watershed_mask(rec["mask_path"]), (width, height), interpolation=cv2.INTER_NEAREST)

        inp = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        inp_t = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1))).unsqueeze(0).to(device)
        if device.type == "cuda":
            inp_t = inp_t.to(memory_format=torch.channels_last)

        panels = [img_rgb, overlay_mask(img_rgb, gt_mask, alpha=0.48)]
        badges = [f"{rec['video_id']} | {tag}", "GT Overlay"]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            for key, _ in variants:
                pred_m = models[key](inp_t).argmax(dim=1)[0].cpu().numpy()
                panels.append(overlay_mask(img_rgb, pred_m, alpha=0.48))
                fg_pct = 100.0 * rec[f"{key}_fg_dice"]
                inst_v = rec[f"{key}_inst_dice"]
                if inst_v is not None:
                    badges.append(f"fg:{fg_pct:.1f}% | tool:{100.0*inst_v:.1f}%")
                else:
                    badges.append(f"fg:{fg_pct:.1f}%")

        for col in range(5):
            ax = axes[row, col]
            ax.imshow(panels[col])
            ax.axis("off")
            if row == 0:
                ax.set_title(col_headers[col], fontsize=11.5, fontweight="bold", pad=6)
            ax.text(
                8,
                22,
                badges[col],
                color="white",
                fontsize=8.2,
                fontweight="bold" if col == 4 else "normal",
                bbox=dict(facecolor="black", alpha=0.72, pad=2.8, edgecolor="none"),
            )

    plt.tight_layout(rect=[0, 0, 1, 0.985])
    grid_path = results_dir / "ablation_comparison_grid.png"
    fig.savefig(grid_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 5-column qualitative comparison grid -> {grid_path}")

    # Render quantitative bar chart
    df_ordered = df.set_index("loss").loc[["ce", "dice_focal", "dice_focal_boundary"]].reset_index()
    metrics_cols = [
        ("val_mDice_pct", "Val mDice"),
        ("mIoU_pct", "Test mIoU"),
        ("mDice_pct", "Test mDice"),
        ("instrument_dice_pct", "Instrument Dice"),
        ("grasper_dice_pct", "Grasper Dice"),
        ("lhook_dice_pct", "L-hook Dice"),
        ("instrument_bf1_pct", "Tool Edge F1"),
    ]
    x = np.arange(len(metrics_cols))
    w_bar = 0.25
    colors = ["#6c757d", "#2b8cbe", "#1b9e77"]
    labels = ["1. Standard CE", "2. Dice + Focal", "3. Dice + Focal + Boundary"]

    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=140)
    for idx_v in range(3):
        vals = [float(df_ordered.loc[idx_v, col]) for col, _ in metrics_cols]
        bars = ax.bar(x + (idx_v - 1) * w_bar, vals, width=w_bar, color=colors[idx_v], label=labels[idx_v], edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold" if idx_v == 2 else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics_cols], fontsize=10, fontweight="bold")
    ax.set_ylabel("Score (%)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(50, 96)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.set_title("CholecSeg8k Controlled 3-Way Loss Ablation (UNet++ ResNet34, Zero-Leakage Video Split)", fontsize=12.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, loc="upper right", fontsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    chart_path = results_dir / "ablation_metrics_chart.png"
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved quantitative ablation chart -> {chart_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate surgical segmentation on CholecSeg8k")
    parser.add_argument("--data-root", type=Path, default=Path("data/CholecSeg8k"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--loss", type=str, default="ce", choices=["ce", "dice_focal", "dice_focal_boundary"])
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--arch", type=str, default="unetplusplus")
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp-dtype", type=str, default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--inspect-errors", action="store_true", help="Save 5 worst test error overlays")
    parser.add_argument("--eval-only", type=Path, default=None, help="Path to checkpoint to evaluate only")
    parser.add_argument("--compare", action="store_true", help="Compare CE vs Dice+Focal vs Dice+Focal+Boundary checkpoints")
    args = parser.parse_args()

    if args.compare:
        amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
        run_ablation_comparison(
            data_root=args.data_root,
            results_dir=args.results_dir,
            checkpoint_dir=args.checkpoint_dir,
            arch=args.arch,
            encoder=args.encoder,
            height=args.height,
            width=args.width,
            amp_dtype=amp_dtype,
        )
        return

    seed_everything(args.seed)
    run_name = args.run_name or f"{args.arch}_{args.encoder}_{args.loss}"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16
    use_scaler = (device.type == "cuda") and (amp_dtype == torch.float16)

    print(f"Run: {run_name} | Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f"Model: {args.arch} ({args.encoder}) | Loss: {args.loss} | Input: {args.height}x{args.width} | AMP: {args.amp_dtype}")

    train_ds = CholecSeg8kDataset(args.data_root, split="train", height=args.height, width=args.width, augment=True)
    val_ds = CholecSeg8kDataset(args.data_root, split="val", height=args.height, width=args.width, augment=False)
    test_ds = CholecSeg8kDataset(
        args.data_root, split="test", height=args.height, width=args.width, augment=False, return_meta=True
    )

    loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    if args.num_workers > 0:
        loader_kwargs["prefetch_factor"] = 3
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, **loader_kwargs)

    class_weights = compute_train_class_weights(args.results_dir) if args.loss != "ce" else None
    criterion = build_loss(args.loss, num_classes=NUM_CLASSES, class_weights=class_weights).to(device)
    model = build_model(arch=args.arch, encoder=args.encoder, encoder_weights="imagenet", num_classes=NUM_CLASSES).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    ckpt_path = args.checkpoint_dir / f"{run_name}_best.pt"

    if args.eval_only is not None:
        ckpt_path = args.eval_only
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        best_val_mdice = -1.0
        history: List[Dict[str, float]] = []
        t_train_start = time.perf_counter()

        for epoch in range(1, args.epochs + 1):
            t0 = time.perf_counter()
            model.train()
            running_loss = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch:02d}/{args.epochs:02d}", leave=False)
            for imgs, masks in pbar:
                imgs = imgs.to(device, non_blocking=True, memory_format=torch.channels_last if device.type == "cuda" else torch.contiguous_format)
                masks = masks.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    logits = model(imgs)
                    loss = criterion(logits, masks)

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

                running_loss += float(loss.item())
                pbar.set_postfix(loss=f"{loss.item():.4f}")

            scheduler.step()
            train_loss = running_loss / len(train_loader)
            val_loss, val_metrics, _ = evaluate_model(model, val_loader, criterion, device, amp_dtype)
            elapsed = time.perf_counter() - t0

            val_mdice = val_metrics["mDice"]
            val_miou = val_metrics["mIoU"]
            val_inst = val_metrics["instrument_dice"]
            val_bf1 = val_metrics["boundary_f1"]

            marker = ""
            if val_mdice > best_val_mdice:
                best_val_mdice = val_mdice
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "val_metrics": val_metrics,
                        "args": vars(args),
                    },
                    ckpt_path,
                )
                marker = " *BEST*"

            print(
                f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:4.1f}s) | "
                f"tr_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_mIoU={100*val_miou:5.2f}% | val_mDice={100*val_mdice:5.2f}% | "
                f"inst_Dice={100*val_inst:5.2f}% | BF1={100*val_bf1:5.2f}%{marker}"
            )
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_mIoU": val_miou,
                    "val_mDice": val_mdice,
                    "val_instrument_dice": val_inst,
                    "val_boundary_f1": val_bf1,
                }
            )

        total_min = (time.perf_counter() - t_train_start) / 60.0
        print(f"\nTraining complete in {total_min:.2f} min. Best Val mDice: {100*best_val_mdice:.2f}%")
        pd.DataFrame(history).to_csv(args.results_dir / f"{run_name}_history.csv", index=False)

    # Load best checkpoint and evaluate on strict held-out Test videos
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    print(f"\nLoaded best checkpoint from {ckpt_path} (epoch {ckpt.get('epoch', '?')})")

    test_loss, test_metrics, frame_records = evaluate_model(
        model, test_loader, criterion, device, amp_dtype, collect_frame_scores=args.inspect_errors
    )
    print_metrics_table(f"HELD-OUT TEST SET EVALUATION ({run_name})", test_metrics)

    # Save per-class test CSV and JSON summary
    per_class_rows = [
        {
            "class_id": c,
            "class_name": CLASS_NAMES[c],
            "iou_pct": round(100.0 * test_metrics["per_class_iou"][c], 2)
            if test_metrics["per_class_iou"][c] is not None
            else None,
            "dice_pct": round(100.0 * test_metrics["per_class_dice"][c], 2)
            if test_metrics["per_class_dice"][c] is not None
            else None,
            "gt_pixels": test_metrics["gt_pixels"][c],
        }
        for c in range(NUM_CLASSES)
    ]
    pd.DataFrame(per_class_rows).to_csv(args.results_dir / f"{run_name}_per_class_test.csv", index=False)

    summary_json = {
        "run_name": run_name,
        "loss": args.loss,
        "arch": args.arch,
        "encoder": args.encoder,
        "best_epoch": ckpt.get("epoch"),
        "test_loss": test_loss,
        "test_metrics": test_metrics,
    }
    (args.results_dir / f"{run_name}_test_metrics.json").write_text(
        json.dumps(summary_json, indent=2), encoding="utf-8"
    )
    update_ablation_csv(
        args.results_dir, run_name, args.loss, args.arch, args.encoder, args.epochs, args.seed, test_metrics
    )

    if args.inspect_errors and frame_records:
        worst_path = args.results_dir / f"{run_name}_worst5_errors.png"
        worst_recs = save_worst_error_grid(
            model,
            frame_records,
            worst_path,
            device=device,
            amp_dtype=amp_dtype,
            height=args.height,
            width=args.width,
            top_k=5,
            loss_label=args.loss.upper(),
        )
        # Save worst-5 metadata table for concrete failure analysis
        worst_summary = [
            {
                "video_id": r["video_id"],
                "clip_id": r["clip_id"],
                "frame_name": r["frame_name"],
                "fg_mDice_pct": round(100.0 * r["fg_mDice"], 2),
                "boundary_f1_pct": round(100.0 * r["bf1"], 2),
                "per_class_dice_pct": {CLASS_NAMES[c]: round(100.0 * d, 2) for c, d in r["cls_dices"].items()},
            }
            for r in worst_recs
        ]
        (args.results_dir / f"{run_name}_worst5_summary.json").write_text(
            json.dumps(worst_summary, indent=2), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
