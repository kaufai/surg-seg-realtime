"""CholecSeg8k video-level dataset loader, split auditor, and OpenCV surgical augmentations."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Exact 13-class CholecSeg8k mapping verified directly against all 8,080 masks.
# Note: watershed pixel values 50, 255 (unannotated FOV border), and 0 (125 stray edge pixels)
# all correspond to Black Background (class 0).
NUM_CLASSES = 13

CLASS_NAMES: List[str] = [
    "Black Background",        # 0
    "Abdominal Wall",          # 1
    "Liver",                   # 2
    "Gastrointestinal Tract",  # 3
    "Fat",                     # 4
    "Grasper",                 # 5 (Instrument)
    "Connective Tissue",       # 6
    "Blood",                   # 7
    "Cystic Duct",             # 8
    "L-hook Electrocautery",   # 9 (Instrument)
    "Gallbladder",             # 10
    "Hepatic Vein",            # 11
    "Liver Ligament",          # 12
]

INSTRUMENT_CLASS_IDS: Tuple[int, ...] = (5, 9)

# Original CholecSeg8k watershed grayscale values -> contiguous class IDs [0..12]
WATERSHED_TO_CLASS: Dict[int, int] = {
    0: 0,
    50: 0,
    255: 0,
    11: 1,
    21: 2,
    13: 3,
    12: 4,
    31: 5,
    23: 6,
    24: 7,
    25: 8,
    32: 9,
    22: 10,
    33: 11,
    5: 12,
}

# Standard visualization palette (RGB) matching CholecSeg8k color masks
CLASS_COLORS_RGB: np.ndarray = np.array(
    [
        [30, 30, 30],      # 0: Black Background
        [210, 140, 140],   # 1: Abdominal Wall
        [255, 114, 114],   # 2: Liver
        [231, 70, 156],    # 3: Gastrointestinal Tract
        [186, 183, 75],    # 4: Fat
        [170, 255, 0],     # 5: Grasper
        [255, 85, 0],      # 6: Connective Tissue
        [255, 0, 0],       # 7: Blood
        [255, 255, 0],     # 8: Cystic Duct
        [0, 255, 210],     # 9: L-hook Electrocautery
        [255, 160, 165],   # 10: Gallbladder
        [0, 100, 220],     # 11: Hepatic Vein
        [150, 100, 30],    # 12: Liver Ligament
    ],
    dtype=np.uint8,
)

# Precomputed 256-entry LUT for O(1) vectorized watershed -> class_id conversion
WATERSHED_LUT: np.ndarray = np.zeros(256, dtype=np.uint8)
for _ws_val, _cls_id in WATERSHED_TO_CLASS.items():
    WATERSHED_LUT[_ws_val] = _cls_id

# Strict zero-leakage video-level split (11 Train / 3 Val / 3 Test = 17 videos).
# Audit justification:
# - Blood (video01), Hepatic Vein (video12), and Liver Ligament (video09) each exist in
#   only 1 video across the entire dataset; placing them in Train prevents unlearnable
#   zero-shot classes in Val/Test.
# - Cystic Duct (3 videos: video01, video12, video17) is split across Train and Test.
# - Both surgical instruments (Grasper, L-hook) appear in Train, Val, and Test.
SPLIT_VIDEOS: Dict[str, List[str]] = {
    "train": [
        "video01",
        "video09",
        "video12",
        "video24",
        "video25",
        "video26",
        "video27",
        "video35",
        "video37",
        "video43",
        "video55",
    ],
    "val": [
        "video18",
        "video28",
        "video48",
    ],
    "test": [
        "video17",
        "video20",
        "video52",
    ],
}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_FRAME_RE = re.compile(r"frame_(\d+)_endo\.png$")


def _frame_sort_key(path: Path) -> Tuple[str, str, int]:
    """Sort deterministically by (video_id, clip_folder, frame_idx)."""
    m = _FRAME_RE.search(path.name)
    frame_num = int(m.group(1)) if m else -1
    return (path.parent.parent.name, path.parent.name, frame_num)


def verify_zero_leakage_splits(splits: Dict[str, List[str]] = SPLIT_VIDEOS) -> None:
    """Assert strict disjoint video-level separation across train/val/test."""
    train_vids = set(splits["train"])
    val_vids = set(splits["val"])
    test_vids = set(splits["test"])

    assert len(train_vids & val_vids) == 0, f"Train/Val leakage: {train_vids & val_vids}"
    assert len(train_vids & test_vids) == 0, f"Train/Test leakage: {train_vids & test_vids}"
    assert len(val_vids & test_vids) == 0, f"Val/Test leakage: {val_vids & test_vids}"
    assert len(train_vids) + len(val_vids) + len(test_vids) == 17, "Expected all 17 videos."


def discover_split_samples(
    data_root: str | Path,
    split: str,
    splits: Dict[str, List[str]] = SPLIT_VIDEOS,
) -> List[Dict[str, str]]:
    """Discover all (image, watershed_mask) pairs belonging to the requested video split."""
    verify_zero_leakage_splits(splits)
    if split not in splits:
        raise ValueError(f"Unknown split '{split}'. Expected one of {list(splits.keys())}.")

    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"CholecSeg8k root not found: {root}")

    samples: List[Dict[str, str]] = []
    for vid in splits[split]:
        vdir = root / vid
        if not vdir.is_dir():
            raise FileNotFoundError(f"Expected video directory missing: {vdir}")
        img_paths = sorted(vdir.rglob("*_endo.png"), key=_frame_sort_key)
        for img_p in img_paths:
            mask_p = img_p.with_name(img_p.name.replace("_endo.png", "_endo_watershed_mask.png"))
            if not mask_p.exists():
                raise FileNotFoundError(f"Missing watershed mask for {img_p}")
            samples.append(
                {
                    "video_id": vid,
                    "clip_id": img_p.parent.name,
                    "frame_name": img_p.name,
                    "image_path": str(img_p),
                    "mask_path": str(mask_p),
                }
            )
    return samples


def load_watershed_mask(mask_path: str | Path) -> np.ndarray:
    """Load CholecSeg8k watershed PNG and map pixel values to contiguous class IDs [0..12]."""
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError(f"Failed to read mask: {mask_path}")
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    return WATERSHED_LUT[raw]


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    """Convert HxW class ID mask [0..12] to HxWx3 RGB visualization."""
    return CLASS_COLORS_RGB[np.clip(mask, 0, NUM_CLASSES - 1)]


def overlay_mask(image_rgb: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Overlay foreground classes (1..12) on an RGB image; keep background unblended."""
    color = colorize_mask(mask)
    fg = mask > 0
    out = image_rgb.copy()
    blended = (
        (1.0 - alpha) * image_rgb.astype(np.float32) + alpha * color.astype(np.float32)
    ).astype(np.uint8)
    out[fg] = blended[fg]
    return out


class SurgicalAugmentor:
    """OpenCV-based surgical laparoscopic augmentations.

    Includes:
    - Geometric: horizontal flip + mild affine (rotate/scale/shift)
    - Optical/Endoscopic:
      1. Specular glare hotspots + brightness/contrast/HSV jitter
      2. Directional motion blur (rapid scope/tool movement)
      3. Localized surgical smoke / electrocautery haze alpha blending
    """

    def __init__(
        self,
        height: int = 384,
        width: int = 640,
        p_flip: float = 0.5,
        p_affine: float = 0.5,
        p_glare: float = 0.65,
        p_motion_blur: float = 0.45,
        p_smoke: float = 0.50,
    ) -> None:
        self.height = height
        self.width = width
        self.p_flip = p_flip
        self.p_affine = p_affine
        self.p_glare = p_glare
        self.p_motion_blur = p_motion_blur
        self.p_smoke = p_smoke

    def _random_affine(
        self, img: np.ndarray, mask: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = img.shape[:2]
        angle = float(rng.uniform(-12.0, 12.0))
        scale = float(rng.uniform(0.90, 1.10))
        tx = float(rng.uniform(-0.05, 0.05) * w)
        ty = float(rng.uniform(-0.05, 0.05) * h)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        img_out = cv2.warpAffine(
            img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
        )
        mask_out = cv2.warpAffine(
            mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        return img_out, mask_out

    def _specular_glare_and_brightness(
        self, img: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Simulate wet-tissue / metallic specular reflections & illumination jitter."""
        out = img.astype(np.float32)

        # Mild brightness & contrast jitter
        contrast = float(rng.uniform(0.85, 1.18))
        brightness = float(rng.uniform(-18.0, 18.0))
        out = out * contrast + brightness

        # Subtle saturation / hue shift in HSV (keep anatomical red/yellow hues realistic)
        hsv = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + float(rng.uniform(-4.0, 4.0))) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * float(rng.uniform(0.85, 1.15)), 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)

        # 1 to 3 specular reflection hotspots inside the central endoscopic FOV (computed at 1/4 res for speed)
        h, w = out.shape[:2]
        sh, sw = h // 4, w // 4
        glare_small = np.zeros((sh, sw), dtype=np.float32)
        n_spots = int(rng.integers(1, 4))
        for _ in range(n_spots):
            cx = int(rng.integers(int(sw * 0.20), int(sw * 0.80)))
            cy = int(rng.integers(int(sh * 0.18), int(sh * 0.82)))
            ax1 = int(rng.integers(2, 8))
            ax2 = int(rng.integers(1, 5))
            angle = float(rng.uniform(0, 180))
            intensity = float(rng.uniform(0.28, 0.58))
            cv2.ellipse(glare_small, (cx, cy), (ax1, ax2), angle, 0, 360, intensity, -1)

        ksize = int(rng.choice([7, 9, 11]))
        glare_small = cv2.GaussianBlur(glare_small, (ksize, ksize), 0)
        glare_map = cv2.resize(glare_small, (w, h), interpolation=cv2.INTER_LINEAR)
        # Keep glare strictly inside active endoscopic FOV and weighted by wet-surface luminance
        gray = img.mean(axis=2)
        fov_mask = (gray > 20).astype(np.float32)
        luma = np.clip(gray / 180.0, 0.35, 1.0).astype(np.float32)
        glare_map = np.clip(glare_map * fov_mask * luma, 0.0, 0.72)[..., None]

        # Screen-style highlight blend toward specular white (255, 252, 245)
        specular_color = np.array([255.0, 252.0, 245.0], dtype=np.float32)
        out = out * (1.0 - glare_map) + specular_color * glare_map
        return np.clip(out, 0, 255).astype(np.uint8)

    def _motion_blur(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply directional linear motion blur simulating camera/tool motion."""
        ksize = int(rng.choice([5, 7, 9, 11]))
        angle = float(rng.uniform(0.0, 180.0))

        kernel = np.zeros((ksize, ksize), dtype=np.float32)
        kernel[ksize // 2, :] = 1.0
        rot_mat = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rot_mat, (ksize, ksize))
        s = kernel.sum()
        if s > 1e-6:
            kernel /= s
        return cv2.filter2D(img, -1, kernel)

    def _surgical_smoke_haze(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Simulate localized electrocautery smoke/haze via multi-scale smooth alpha blending."""
        h, w = img.shape[:2]
        sh, sw = h // 4, w // 4
        # Low-frequency cloud texture computed at 1/4 resolution for fast CPU throughput
        low1 = rng.uniform(0.0, 1.0, size=(6, 10)).astype(np.float32)
        low2 = rng.uniform(0.0, 1.0, size=(12, 20)).astype(np.float32)
        cloud_s = 0.65 * cv2.resize(low1, (sw, sh), interpolation=cv2.INTER_CUBIC) + 0.35 * cv2.resize(
            low2, (sw, sh), interpolation=cv2.INTER_CUBIC
        )
        cloud_s = cv2.GaussianBlur(cloud_s, (9, 9), 0)
        cloud_s = np.clip((cloud_s - cloud_s.min()) / (cloud_s.max() - cloud_s.min() + 1e-6), 0.0, 1.0)

        # Concentrate smoke around a random cautery plume region
        cx = int(rng.integers(int(sw * 0.2), int(sw * 0.8)))
        cy = int(rng.integers(int(sh * 0.2), int(sh * 0.8)))
        yy, xx = np.ogrid[:sh, :sw]
        sigma_x = float(rng.uniform(sw * 0.18, sw * 0.42))
        sigma_y = float(rng.uniform(sh * 0.18, sh * 0.42))
        plume_s = np.exp(-(((xx - cx) ** 2) / (2 * sigma_x**2) + ((yy - cy) ** 2) / (2 * sigma_y**2))).astype(
            np.float32
        )

        max_alpha = float(rng.uniform(0.18, 0.42))
        alpha_s = cloud_s * plume_s * max_alpha
        fov_s = cv2.resize((img.mean(axis=2) > 20).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
        fov_s = cv2.GaussianBlur(fov_s, (5, 5), 0)
        alpha_map = np.clip(
            cv2.resize(alpha_s * fov_s, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 0.50
        )[..., None]

        # Slightly bluish/warm surgical smoke tint
        smoke_rgb = np.array(
            [rng.uniform(205, 232), rng.uniform(208, 234), rng.uniform(215, 240)], dtype=np.float32
        )
        out = img.astype(np.float32) * (1.0 - alpha_map) + smoke_rgb * alpha_map
        return np.clip(out, 0, 255).astype(np.uint8)

    def __call__(
        self,
        image_rgb: np.ndarray,
        mask: np.ndarray,
        rng: Optional[np.random.Generator] = None,
        return_tags: bool = False,
    ):
        rng = rng if rng is not None else np.random.default_rng()
        tags: List[str] = []

        # Resize first to target resolution
        img = cv2.resize(image_rgb, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

        if rng.random() < self.p_flip:
            img = cv2.flip(img, 1)
            msk = cv2.flip(msk, 1)
            tags.append("flip")

        if rng.random() < self.p_affine:
            img, msk = self._random_affine(img, msk, rng)
            tags.append("affine")

        if rng.random() < self.p_glare:
            img = self._specular_glare_and_brightness(img, rng)
            tags.append("glare")

        if rng.random() < self.p_motion_blur:
            img = self._motion_blur(img, rng)
            tags.append("blur")

        if rng.random() < self.p_smoke:
            img = self._surgical_smoke_haze(img, rng)
            tags.append("smoke")

        if return_tags:
            return img, msk, tags
        return img, msk


class CholecSeg8kDataset(Dataset):
    """PyTorch Dataset for CholecSeg8k with strict video-level splits and OpenCV pipeline."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        height: int = 384,
        width: int = 640,
        augment: bool = False,
        return_meta: bool = False,
    ) -> None:
        self.data_root = Path(data_root)
        self.split = split
        self.height = height
        self.width = width
        self.augment = augment
        self.return_meta = return_meta
        self.samples = discover_split_samples(self.data_root, split=split)
        self.augmentor = SurgicalAugmentor(height=height, width=width) if augment else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        img_bgr = cv2.imread(sample["image_path"], cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise RuntimeError(f"Failed to read image: {sample['image_path']}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask = load_watershed_mask(sample["mask_path"])

        if self.augmentor is not None:
            img_rgb, mask = self.augmentor(img_rgb, mask)
        else:
            img_rgb = cv2.resize(img_rgb, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(mask, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

        # Normalize to ImageNet stats & convert to CHW float32 tensor
        img_f = (img_rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img_t = torch.from_numpy(np.ascontiguousarray(img_f.transpose(2, 0, 1)))
        mask_t = torch.from_numpy(np.ascontiguousarray(mask.astype(np.int64)))

        if self.return_meta:
            return img_t, mask_t, sample
        return img_t, mask_t


def run_split_audit(data_root: Path, results_dir: Path) -> pd.DataFrame:
    """Verify zero leakage, compute per-class pixel frequencies across splits, and save audit files."""
    verify_zero_leakage_splits(SPLIT_VIDEOS)
    results_dir.mkdir(parents=True, exist_ok=True)

    split_samples = {s: discover_split_samples(data_root, s) for s in ("train", "val", "test")}
    total_frames = sum(len(v) for v in split_samples.values())
    assert total_frames == 8080, f"Expected 8080 total frames, got {total_frames}"

    print("=" * 78)
    print("ZERO-LEAKAGE VIDEO-LEVEL SPLIT AUDIT (CholecSeg8k)")
    print("=" * 78)
    print(f"Leakage check passed: train & val = 0, train & test = 0, val & test = 0")
    for s in ("train", "val", "test"):
        vids = SPLIT_VIDEOS[s]
        n = len(split_samples[s])
        print(f"  {s.upper():5s}: {len(vids):2d} videos | {n:4d} frames ({100.0 * n / total_frames:5.1f}%) -> {vids}")

    # Count per-class pixel frequencies per split
    counts: Dict[str, np.ndarray] = {s: np.zeros(NUM_CLASSES, dtype=np.int64) for s in ("train", "val", "test")}
    for s, samples in split_samples.items():
        for rec in samples:
            m = load_watershed_mask(rec["mask_path"])
            bc = np.bincount(m.ravel(), minlength=NUM_CLASSES)
            counts[s] += bc

    total_counts = counts["train"] + counts["val"] + counts["test"]
    grand_total_px = int(total_counts.sum())

    rows = []
    print("\nPer-Class Pixel Frequencies (Severe Class Imbalance Audit):")
    print(f"{'ID':>2s}  {'Class Name':<24s}  {'Total %':>8s}  {'Train %':>8s}  {'Val %':>8s}  {'Test %':>8s}  {'Total Pixels':>13s}")
    print("-" * 82)
    for cid in range(NUM_CLASSES):
        tot_pct = 100.0 * total_counts[cid] / grand_total_px
        tr_pct = 100.0 * counts["train"][cid] / counts["train"].sum()
        va_pct = 100.0 * counts["val"][cid] / counts["val"].sum()
        te_pct = 100.0 * counts["test"][cid] / counts["test"].sum()
        print(
            f"{cid:2d}  {CLASS_NAMES[cid]:<24s}  {tot_pct:7.3f}%  {tr_pct:7.3f}%  {va_pct:7.3f}%  {te_pct:7.3f}%  {int(total_counts[cid]):13,d}"
        )
        rows.append(
            {
                "class_id": cid,
                "class_name": CLASS_NAMES[cid],
                "total_pixels": int(total_counts[cid]),
                "total_pct": round(tot_pct, 5),
                "train_pixels": int(counts["train"][cid]),
                "train_pct": round(tr_pct, 5),
                "val_pixels": int(counts["val"][cid]),
                "val_pct": round(va_pct, 5),
                "test_pixels": int(counts["test"][cid]),
                "test_pct": round(te_pct, 5),
            }
        )

    df = pd.DataFrame(rows)
    csv_path = results_dir / "split_audit.csv"
    df.to_csv(csv_path, index=False)

    manifest = {
        "total_frames": total_frames,
        "splits": {
            s: {"videos": SPLIT_VIDEOS[s], "num_frames": len(split_samples[s])}
            for s in ("train", "val", "test")
        },
        "zero_leakage_verified": True,
    }
    manifest_path = results_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved split audit CSV -> {csv_path}")
    print(f"Saved split manifest  -> {manifest_path}")
    return df


def save_augmentation_sanity_grid(
    data_root: Path,
    results_dir: Path,
    num_samples: int = 10,
    height: int = 384,
    width: int = 640,
    seed: int = 42,
) -> Path:
    """Save 10 augmented laparoscopic frame + mask overlays for visual sanity checking."""
    results_dir.mkdir(parents=True, exist_ok=True)
    samples = discover_split_samples(data_root, "train")
    rng = np.random.default_rng(seed)

    # Pick 10 diverse training frames spaced across different videos
    indices = np.linspace(0, len(samples) - 1, num_samples, dtype=int)
    # High-probability augmentor so every visual sample showcases realistic surgical effects
    aug = SurgicalAugmentor(
        height=height,
        width=width,
        p_flip=0.5,
        p_affine=0.6,
        p_glare=0.85,
        p_motion_blur=0.65,
        p_smoke=0.75,
    )

    fig, axes = plt.subplots(5, 4, figsize=(18, 13.5), dpi=130)
    fig.suptitle(
        "CholecSeg8k OpenCV Surgical Augmentation Sanity Check (10 Samples: Augmented Frame vs. Mask Overlay)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )

    indiv_dir = results_dir / "aug_samples"
    indiv_dir.mkdir(parents=True, exist_ok=True)

    for i, idx in enumerate(indices):
        rec = samples[idx]
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        mask = load_watershed_mask(rec["mask_path"])

        aug_img, aug_mask, tags = aug(img_rgb, mask, rng=rng, return_tags=True)
        vis_overlay = overlay_mask(aug_img, aug_mask, alpha=0.45)

        # Also save each individual augmented frame + overlay side-by-side
        pair_bgr = cv2.cvtColor(np.hstack([aug_img, vis_overlay]), cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(indiv_dir / f"aug_{i + 1:02d}_{rec['video_id']}.png"), pair_bgr)

        row = i // 2
        col = (i % 2) * 2
        tag_str = ",".join(tags) if tags else "resize-only"

        axes[row, col].imshow(aug_img)
        axes[row, col].set_title(f"#{i + 1} {rec['video_id']} [{tag_str}]", fontsize=8.5)
        axes[row, col].axis("off")

        axes[row, col + 1].imshow(vis_overlay)
        axes[row, col + 1].set_title(f"#{i + 1} Mask Overlay", fontsize=8.5)
        axes[row, col + 1].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    out_path = results_dir / "aug_sanity_grid.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 10 augmented samples -> {indiv_dir}")
    print(f"Saved summary grid         -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="CholecSeg8k split audit & OpenCV augmentation check")
    parser.add_argument("--data-root", type=Path, default=Path("data/CholecSeg8k"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--audit", action="store_true", help="Run zero-leakage split & class imbalance audit")
    parser.add_argument("--viz", action="store_true", help="Save 10 OpenCV augmented frame + mask overlays")
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    if args.audit:
        run_split_audit(args.data_root, args.results_dir)
    if args.viz:
        save_augmentation_sanity_grid(args.data_root, args.results_dir, height=args.height, width=args.width)
    if not args.audit and not args.viz:
        verify_zero_leakage_splits(SPLIT_VIDEOS)
        print("Split definitions verified cleanly. Pass --audit and/or --viz to run checks.")


if __name__ == "__main__":
    main()
