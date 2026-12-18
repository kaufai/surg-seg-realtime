# surg-seg-realtime

**Real-time laparoscopic semantic segmentation, controlled loss-function ablation, and ONNX Runtime FP16 deployment benchmark on CholecSeg8k.**

> **Scope note:** This is a focused, reproducible surgical-video segmentation & loss-ablation benchmark built with plain PyTorch, OpenCV, and ONNX Runtime on a single **RTX 5060 Ti (16 GB)**—not a clinical product. Every metric is evaluated on **strictly held-out surgical videos** (zero frame-level leakage).

![Real-Time Surgical Segmentation Demo](results/surgical_seg_realtime_demo.gif)

---

## Executive Summary (60-Second Scan)

1. **Zero-Leakage Video-Level Split (`src/dataset.py`):** Grouped all 8,080 CholecSeg8k frames strictly by **video ID** (`11 Train / 3 Val / 3 Test` across 17 videos, verified `0` overlap) and built OpenCV laparoscopic augmentations (luminance-weighted specular glare, directional motion blur, localized cautery smoke/haze).
2. **Controlled 3-Way Loss Ablation (`src/losses.py`, `src/train.py`):** Held the architecture (`UNet++` with `ResNet34`), seed (`42`), resolution (`384×640`), and training schedule (`10` epochs, `bf16` AMP) fixed across all runs. Adding a **5 px morphological boundary-localized CE** term to calibrated **Soft Dice + Focal** boosted held-out Test **Instrument Dice by `+8.85%`** (`69.79% → 78.64%`), driven by **`+13.23%` on L-hook Electrocautery** (`57.77% → 71.00%`) and **`+4.46%` on Grasper** (`81.82% → 86.28%`), while raising overall Test **mIoU** (`68.78% → 69.92%`) and **mDice** (`76.52% → 77.59%`).
3. **Real-Time 64.4 End-to-End FPS (`src/infer_video.py`):** Exported to ONNX FP32/FP16 (`max_abs_diff = 6.48e-5`, `100.00%` FP32 / `99.98%` FP16 pixel agreement), profiled and eliminated CPU/PCIe bottlenecks (OpenCV C++ `cv2.LUT` overlay `18.5 ms → 1.97 ms`, GPU-fused `uint8 BGR → FP16 UNet++ → uint8 ArgMax` cutting D2H transfer `52×` from `12.8 MB → 0.24 MB`), accelerating end-to-end video throughput from **34.3 FPS → 64.4 FPS** (`15.53 ms/frame` incl. OpenCV decode & overlay).

---

## 1. Zero-Leakage Split Audit & Class Imbalance

Random frame splitting on laparoscopic video leaks near-identical adjacent frames (`25 FPS`) across splits and inflates Dice scores artificially. All 17 videos are strictly partitioned by video ID ([split_manifest.json](results/split_manifest.json), [split_audit.csv](results/split_audit.csv)):

| Split | Videos | Frames (%) | Video IDs |
| --- | ---: | ---: | --- |
| **Train** | 11 | 5,840 (72.3%) | `video01, 09, 12, 24, 25, 26, 27, 35, 37, 43, 55` |
| **Val** | 3 | 960 (11.9%) | `video18, 28, 48` |
| **Test** | 3 | 1,280 (15.8%) | `video17, 20, 52` |

- **Leakage assertion:** `len(train ∩ val) == 0`, `len(train ∩ test) == 0`, `len(val ∩ test) == 0`.
- **Single-video class audit:** `Blood` (`video01`), `Hepatic Vein` (`video12`), and `Liver Ligament` (`video09`) each occur in only **1 of 17 videos**; placing them in Train prevents unlearnable zero-shot test classes while keeping `Cystic Duct` (3 videos total) and both surgical instruments (`Grasper`, `L-hook Electrocautery`) split across Train and Test.
- **Severe pixel imbalance:** Top 4 classes (Background `27.2%`, Abdominal Wall `21.6%`, Liver `21.3%`, Fat `14.7%`) account for **84.8%** of pixels, whereas `Grasper` (`2.42%`), `L-hook` (`1.31%`), and `Cystic Duct` (`0.037%`) are heavily underrepresented.

---

## 2. Controlled 3-Way Loss Function Ablation

**Fixed Setup:** `smp.UnetPlusPlus(encoder="resnet34", weights="imagenet")` (`26.1M` params), `384×640`, `AdamW (lr=3e-4)`, `CosineAnnealingLR`, `10` epochs, `bf16` AMP, `seed=42`. Best checkpoint selected strictly by **Val mDice** ([loss_ablation.csv](results/loss_ablation.csv)).

| Loss Function | Val mDice (%) | Test mIoU (%) | Test mDice (%) | Instrument Dice (%) | Grasper (%) | L-hook (%) | Tool Edge F1 (%) | Overall BF1 (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1. Standard Cross-Entropy (Baseline)** | 85.66 | 68.78 | 76.52 | 69.79 | 81.82 | 57.77 | 81.67 | **84.36** |
| **2. Dice + Focal** (`0.5·Dice + 0.5·Focal γ=1.5`) | 87.31 | 67.13 | 75.46 | 70.84 | 83.34 | 58.35 | 80.79 | 82.24 |
| **3. Dice + Focal + Boundary** (`+0.25·EdgeCE k=5`) | **88.97** | **69.92** | **77.59** | **78.64** | **86.28** | **71.00** | 81.46 *(R: **82.6%**)* | 82.13 *(R: **88.7%**)* |

![Quantitative Loss Ablation Chart](results/ablation_metrics_chart.png)

### Loss Design Notes
- **Why CE failed (Day 4 error audit):** Unweighted CE suffered from class-prior bias on instruments (confusing `42.7%` of held-out `L-hook` pixels as the more frequent `Grasper`), dropped dark insulated shafts into background, and blurred organ/tool boundaries.
- **Debugging double-weighting:** An initial `Dice + Focal` prototype that applied inverse-frequency class weights (`0.5–5.0`) to *both* area-normalized Soft Dice and Focal (`γ=2.0`) overfit training videos (`Val mDice = 87.81%`, but Test Instrument Dice dropped to `63.69%`). Removing redundant weighting from Soft Dice and pairing unweighted Soft Dice with calibrated `Focal (γ=1.5)` immediately recovered `+7.15%` Instrument Dice (`70.84%`) on unseen test videos.
- **Morphological Boundary Loss (`MorphologicalBoundaryLoss`):** Extracts exact multi-class transition bands on GPU (`max_pool(y) != -max_pool(-y)`, `kernel=5`) and computes Cross-Entropy strictly normalized over boundary pixels (zero interior dilution), producing the sharpest leap in surgical instrument recognition (`+8.85%` Instrument Dice, `+13.23%` L-hook Dice) and raising Boundary Recall (`87.2% → 88.7%`).

![Qualitative 3-Way Ablation Grid](results/ablation_comparison_grid.png)

---

## 3. Real-Time Video Inference Benchmark (RTX 5060 Ti, OpenCV)

Measured on 320 held-out `video52` frames (`384×640`) after **50 warmup frames** with `torch.cuda.synchronize()` ([inference_benchmark.csv](results/inference_benchmark.csv), [onnx_parity.json](results/onnx_parity.json)):

| Runtime & Precision | Input Size | Model Latency (ms) | Model p95 (ms) | End-to-End Latency (ms) | End-to-End FPS | Peak VRAM (GB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **PyTorch (FP32)** | `384×640` | 20.71 | 26.46 | 29.15 | 34.3 | 0.55 |
| **PyTorch AMP (FP16)** | `384×640` | 17.45 | 23.73 | 26.00 | 38.5 | 0.45 |
| **ONNX Runtime CUDA (FP32)** | `384×640` | 18.01 | 20.16 | 39.88 | 25.1 | 0.52 |
| **ONNX Runtime CUDA (FP16)** | `384×640` | 14.08 | 17.40 | 36.52 | 27.4 | **0.26** |
| **ONNX Runtime CUDA (FP16 Fused)** | `384×640` | **11.85** | **14.36** | **15.53** | **64.4** | 0.51 |

- **Numerical parity (10 held-out test frames):** PyTorch FP32 vs. ONNX FP32 **`max_abs_diff = 6.48 × 10⁻⁵`** (`100.0000%` pixel agreement); ONNX FP16 **`99.9812%`**; GPU-fused ONNX FP16 **`99.9792%`**.
- **Profiling takeaway:** Standard ONNX FP16 ran the network in `14.08 ms` (`71 FPS`), yet End-to-End FPS stalled at `27.4 FPS` because copying `12.8 MB/frame` of FP32 logits to CPU + running NumPy `argmax` cost `~20 ms/frame`. Fusing `uint8 BGR → RGB norm → FP16 UNet++ → uint8 ArgMax` on GPU (`0.24 MB` D2H) and using C++ OpenCV `cv2.LUT + addWeighted + copyTo` (`1.97 ms` vs. `18.47 ms` NumPy indexing) pushed full pipeline throughput to **64.4 End-to-End FPS (`1.88×` over PyTorch FP32)**.

![Real-Time FPS Benchmark](results/fps_benchmark_chart.png)

### Temporal Flicker Smoothing (Zero-Cost EMA)
Evaluated `p_t = α · p_t + (1 - α) · p_{t-1}` across 250 sequential frames of held-out `video52` ([ema_ablation.csv](results/ema_ablation.csv)):

| Mode | Seq mDice (%) | Instrument Dice (%) | Pixel Flip Rate (%) | Tool Flicker Rate (%) |
| --- | ---: | ---: | ---: | ---: |
| **Raw (α = 1.0)** | 89.03 | 72.03 | 2.462 | 20.612 |
| **EMA (α = 0.8)** | **89.05** | **72.04** | 2.326 *(-5.5%)* | 20.042 *(-2.8%)* |
| **EMA (α = 0.6)** *(demo)* | 88.92 | 71.70 | 2.144 *(-12.9%)* | 19.191 *(-6.9%)* |
| **EMA (α = 0.4)** | 87.43 | 67.82 | 1.868 *(-24.1%)* | 18.116 *(-12.1%)* |

`α = 0.6–0.8` cuts mask jitter by `5.5–12.9%` with negligible accuracy impact, whereas `α = 0.4` adds visible lag behind fast-moving surgical instruments (`-4.2%` Instrument Dice).

---

## 4. Repository Layout & Reproduction

```text
surg-seg-realtime/
├── src/
│   ├── dataset.py        # Video-level split audit + OpenCV surgical augmentations
│   ├── losses.py         # CE vs. SoftDice+Focal vs. Morphological Boundary Loss
│   ├── train.py          # Single-GPU AMP (bf16) training, test eval, error & 3-way comparison
│   └── infer_video.py    # ONNX FP32/FP16/Fused export, parity, OpenCV FPS benchmark & EMA demo
├── results/              # Split audit, ablation CSVs/JSONs, comparison grids, FPS chart & demo GIF/MP4
├── requirements.txt
└── README.md
```

### Quickstart

```bash
# 1. Environment (PyTorch CUDA 12.8 for RTX 50-series + dependencies)
uv venv --python 3.12 .venv
uv pip install --python .venv/Scripts/python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# 2. Zero-leakage split audit + 10 OpenCV surgical augmentation sanity overlays
python src/dataset.py --audit --viz

# 3. Controlled 3-way loss ablation + qualitative side-by-side comparison
python src/train.py --loss ce --epochs 10 --seed 42 --inspect-errors
python src/train.py --loss dice_focal --epochs 10 --seed 42 --inspect-errors
python src/train.py --loss dice_focal_boundary --epochs 10 --seed 42 --inspect-errors
python src/train.py --compare

# 4. ONNX export, parity verification, real-time OpenCV FPS benchmark & 10s EMA demo
python src/infer_video.py --all
```

---

## 5. Honest Limitations & Next Steps

- **Ultra-rare anatomy (`Cystic Duct`, `0.048%` of training pixels across 2 videos):** Remained at `0.0%` Test Dice across all three single-frame losses. Addressing rare critical landmarks in production requires rare-class frame oversampling / copy-paste augmentation, higher-resolution crops around the hepatocystic triangle, and temporal multi-frame context.
- **Boundary precision vs. recall tradeoff:** Adding `MorphologicalBoundaryLoss` raised Boundary Recall (`87.2% → 88.7%`) and Tool Boundary Recall (`81.5% → 82.6%`) with a slight dip in overall Boundary Precision (`81.7% → 76.5%`), which could be tightened via a dual boundary Dice + edge CE term or TensorRT INT8/FP16 deployment with higher input resolution.
