"""Real-time surgical segmentation inference: ONNX export, parity check, FP16 FPS benchmark, and EMA demo."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

# Ensure PyTorch's bundled CUDA/cuDNN DLLs are visible to onnxruntime-gpu on Windows
_TORCH_LIB = Path(torch.__file__).parent / "lib"
if _TORCH_LIB.is_dir():
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(_TORCH_LIB))
    os.environ["PATH"] = str(_TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")

import warnings
import onnx
import onnxruntime as ort
from onnxconverter_common import float16 as onnx_float16

from dataset import (
    CLASS_COLORS_RGB,
    CLASS_NAMES,
    IMAGENET_MEAN,
    IMAGENET_STD,
    INSTRUMENT_CLASS_IDS,
    NUM_CLASSES,
    discover_split_samples,
    load_watershed_mask,
    overlay_mask,
)
from train import build_model, summarize_metrics, update_confusion_matrix

# Fast BGR color table & C++ OpenCV 3-channel LUT for 9x faster overlay rendering
CLASS_COLORS_BGR: np.ndarray = CLASS_COLORS_RGB[:, ::-1].copy()
_LUT_BGR: np.ndarray = np.zeros((256, 1, 3), dtype=np.uint8)
_LUT_BGR[:NUM_CLASSES, 0, :] = CLASS_COLORS_BGR

# Precomputed constants for fast C++ cv2.dnn.blobFromImage preprocessing.
# Note: when swapRB=True, OpenCV swaps B/R BEFORE subtracting mean, so mean must be in RGB order.
_MEAN_RGB_255 = (float(IMAGENET_MEAN[0] * 255.0), float(IMAGENET_MEAN[1] * 255.0), float(IMAGENET_MEAN[2] * 255.0))
_INV_STD_NCHW = (1.0 / IMAGENET_STD).reshape(1, 3, 1, 1).astype(np.float32)


def preprocess_bgr_fast(frame_bgr: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """OpenCV C++ resize + blobFromImage (BGR->RGB + scale/mean + HWC->CHW) -> (1, 3, H, W) float32."""
    resized_bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    blob = cv2.dnn.blobFromImage(
        resized_bgr,
        scalefactor=1.0 / 255.0,
        mean=_MEAN_RGB_255,
        swapRB=True,
        crop=False,
    )
    blob *= _INV_STD_NCHW
    return blob, resized_bgr


def overlay_mask_bgr_fast(frame_bgr: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Fast C++ OpenCV LUT colorization + foreground-only overlay blending (~2 ms)."""
    color_bgr = cv2.LUT(cv2.merge([mask, mask, mask]), _LUT_BGR)
    blended = cv2.addWeighted(frame_bgr, 1.0 - alpha, color_bgr, alpha, 0.0)
    out = frame_bgr.copy()
    cv2.copyTo(blended, mask, out)
    return out


class FusedEnd2EndSurgicalNet(torch.nn.Module):
    """GPU-fused wrapper: uint8 BGR (H, W, 3) -> ImageNet norm -> UNet++ -> uint8 ArgMax mask (H, W).

    Eliminates CPU float32 normalization, CPU HWC->CHW transpose, CPU argmax, and reduces
    PCIe transfer by 4x on input (uint8 vs float32) and 52x on output (0.24 MB vs 12.8 MB).
    """

    def __init__(self, seg_model: torch.nn.Module) -> None:
        super().__init__()
        self.seg_model = seg_model
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1) * 255.0
        inv_std = (1.0 / (torch.tensor(IMAGENET_STD, dtype=torch.float32) * 255.0)).view(1, 3, 1, 1)
        self.register_buffer("mean_255", mean)
        self.register_buffer("inv_std_255", inv_std)

    def forward(self, bgr_hwc: torch.Tensor) -> torch.Tensor:
        # bgr_hwc: uint8 [H, W, 3] -> RGB float16 [1, 3, H, W] -> FP16 UNet++ -> uint8 [H, W]
        rgb = torch.flip(bgr_hwc, dims=[2]).permute(2, 0, 1).unsqueeze(0).to(self.mean_255.dtype)
        x = (rgb - self.mean_255) * self.inv_std_255
        logits = self.seg_model(x)
        return torch.argmax(logits, dim=1).squeeze(0).to(torch.uint8)


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over channel axis (axis=0 for [C, H, W])."""
    x = logits.astype(np.float32)
    x = x - np.max(x, axis=0, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=0, keepdims=True)


def create_ort_cuda_session(onnx_path: Path, use_tf32: bool = True) -> ort.InferenceSession:
    """Create an optimized ONNX Runtime GPU session and verify CUDA EP is active."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = [
        (
            "CUDAExecutionProvider",
            {
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "do_copy_in_default_stream": True,
                "use_tf32": int(use_tf32),
            },
        ),
        "CPUExecutionProvider",
    ]
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    active = sess.get_providers()
    if "CUDAExecutionProvider" not in active:
        raise RuntimeError(f"CUDAExecutionProvider failed to initialize! Active providers: {active}")
    return sess


def load_pytorch_model(
    ckpt_path: Path,
    arch: str = "unetplusplus",
    encoder: str = "resnet34",
    device: torch.device = torch.device("cuda"),
) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(arch=arch, encoder=encoder, encoder_weights=None, num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def export_and_verify_onnx(
    ckpt_path: Path,
    onnx_fp32_path: Path,
    onnx_fp16_path: Path,
    onnx_fp16_fused_path: Path,
    data_root: Path,
    results_dir: Path,
    height: int = 384,
    width: int = 640,
    arch: str = "unetplusplus",
    encoder: str = "resnet34",
) -> Dict[str, float]:
    """Day 9: Export best PyTorch checkpoint to ONNX FP32, FP16, and GPU-Fused FP16 & verify parity."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_pytorch_model(ckpt_path, arch=arch, encoder=encoder, device=device)
    onnx_fp32_path.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, height, width, device=device, dtype=torch.float32)

    print(f"Exporting PyTorch checkpoint -> {onnx_fp32_path} ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            model,
            dummy,
            str(onnx_fp32_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input"],
            output_names=["logits"],
            dynamo=False,
        )
    onnx_model = onnx.load(str(onnx_fp32_path))
    onnx.checker.check_model(onnx_model)
    fp32_mb = onnx_fp32_path.stat().st_size / (1024**2)
    print(f"  ONNX FP32 validated cleanly ({fp32_mb:.1f} MB)")

    print(f"Converting ONNX FP32 -> FP16 ({onnx_fp16_path}) ...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model_fp16 = onnx_float16.convert_float_to_float16(
            onnx_model,
            keep_io_types=True,
            disable_shape_infer=False,
        )
    onnx.save(model_fp16, str(onnx_fp16_path))
    fp16_mb = onnx_fp16_path.stat().st_size / (1024**2)
    print(f"  ONNX FP16 saved cleanly ({fp16_mb:.1f} MB)")

    # Export native FP16 GPU-fused deployment graph (uint8 BGR HWC -> FP16 norm + UNet++ + GPU ArgMax -> uint8 HW)
    print(f"Exporting GPU-fused ONNX FP16 -> {onnx_fp16_fused_path} ...")
    fused_wrapper = FusedEnd2EndSurgicalNet(copy.deepcopy(model)).to(device).half().eval()
    dummy_u8 = torch.randint(0, 255, (height, width, 3), device=device, dtype=torch.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            fused_wrapper,
            dummy_u8,
            str(onnx_fp16_fused_path),
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["bgr_uint8"],
            output_names=["mask_uint8"],
            dynamo=False,
        )
    onnx.checker.check_model(onnx.load(str(onnx_fp16_fused_path)))
    fused_mb = onnx_fp16_fused_path.stat().st_size / (1024**2)
    print(f"  GPU-fused ONNX FP16 validated cleanly ({fused_mb:.1f} MB)")

    # Verify strict IEEE-754 FP32 numerical parity (disable TF32 on both runtimes during parity check)
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    test_samples = discover_split_samples(data_root, "test")
    sample_indices = np.linspace(0, len(test_samples) - 1, 10, dtype=int)

    sess_fp32 = create_ort_cuda_session(onnx_fp32_path, use_tf32=False)
    sess_fp16 = create_ort_cuda_session(onnx_fp16_path, use_tf32=True)
    sess_fused = create_ort_cuda_session(onnx_fp16_fused_path, use_tf32=True)
    print(f"  ORT active providers: {sess_fp16.get_providers()}")

    fp32_max_diffs, fp32_mean_diffs, fp32_agrees = [], [], []
    fp16_max_diffs, fp16_mean_diffs, fp16_agrees = [], [], []
    fused_agrees = []

    with torch.no_grad():
        for idx in sample_indices:
            img_bgr = cv2.imread(test_samples[idx]["image_path"], cv2.IMREAD_COLOR)
            inp_np, resized_bgr = preprocess_bgr_fast(img_bgr, width, height)
            inp_t = torch.from_numpy(inp_np).to(device)

            pt_out = model(inp_t).cpu().numpy()
            pt_mask = pt_out.argmax(1)[0]
            ort32_out = sess_fp32.run(None, {"input": inp_np})[0]
            ort16_out = sess_fp16.run(None, {"input": inp_np})[0]
            fused_mask = sess_fused.run(None, {"bgr_uint8": resized_bgr})[0]

            diff32 = np.abs(pt_out - ort32_out)
            diff16 = np.abs(pt_out - ort16_out)
            fp32_max_diffs.append(float(diff32.max()))
            fp32_mean_diffs.append(float(diff32.mean()))
            fp32_agrees.append(float((pt_mask == ort32_out.argmax(1)[0]).mean()))

            fp16_max_diffs.append(float(diff16.max()))
            fp16_mean_diffs.append(float(diff16.mean()))
            fp16_agrees.append(float((pt_mask == ort16_out.argmax(1)[0]).mean()))
            fused_agrees.append(float((pt_mask == fused_mask).mean()))

    # Restore TF32 settings for subsequent speed benchmarks
    torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    torch.backends.cuda.matmul.allow_tf32 = prev_matmul_tf32

    parity = {
        "onnx_fp32_size_mb": round(fp32_mb, 2),
        "onnx_fp16_size_mb": round(fp16_mb, 2),
        "onnx_fp16_fused_size_mb": round(fused_mb, 2),
        "fp32_max_abs_diff": float(np.max(fp32_max_diffs)),
        "fp32_mean_abs_diff": float(np.mean(fp32_mean_diffs)),
        "fp32_argmax_agreement_pct": round(100.0 * float(np.mean(fp32_agrees)), 4),
        "fp16_max_abs_diff": float(np.max(fp16_max_diffs)),
        "fp16_mean_abs_diff": float(np.mean(fp16_mean_diffs)),
        "fp16_argmax_agreement_pct": round(100.0 * float(np.mean(fp16_agrees)), 4),
        "fp16_fused_argmax_agreement_pct": round(100.0 * float(np.mean(fused_agrees)), 4),
    }

    print("\n" + "=" * 72)
    print("ONNX NUMERICAL PARITY VERIFICATION (10 Held-Out Test Frames)")
    print("=" * 72)
    print(
        f"  PyTorch FP32 vs ONNX FP32      : max_abs_diff = {parity['fp32_max_abs_diff']:.6e} | "
        f"mean_abs_diff = {parity['fp32_mean_abs_diff']:.6e} | "
        f"pixel agreement = {parity['fp32_argmax_agreement_pct']:.4f}%"
    )
    print(
        f"  PyTorch FP32 vs ONNX FP16      : max_abs_diff = {parity['fp16_max_abs_diff']:.6e} | "
        f"mean_abs_diff = {parity['fp16_mean_abs_diff']:.6e} | "
        f"pixel agreement = {parity['fp16_argmax_agreement_pct']:.4f}%"
    )
    print(
        f"  PyTorch FP32 vs ONNX FP16 Fused: pixel agreement = {parity['fp16_fused_argmax_agreement_pct']:.4f}%"
    )
    assert parity["fp32_max_abs_diff"] < 1e-3, f"FP32 parity failed: {parity['fp32_max_abs_diff']}"
    assert parity["fp16_fused_argmax_agreement_pct"] > 99.5, (
        f"Fused FP16 parity unexpectedly low: {parity['fp16_fused_argmax_agreement_pct']}%"
    )
    print("  PARITY CHECK PASSED: max_abs_diff < 1e-3 and fused FP16 agreement > 99.5%")

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "onnx_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    return parity


def build_test_video_mp4(
    data_root: Path,
    video_out_path: Path,
    target_video_id: str = "video52",
    fps: float = 25.0,
    max_frames: int = 320,
) -> Tuple[Path, List[Dict[str, str]]]:
    """Assemble sequential held-out test frames into a real MP4 stream for cv2.VideoCapture."""
    samples = [s for s in discover_split_samples(data_root, "test") if s["video_id"] == target_video_id]
    if not samples:
        raise RuntimeError(f"No test frames found for {target_video_id}")

    # Pick clips containing active L-hook + Grasper surgery (clips where both instruments appear)
    clip_groups: Dict[str, List[Dict[str, str]]] = {}
    for s in samples:
        clip_groups.setdefault(s["clip_id"], []).append(s)

    # Prefer clips with rich tool activity by inspecting middle frame of each clip
    scored_clips: List[Tuple[int, str, List[Dict[str, str]]]] = []
    for cid, frames in clip_groups.items():
        mid_m = load_watershed_mask(frames[len(frames) // 2]["mask_path"])
        tool_score = int((mid_m == 9).sum() * 2 + (mid_m == 5).sum())
        scored_clips.append((tool_score, cid, frames))
    scored_clips.sort(key=lambda x: x[0], reverse=True)

    selected: List[Dict[str, str]] = []
    for _, _, frames in scored_clips:
        selected.extend(frames)
        if len(selected) >= max_frames:
            break
    selected = selected[:max_frames]

    first = cv2.imread(selected[0]["image_path"], cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    video_out_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_out_path), fourcc, fps, (w, h))
    for s in selected:
        writer.write(cv2.imread(s["image_path"], cv2.IMREAD_COLOR))
    writer.release()
    print(f"Built held-out surgical test stream: {video_out_path} ({len(selected)} frames @ {fps:.0f} FPS)")
    return video_out_path, selected


def _gpu_used_gb() -> float:
    """Return total currently allocated GPU memory in GB from CUDA driver."""
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024**3)


def benchmark_video_runtimes(
    video_path: Path,
    ckpt_path: Path,
    onnx_fp32_path: Path,
    onnx_fp16_path: Path,
    onnx_fp16_fused_path: Path,
    results_dir: Path,
    height: int = 384,
    width: int = 640,
    warmup_frames: int = 50,
    arch: str = "unetplusplus",
    encoder: str = "resnet34",
) -> pd.DataFrame:
    """Day 10: Benchmark PyTorch FP32/FP16 vs ONNX Runtime CUDA FP32/FP16 & GPU-Fused FP16."""
    device = torch.device("cuda")
    rows: List[Dict[str, object]] = []

    def _run_pytorch_bench(label: str, use_fp16: bool) -> Dict[str, object]:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        model = load_pytorch_model(ckpt_path, arch=arch, encoder=encoder, device=device)
        if use_fp16:
            model = model.to(memory_format=torch.channels_last)

        # Warmup (Sanity Check #2: 50 dummy frames + cuda.synchronize)
        dummy = torch.randn(1, 3, height, width, device=device)
        if use_fp16:
            dummy = dummy.to(memory_format=torch.channels_last)
        with torch.no_grad():
            for _ in range(warmup_frames):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    _ = model(dummy)
        torch.cuda.synchronize()

        cap = cv2.VideoCapture(str(video_path))
        model_ms: List[float] = []
        e2e_ms: List[float] = []

        with torch.no_grad():
            while True:
                t_e2e_0 = time.perf_counter()
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                inp_np, resized_bgr = preprocess_bgr_fast(frame_bgr, width, height)
                inp_t = torch.from_numpy(inp_np).to(device, non_blocking=False)
                if use_fp16:
                    inp_t = inp_t.to(memory_format=torch.channels_last)

                torch.cuda.synchronize()
                t_m0 = time.perf_counter()
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_fp16):
                    logits = model(inp_t)
                    pred = logits.argmax(dim=1)[0].to(torch.uint8)
                torch.cuda.synchronize()
                t_m1 = time.perf_counter()

                pred_np = pred.cpu().numpy()
                _ = overlay_mask_bgr_fast(resized_bgr, pred_np, alpha=0.45)
                t_e2e_1 = time.perf_counter()

                model_ms.append((t_m1 - t_m0) * 1000.0)
                e2e_ms.append((t_e2e_1 - t_e2e_0) * 1000.0)

        cap.release()
        peak_vram_gb = torch.cuda.max_memory_reserved() / (1024**3)
        del model
        gc.collect()
        torch.cuda.empty_cache()

        mean_m = float(np.mean(model_ms))
        p95_m = float(np.percentile(model_ms, 95))
        mean_e2e = float(np.mean(e2e_ms))
        return {
            "runtime": label,
            "input_size": f"{height}x{width}",
            "frames_timed": len(model_ms),
            "model_latency_ms": round(mean_m, 2),
            "model_p95_ms": round(p95_m, 2),
            "model_fps": round(1000.0 / mean_m, 1),
            "e2e_latency_ms": round(mean_e2e, 2),
            "e2e_fps": round(1000.0 / mean_e2e, 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
        }

    def _run_ort_bench(label: str, onnx_path: Path, fused: bool = False) -> Dict[str, object]:
        gc.collect()
        torch.cuda.empty_cache()
        vram_before = _gpu_used_gb()

        sess = create_ort_cuda_session(onnx_path)
        if fused:
            dummy_in = {"bgr_uint8": np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)}
        else:
            dummy_in = {"input": np.random.randn(1, 3, height, width).astype(np.float32)}

        # Warmup (50 frames)
        for _ in range(warmup_frames):
            _ = sess.run(None, dummy_in)

        cap = cv2.VideoCapture(str(video_path))
        model_ms: List[float] = []
        e2e_ms: List[float] = []
        peak_vram_delta = max(0.0, _gpu_used_gb() - vram_before)

        while True:
            t_e2e_0 = time.perf_counter()
            ok, frame_bgr = cap.read()
            if not ok:
                break

            if fused:
                resized_bgr = cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
                t_m0 = time.perf_counter()
                pred_np = sess.run(None, {"bgr_uint8": resized_bgr})[0]
                t_m1 = time.perf_counter()
            else:
                inp_np, resized_bgr = preprocess_bgr_fast(frame_bgr, width, height)
                t_m0 = time.perf_counter()
                logits = sess.run(None, {"input": inp_np})[0]
                t_m1 = time.perf_counter()
                pred_np = logits[0].argmax(axis=0).astype(np.uint8)

            _ = overlay_mask_bgr_fast(resized_bgr, pred_np, alpha=0.45)
            t_e2e_1 = time.perf_counter()

            model_ms.append((t_m1 - t_m0) * 1000.0)
            e2e_ms.append((t_e2e_1 - t_e2e_0) * 1000.0)

        peak_vram_delta = max(peak_vram_delta, _gpu_used_gb() - vram_before)
        cap.release()
        del sess
        gc.collect()

        mean_m = float(np.mean(model_ms))
        p95_m = float(np.percentile(model_ms, 95))
        mean_e2e = float(np.mean(e2e_ms))
        return {
            "runtime": label,
            "input_size": f"{height}x{width}",
            "frames_timed": len(model_ms),
            "model_latency_ms": round(mean_m, 2),
            "model_p95_ms": round(p95_m, 2),
            "model_fps": round(1000.0 / mean_m, 1),
            "e2e_latency_ms": round(mean_e2e, 2),
            "e2e_fps": round(1000.0 / mean_e2e, 1),
            "peak_vram_gb": round(peak_vram_delta, 2),
        }

    print("\n" + "=" * 78)
    print(f"REAL-TIME VIDEO BENCHMARK (RTX 5060 Ti, {height}x{width}, {warmup_frames} warmup frames)")
    print("=" * 78)
    rows.append(_run_pytorch_bench("PyTorch (FP32)", use_fp16=False))
    rows.append(_run_pytorch_bench("PyTorch AMP (FP16)", use_fp16=True))
    rows.append(_run_ort_bench("ONNX CUDA (FP32)", onnx_fp32_path, fused=False))
    rows.append(_run_ort_bench("ONNX CUDA (FP16)", onnx_fp16_path, fused=False))
    rows.append(_run_ort_bench("ONNX CUDA (FP16 Fused)", onnx_fp16_fused_path, fused=True))

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "inference_benchmark.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved benchmark CSV -> {csv_path}")

    # Plot latency & End-to-End FPS comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.9), dpi=140)
    labels = df["runtime"].tolist()
    colors = ["#6c757d", "#4c9be8", "#5ab4ac", "#2b8cbe", "#1b9e77"]

    bars1 = ax1.bar(labels, df["model_latency_ms"], color=colors, edgecolor="white", width=0.56)
    max_lat = float(df["model_latency_ms"].max())
    for b, v in zip(bars1, df["model_latency_ms"]):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.2f} ms", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax1.axhline(16.67, color="#d95f02", linestyle="--", linewidth=1.3, label="60 FPS budget (16.7 ms)")
    ax1.set_ylim(0, max(max_lat * 1.24, 21.5))
    ax1.set_title("Model Latency (Lower is Better)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Latency (ms / frame)", fontweight="bold")
    ax1.tick_params(axis="x", rotation=16)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    bars2 = ax2.bar(labels, df["e2e_fps"], color=colors, edgecolor="white", width=0.56)
    max_fps = float(df["e2e_fps"].max())
    for b, v in zip(bars2, df["e2e_fps"]):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f} FPS", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.axhline(60.0, color="#d95f02", linestyle="--", linewidth=1.3, label="60 FPS real-time target")
    ax2.axhline(30.0, color="#7570b3", linestyle=":", linewidth=1.2, label="30 FPS endoscopic floor")
    ax2.set_ylim(0, max(max_fps * 1.24, 72.0))
    ax2.set_title("End-to-End Video FPS (Decode + Pre + GPU + Overlay)", fontsize=11.5, fontweight="bold")
    ax2.set_ylabel("Frames / Second (FPS)", fontweight="bold")
    ax2.tick_params(axis="x", rotation=16)
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Real-Time Surgical Segmentation Benchmark on RTX 5060 Ti (UNet++ ResNet34, {height}x{width})",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    chart_path = results_dir / "fps_benchmark_chart.png"
    fig.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved FPS benchmark chart -> {chart_path}")
    return df


def _draw_legend_strip(width: int, height: int = 34) -> np.ndarray:
    """Render a compact dark legend bar for key surgical classes."""
    bar = np.full((height, width, 3), 18, dtype=np.uint8)
    legend_classes = [1, 2, 4, 10, 5, 9, 3]  # Wall, Liver, Fat, Gallbladder, Grasper, L-hook, GI
    x = 14
    for cid in legend_classes:
        bgr = tuple(int(v) for v in CLASS_COLORS_BGR[cid])
        cv2.rectangle(bar, (x, 10), (x + 14, 24), bgr, -1)
        cv2.rectangle(bar, (x, 10), (x + 14, 24), (220, 220, 220), 1)
        name = CLASS_NAMES[cid].replace("Gastrointestinal Tract", "GI Tract").replace("L-hook Electrocautery", "L-hook")
        cv2.putText(bar, name, (x + 20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1, cv2.LINE_AA)
        x += 20 + len(name) * 9 + 18
        if x > width - 80:
            break
    return bar


def evaluate_ema_and_render_demo(
    onnx_fp16_path: Path,
    selected_samples: List[Dict[str, str]],
    results_dir: Path,
    e2e_fps_measured: float,
    model_ms_measured: float,
    height: int = 384,
    width: int = 640,
    demo_frames: int = 250,
    demo_fps: float = 25.0,
    chosen_alpha: float = 0.6,
) -> pd.DataFrame:
    """Day 11: Evaluate zero-cost EMA smoothing across consecutive frames and render 10s MP4 + GIF."""
    sess = create_ort_cuda_session(onnx_fp16_path)
    seq = selected_samples[:demo_frames]

    # Pre-run ONNX FP16 once across the sequence to capture logits & resized BGR frames
    frames_bgr: List[np.ndarray] = []
    gt_masks: List[np.ndarray] = []
    probs_seq: List[np.ndarray] = []
    clip_ids: List[str] = []

    for rec in seq:
        img_bgr = cv2.imread(rec["image_path"], cv2.IMREAD_COLOR)
        inp_np, resized_bgr = preprocess_bgr_fast(img_bgr, width, height)
        logits = sess.run(None, {"input": inp_np})[0][0]
        probs = softmax_logits(logits)
        gt_m = cv2.resize(load_watershed_mask(rec["mask_path"]), (width, height), interpolation=cv2.INTER_NEAREST)

        frames_bgr.append(resized_bgr)
        gt_masks.append(gt_m)
        probs_seq.append(probs)
        clip_ids.append(rec["clip_id"])

    # Sweep EMA alpha values to verify flicker reduction vs. lag/accuracy tradeoff
    alphas = [1.0, 0.8, 0.6, 0.4]
    ema_rows: List[Dict[str, object]] = []
    preds_by_alpha: Dict[float, List[np.ndarray]] = {}

    for alpha in alphas:
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        flip_rates: List[float] = []
        tool_flip_rates: List[float] = []
        consec_ious: List[float] = []

        p_ema: np.ndarray | None = None
        prev_pred: np.ndarray | None = None
        prev_clip: str | None = None
        preds_list: List[np.ndarray] = []

        for t, (probs, gt_m, cid) in enumerate(zip(probs_seq, gt_masks, clip_ids)):
            # Reset EMA at clip boundary so separate surgical segments don't bleed across cuts
            if p_ema is None or cid != prev_clip:
                p_ema = probs.copy()
                prev_pred = None
            else:
                p_ema = alpha * probs + (1.0 - alpha) * p_ema

            pred_m = p_ema.argmax(axis=0).astype(np.uint8)
            preds_list.append(pred_m)
            update_confusion_matrix(cm, pred_m, gt_m)

            if prev_pred is not None:
                flip_rates.append(float((pred_m != prev_pred).mean()))
                tool_union = np.isin(pred_m, INSTRUMENT_CLASS_IDS) | np.isin(prev_pred, INSTRUMENT_CLASS_IDS)
                if tool_union.any():
                    tool_flip_rates.append(float(((pred_m != prev_pred) & tool_union).sum() / tool_union.sum()))
                inter = float((pred_m == prev_pred).sum())
                consec_ious.append(inter / pred_m.size)

            prev_pred = pred_m
            prev_clip = cid

        preds_by_alpha[alpha] = preds_list
        m = summarize_metrics(cm, (1, 1, 1, 1))
        ema_rows.append(
            {
                "alpha": alpha,
                "mode": "Raw (No EMA)" if alpha == 1.0 else f"EMA (alpha={alpha})",
                "seq_mDice_pct": round(100.0 * m["mDice"], 2),
                "seq_inst_dice_pct": round(100.0 * m["instrument_dice"], 2),
                "pixel_flip_rate_pct": round(100.0 * float(np.mean(flip_rates)), 3),
                "tool_flicker_rate_pct": round(100.0 * float(np.mean(tool_flip_rates)), 3),
                "consec_agreement_pct": round(100.0 * float(np.mean(consec_ious)), 2),
            }
        )

    ema_df = pd.DataFrame(ema_rows)
    print("\n" + "=" * 78)
    print("TEMPORAL EMA SMOOTHING CHECK (250 Sequential Held-Out Test Frames, video52)")
    print("=" * 78)
    print(ema_df.to_string(index=False))
    ema_csv = results_dir / "ema_ablation.csv"
    ema_df.to_csv(ema_csv, index=False)
    print(f"Saved EMA ablation CSV -> {ema_csv}")

    # Render crisp 10-second side-by-side MP4 (Raw ONNX FP16 vs EMA-Smoothed ONNX FP16)
    raw_preds = preds_by_alpha[1.0]
    ema_preds = preds_by_alpha[chosen_alpha]

    # Output panel: side-by-side 2 * 480x288 (960x288) + 34px legend -> 960x322 (clean & compact!)
    pw, ph = 480, 288
    legend = _draw_legend_strip(pw * 2, height=34)
    out_w, out_h = pw * 2, ph + 34

    mp4_path = results_dir / "surgical_seg_realtime_demo.mp4"
    writer = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), demo_fps, (out_w, out_h))
    gif_frames: List[Image.Image] = []

    raw_flicker = float(ema_df.loc[ema_df["alpha"] == 1.0, "tool_flicker_rate_pct"].iloc[0])
    ema_flicker = float(ema_df.loc[ema_df["alpha"] == chosen_alpha, "tool_flicker_rate_pct"].iloc[0])
    flicker_drop = 100.0 * (raw_flicker - ema_flicker) / max(raw_flicker, 1e-6)

    for idx in range(len(seq)):
        ov_raw = cv2.resize(overlay_mask_bgr_fast(frames_bgr[idx], raw_preds[idx], alpha=0.45), (pw, ph))
        ov_ema = cv2.resize(overlay_mask_bgr_fast(frames_bgr[idx], ema_preds[idx], alpha=0.45), (pw, ph))

        # Top translucent HUD bars
        cv2.rectangle(ov_raw, (0, 0), (pw, 28), (15, 15, 15), -1)
        cv2.putText(
            ov_raw,
            f"Raw ONNX FP16 | {model_ms_measured:.1f}ms | {e2e_fps_measured:.0f} E2E FPS",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        cv2.rectangle(ov_ema, (0, 0), (pw, 28), (15, 38, 28), -1)
        cv2.putText(
            ov_ema,
            f"EMA Smoothed (a={chosen_alpha}) | -{flicker_drop:.0f}% Tool Flicker",
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (150, 255, 180),
            1,
            cv2.LINE_AA,
        )

        canvas = np.vstack([np.hstack([ov_raw, ov_ema]), legend])
        writer.write(canvas)

        # Sample every 3rd frame for a smooth, lightweight (~8.3 FPS) GitHub README GIF
        if idx % 3 == 0:
            gif_rgb = cv2.cvtColor(cv2.resize(canvas, (768, int(out_h * 768 / out_w))), cv2.COLOR_BGR2RGB)
            gif_frames.append(Image.fromarray(gif_rgb))

    writer.release()

    gif_path = results_dir / "surgical_seg_realtime_demo.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=int(1000 / (demo_fps / 3.0)),
        loop=0,
        optimize=True,
    )
    # Save a single representative preview frame PNG for quick inspection
    preview_path = results_dir / "demo_frame_preview.png"
    gif_frames[len(gif_frames) // 2].save(preview_path)

    print(f"Saved 10s real-time MP4 -> {mp4_path} ({mp4_path.stat().st_size / (1024**2):.2f} MB)")
    print(f"Saved README GIF demo   -> {gif_path} ({gif_path.stat().st_size / (1024**2):.2f} MB)")
    return ema_df


def main() -> None:
    parser = argparse.ArgumentParser(description="ONNX export, FP16 video benchmark, and EMA demo")
    parser.add_argument("--data-root", type=Path, default=Path("data/CholecSeg8k"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/unetplusplus_resnet34_dice_focal_boundary_best.pt"),
    )
    parser.add_argument("--onnx-fp32", type=Path, default=Path("checkpoints/unetplusplus_resnet34_fp32.onnx"))
    parser.add_argument("--onnx-fp16", type=Path, default=Path("checkpoints/unetplusplus_resnet34_fp16.onnx"))
    parser.add_argument("--onnx-fp16-fused", type=Path, default=Path("checkpoints/unetplusplus_resnet34_fp16_fused.onnx"))
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--ema-alpha", type=float, default=0.6)
    parser.add_argument("--export", action="store_true", help="Export PyTorch -> ONNX FP32/FP16 & check parity")
    parser.add_argument("--benchmark", action="store_true", help="Run OpenCV video FPS benchmark")
    parser.add_argument("--demo", action="store_true", help="Evaluate EMA smoothing & render 10s MP4 + GIF")
    parser.add_argument("--all", action="store_true", help="Run export, benchmark, and EMA demo end-to-end")
    args = parser.parse_args()

    run_export = args.export or args.all
    run_bench = args.benchmark or args.all
    run_demo = args.demo or args.all
    if not (run_export or run_bench or run_demo):
        run_export = run_bench = run_demo = True

    if run_export:
        export_and_verify_onnx(
            ckpt_path=args.checkpoint,
            onnx_fp32_path=args.onnx_fp32,
            onnx_fp16_path=args.onnx_fp16,
            onnx_fp16_fused_path=args.onnx_fp16_fused,
            data_root=args.data_root,
            results_dir=args.results_dir,
            height=args.height,
            width=args.width,
        )

    video_mp4 = args.results_dir / "test_video52_input.mp4"
    selected_samples: List[Dict[str, str]] = []
    if run_bench or run_demo:
        video_mp4, selected_samples = build_test_video_mp4(
            args.data_root, video_mp4, target_video_id="video52", fps=25.0, max_frames=320
        )

    e2e_fps_measured = 0.0
    model_ms_measured = 0.0
    if run_bench:
        bench_df = benchmark_video_runtimes(
            video_path=video_mp4,
            ckpt_path=args.checkpoint,
            onnx_fp32_path=args.onnx_fp32,
            onnx_fp16_path=args.onnx_fp16,
            onnx_fp16_fused_path=args.onnx_fp16_fused,
            results_dir=args.results_dir,
            height=args.height,
            width=args.width,
            warmup_frames=args.warmup,
        )
        fp16_row = bench_df.loc[bench_df["runtime"] == "ONNX CUDA (FP16 Fused)"].iloc[0]
        e2e_fps_measured = float(fp16_row["e2e_fps"])
        model_ms_measured = float(fp16_row["model_latency_ms"])

    if run_demo:
        if e2e_fps_measured == 0.0 and (args.results_dir / "inference_benchmark.csv").exists():
            bdf = pd.read_csv(args.results_dir / "inference_benchmark.csv")
            fp16_row = bdf.loc[bdf["runtime"] == "ONNX CUDA (FP16 Fused)"].iloc[0]
            e2e_fps_measured = float(fp16_row["e2e_fps"])
            model_ms_measured = float(fp16_row["model_latency_ms"])

        evaluate_ema_and_render_demo(
            onnx_fp16_path=args.onnx_fp16,
            selected_samples=selected_samples,
            results_dir=args.results_dir,
            e2e_fps_measured=e2e_fps_measured,
            model_ms_measured=model_ms_measured,
            height=args.height,
            width=args.width,
            demo_frames=250,
            demo_fps=25.0,
            chosen_alpha=args.ema_alpha,
        )


if __name__ == "__main__":
    main()
