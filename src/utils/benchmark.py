"""Hardware profiling, FPS/latency telemetry, VRAM/RAM tracking, and RTX 3080 Ti projection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import os
import platform
import threading
import time

import cv2
import numpy as np
import psutil

# Reference GPU specs for Roofline scaling (public NVIDIA official specs)
KNOWN_GPU_SPECS: Dict[str, Dict[str, float]] = {
    "RTX 3080 Ti": {"fp32_tflops": 34.1, "bw_gbps": 912.4},
    "RTX 3080": {"fp32_tflops": 29.8, "bw_gbps": 760.3},
    "RTX 3060": {"fp32_tflops": 12.7, "bw_gbps": 360.0},
    "RTX 3070": {"fp32_tflops": 20.3, "bw_gbps": 448.0},
    "RTX 4060": {"fp32_tflops": 15.1, "bw_gbps": 272.0},
    "RTX 4070": {"fp32_tflops": 29.1, "bw_gbps": 504.2},
    "RTX 4090": {"fp32_tflops": 82.6, "bw_gbps": 1008.0},
    "Tesla T4": {"fp32_tflops": 8.1, "bw_gbps": 300.0},
    "T4": {"fp32_tflops": 8.1, "bw_gbps": 300.0},
    "L4": {"fp32_tflops": 30.3, "bw_gbps": 300.0},
    "A100": {"fp32_tflops": 19.5, "bw_gbps": 1555.0},
}

# Published Ultralytics T4 TensorRT FP16 inference latency @ 640x640 (docs.ultralytics.com)
ULTRALYTICS_T4_TRT_FP16_MS: Dict[str, float] = {
    "yolov8n": 1.47,
    "yolov8s": 2.66,
    "yolo11n": 1.50,
    "yolo11s": 2.50,
    "yolo11m": 4.70,
    "rtdetr-l": 9.80,
}


def _try_import_pynvml():
    try:
        import pynvml

        return pynvml
    except ImportError:
        return None


def collect_hardware_info() -> Dict[str, Any]:
    """Collect reproducible host hardware, OS, CUDA, and library version metadata."""
    vm = psutil.virtual_memory()
    os_str = platform.platform()
    cpu_name = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        try:
            import sys as _sys

            if hasattr(_sys, "getwindowsversion") and _sys.getwindowsversion().build >= 22000:
                if os_str.startswith("Windows-10-"):
                    os_str = os_str.replace("Windows-10-", "Windows-11-", 1)
        except Exception:
            pass
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val and str(val).strip():
                    cpu_name = str(val).strip()
        except Exception:
            pass

    info: Dict[str, Any] = {
        "os": os_str,
        "python_version": platform.python_version(),
        "cpu_processor": cpu_name,
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_threads": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "cuda_available": False,
        "gpu_name": "None (CPU-only)",
        "gpu_vram_total_mb": 0.0,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu_driver_version": None,
        "torch_version": None,
    }

    try:
        import torch

        info["torch_version"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = props.name
            info["gpu_vram_total_mb"] = round(props.total_memory / (1024**2), 1)
            info["cuda_version"] = torch.version.cuda
            info["cudnn_version"] = torch.backends.cudnn.version()
    except ImportError:
        pass

    pynvml = _try_import_pynvml()
    if pynvml is not None:
        try:
            pynvml.nvmlInit()
            driver = pynvml.nvmlSystemGetDriverVersion()
            info["gpu_driver_version"] = (
                driver.decode("utf-8") if isinstance(driver, bytes) else str(driver)
            )
            pynvml.nvmlShutdown()
        except Exception:
            pass

    return info


def project_to_rtx3080ti(
    model_name: str,
    measured_inf_ms: float,
    measured_cpu_overhead_ms: float,
    hardware_info: Dict[str, Any],
    ref_cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Estimate performance on Intel Core i9 Gen 12 + NVIDIA RTX 3080 Ti using Roofline scaling.

    Always returns explicitly tagged [ESTIMATED] values and cites its exact scaling basis.
    """
    ref = ref_cfg or {}
    ref_tflops = float(ref.get("fp32_tflops", 34.1))
    ref_bw = float(ref.get("memory_bw_gbps", 912.4))
    t0_ms = float(ref.get("kernel_launch_overhead_ms", 0.45))
    alpha = float(ref.get("bw_weight", 0.65))

    gpu_name = str(hardware_info.get("gpu_name", ""))
    cuda_available = bool(hardware_info.get("cuda_available", False))

    if cuda_available:
        matched_spec = None
        for key, spec in KNOWN_GPU_SPECS.items():
            if key.lower() in gpu_name.lower():
                matched_spec = (key, spec)
                break

        if matched_spec is not None:
            key, spec = matched_spec
            if key == "RTX 3080 Ti":
                est_inf_ms = measured_inf_ms
                basis = "Direct measurement on reference RTX 3080 Ti."
            else:
                scale = alpha * (spec["bw_gbps"] / ref_bw) + (1.0 - alpha) * (
                    spec["fp32_tflops"] / ref_tflops
                )
                est_inf_ms = t0_ms + max(0.0, measured_inf_ms - t0_ms) * scale
                basis = (
                    f"Roofline scaling from measured {key} "
                    f"(BW={spec['bw_gbps']} GB/s, FP32={spec['fp32_tflops']} TFLOPS) "
                    f"to RTX 3080 Ti (BW={ref_bw} GB/s, FP32={ref_tflops} TFLOPS)."
                )
            est_e2e_ms = est_inf_ms + min(measured_cpu_overhead_ms, 2.5)
            return {
                "tag": "ESTIMATED — Roofline Projection",
                "target_hardware": "Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)",
                "basis": basis,
                "estimated_inference_ms": round(est_inf_ms, 2),
                "estimated_inference_fps": round(1000.0 / max(est_inf_ms, 0.1), 1),
                "estimated_e2e_fps_single_stream": round(1000.0 / max(est_e2e_ms, 0.1), 1),
            }

    # CPU-only local machine: anchor on published Ultralytics T4 TRT FP16 latency, never blind CPU->GPU multiplier
    norm_name = model_name.lower().replace("_", "-")
    t4_ms = ULTRALYTICS_T4_TRT_FP16_MS.get(norm_name)
    if t4_ms is not None:
        t4_spec = KNOWN_GPU_SPECS["Tesla T4"]
        scale = alpha * (t4_spec["bw_gbps"] / ref_bw) + (1.0 - alpha) * (
            t4_spec["fp32_tflops"] / ref_tflops
        )
        est_inf_ms = t0_ms + max(0.0, t4_ms - t0_ms) * scale
        # Conservative ±20% band + ~2.0 ms NVDEC/preprocess/postprocess on i9-12th
        low_inf_ms = est_inf_ms * 0.85
        high_inf_ms = est_inf_ms * 1.25
        e2e_conservative_ms = high_inf_ms + 2.0
        return {
            "tag": "ESTIMATED — Roofline Projection (from Published T4 TRT FP16 Reference)",
            "target_hardware": "Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)",
            "basis": (
                f"Local host is CPU-only; anchored on Ultralytics published T4 TRT FP16 latency "
                f"for {model_name} ({t4_ms:.2f} ms @ 640px) scaled to RTX 3080 Ti via Roofline model "
                f"(+2.0 ms NVDEC/post-process overhead)."
            ),
            "estimated_inference_ms_range": [round(low_inf_ms, 2), round(high_inf_ms, 2)],
            "estimated_inference_fps_range": [
                round(1000.0 / max(high_inf_ms, 0.1), 1),
                round(1000.0 / max(low_inf_ms, 0.1), 1),
            ],
            "estimated_e2e_fps_conservative": round(1000.0 / max(e2e_conservative_ms, 0.1), 1),
        }

    return {
        "tag": "NOT_APPLICABLE",
        "target_hardware": "Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)",
        "basis": f"Model '{model_name}' runs on CPU backend (classical OpenCV); GPU Roofline projection omitted.",
    }


class BenchmarkTracker:
    """Measures stage-wise latency, FPS, GPU utilization %, peak VRAM, and RAM RSS."""

    def __init__(
        self,
        warmup_frames: int = 15,
        gpu_poll_interval_sec: float = 0.20,
        gpu_index: int = 0,
    ) -> None:
        self.warmup_frames = max(0, int(warmup_frames))
        self.gpu_poll_interval_sec = max(0.05, float(gpu_poll_interval_sec))
        self.gpu_index = int(gpu_index)

        self._process = psutil.Process(os.getpid())
        self._baseline_ram_mb: float = 0.0
        self._peak_ram_mb: float = 0.0
        self._cpu_samples: List[float] = []
        self._gpu_util_samples: List[float] = []
        self._nvml_vram_samples_mb: List[float] = []

        self.decode_ms: List[float] = []
        self.preprocess_ms: List[float] = []
        self.inference_ms: List[float] = []
        self.postprocess_ms: List[float] = []
        self.total_frame_ms: List[float] = []

        self._frame_counter: int = 0
        self._wall_start: float = 0.0
        self._wall_end: float = 0.0
        self._stop_event = threading.Event()
        self._poll_thread: Optional[threading.Thread] = None
        self._nvml_handle: Any = None
        self._pynvml: Any = None

    def start(self) -> None:
        self._baseline_ram_mb = self._process.memory_info().rss / (1024**2)
        self._peak_ram_mb = self._baseline_ram_mb
        self._process.cpu_percent(interval=None)

        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.gpu_index)
        except ImportError:
            pass

        pynvml = _try_import_pynvml()
        if pynvml is not None:
            try:
                pynvml.nvmlInit()
                self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
                self._pynvml = pynvml
            except Exception:
                self._nvml_handle = None
                self._pynvml = None

        self._stop_event.clear()
        self._poll_thread = threading.Thread(target=self._poll_resources, daemon=True)
        self._poll_thread.start()
        self._wall_start = time.perf_counter()

    def _poll_resources(self) -> None:
        pid = os.getpid()
        while not self._stop_event.is_set():
            try:
                rss_mb = self._process.memory_info().rss / (1024**2)
                if rss_mb > self._peak_ram_mb:
                    self._peak_ram_mb = rss_mb
                self._cpu_samples.append(self._process.cpu_percent(interval=None))
            except Exception:
                pass

            if self._nvml_handle is not None and self._pynvml is not None:
                try:
                    util = self._pynvml.nvmlDeviceGetUtilizationRates(self._nvml_handle)
                    self._gpu_util_samples.append(float(util.gpu))
                    procs = self._pynvml.nvmlDeviceGetComputeRunningProcesses(self._nvml_handle)
                    for p in procs:
                        if p.pid == pid and getattr(p, "usedGpuMemory", None):
                            self._nvml_vram_samples_mb.append(p.usedGpuMemory / (1024**2))
                except Exception:
                    pass

            self._stop_event.wait(self.gpu_poll_interval_sec)

    @staticmethod
    def sync_cuda() -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except ImportError:
            pass

    def record_frame(
        self,
        decode_ms: float,
        preprocess_ms: float,
        inference_ms: float,
        postprocess_ms: float,
    ) -> None:
        self._frame_counter += 1
        if self._frame_counter <= self.warmup_frames:
            return
        self.decode_ms.append(float(decode_ms))
        self.preprocess_ms.append(float(preprocess_ms))
        self.inference_ms.append(float(inference_ms))
        self.postprocess_ms.append(float(postprocess_ms))
        self.total_frame_ms.append(
            float(decode_ms + preprocess_ms + inference_ms + postprocess_ms)
        )

    def stop(self) -> None:
        self._wall_end = time.perf_counter()
        self._stop_event.set()
        if self._poll_thread is not None:
            self._poll_thread.join(timeout=1.0)
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
            self._pynvml = None
            self._nvml_handle = None

    def summarize(
        self,
        model_name: str,
        ref_cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        hw = collect_hardware_info()

        def _stats(vals: List[float]) -> Dict[str, float]:
            if not vals:
                return {"mean_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
            arr = np.asarray(vals, dtype=np.float64)
            return {
                "mean_ms": round(float(np.mean(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "p99_ms": round(float(np.percentile(arr, 99)), 3),
            }

        inf_stats = _stats(self.inference_ms)
        e2e_stats = _stats(self.total_frame_ms)
        dec_stats = _stats(self.decode_ms)
        pre_stats = _stats(self.preprocess_ms)
        post_stats = _stats(self.postprocess_ms)

        inf_fps = round(1000.0 / inf_stats["mean_ms"], 2) if inf_stats["mean_ms"] > 0 else 0.0
        e2e_fps = round(1000.0 / e2e_stats["mean_ms"], 2) if e2e_stats["mean_ms"] > 0 else 0.0

        torch_peak_vram_mb = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                torch_peak_vram_mb = round(
                    torch.cuda.max_memory_allocated(self.gpu_index) / (1024**2), 2
                )
        except ImportError:
            pass

        nvml_peak_vram_mb = (
            round(max(self._nvml_vram_samples_mb), 2) if self._nvml_vram_samples_mb else 0.0
        )
        mean_gpu_util = (
            round(float(np.mean(self._gpu_util_samples)), 2) if self._gpu_util_samples else None
        )
        peak_gpu_util = (
            round(float(np.max(self._gpu_util_samples)), 2) if self._gpu_util_samples else None
        )

        cpu_overhead_ms = dec_stats["mean_ms"] + pre_stats["mean_ms"] + post_stats["mean_ms"]
        projection = project_to_rtx3080ti(
            model_name=model_name,
            measured_inf_ms=inf_stats["mean_ms"],
            measured_cpu_overhead_ms=cpu_overhead_ms,
            hardware_info=hw,
            ref_cfg=ref_cfg,
        )

        return {
            "measurement_tag": "MEASURED — Local Host Execution",
            "hardware_environment": hw,
            "frames_processed_total": self._frame_counter,
            "frames_benchmarked_post_warmup": len(self.total_frame_ms),
            "warmup_frames_excluded": self.warmup_frames,
            "wall_time_sec": round(max(0.0, self._wall_end - self._wall_start), 3),
            "throughput": {
                "inference_fps": inf_fps,
                "end_to_end_fps": e2e_fps,
            },
            "latency_ms": {
                "decode": dec_stats,
                "preprocess": pre_stats,
                "inference": inf_stats,
                "postprocess": post_stats,
                "end_to_end": e2e_stats,
            },
            "memory_and_utilization": {
                "ram_baseline_mb": round(self._baseline_ram_mb, 2),
                "ram_peak_rss_mb": round(self._peak_ram_mb, 2),
                "ram_delta_mb": round(max(0.0, self._peak_ram_mb - self._baseline_ram_mb), 2),
                "cpu_util_mean_pct": (
                    round(float(np.mean(self._cpu_samples)), 2) if self._cpu_samples else 0.0
                ),
                "gpu_vram_torch_peak_mb": torch_peak_vram_mb,
                "gpu_vram_nvml_peak_mb": nvml_peak_vram_mb,
                "gpu_util_mean_pct": mean_gpu_util,
                "gpu_util_peak_pct": peak_gpu_util,
            },
            "reference_hardware_projection": projection,
        }

    @staticmethod
    def save_json(summary: Dict[str, Any], output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        return out
