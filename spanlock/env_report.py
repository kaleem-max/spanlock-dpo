"""Zero-crash hardware and runtime environment inspector."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import subprocess
from typing import Any


def _detect_ram_gb() -> float | None:
    """Read total physical RAM without third-party dependencies."""
    system = platform.system()
    try:
        if system == "Linux" and os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024 * 1024), 2)
        elif system == "Windows":
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024**3), 2)
        elif system == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
            return round(int(out) / (1024**3), 2)
    except Exception:
        return None
    return None


def collect_env_report() -> dict[str, Any]:
    """Return a JSON-serializable summary of CPU, RAM, PyTorch, ROCm/CUDA, and SDPA."""
    report: dict[str, Any] = {
        "python_version": platform.python_version(),
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "cpu_cores_logical": os.cpu_count() or 1,
        "ram_gb": _detect_ram_gb(),
        "torch_installed": False,
        "torch_version": None,
        "cuda_version": None,
        "rocm_hip_version": None,
        "accelerator_backend": "cpu",
        "gpu_count": 0,
        "devices": [],
        "sdpa_available": False,
        "rocm_fa_impl_env": os.environ.get("ROCM_FA_IMPL"),
    }

    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return report

    report["torch_installed"] = True
    report["torch_version"] = getattr(torch, "__version__", None)
    cuda_ver = getattr(torch.version, "cuda", None)
    hip_ver = getattr(torch.version, "hip", None)
    report["cuda_version"] = cuda_ver
    report["rocm_hip_version"] = hip_ver
    report["sdpa_available"] = hasattr(torch.nn.functional, "scaled_dot_product_attention")

    try:
        has_gpu = bool(torch.cuda.is_available())
    except Exception:
        has_gpu = False

    if has_gpu:
        report["accelerator_backend"] = "rocm" if hip_ver else "cuda"
        count = int(torch.cuda.device_count())
        report["gpu_count"] = count
        devices: list[dict[str, Any]] = []
        for idx in range(count):
            try:
                props = torch.cuda.get_device_properties(idx)
                devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
            except Exception:
                devices.append({"index": idx, "name": "unknown", "vram_gb": None})
        report["devices"] = devices

    return report


def main() -> int:
    print(json.dumps(collect_env_report(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
