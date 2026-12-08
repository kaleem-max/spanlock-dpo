"""Pre-flight accelerator and BF16 numerical parity check for ROCm and CUDA hosts.

Run before launching paid or grant GPU jobs (AMD Instinct MI300X, A100, H100) to
verify PyTorch backend bindings, ROCm FlashAttention environment variables, SDPA
support, and BF16 vs FP32 matmul parity. Supports --cpu-fallback for CI and local
laptop validation without a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from typing import Any

import numpy as np


def _round_fp32_to_bf16_numpy(arr: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even float32 -> bfloat16 simulation in pure NumPy."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    # Round-to-nearest-even bias on bit 16 before truncating lower 16 mantissa bits.
    rounding_bias = np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    bf16_bits = (bits + rounding_bias) & np.uint32(0xFFFF0000)
    return bf16_bits.view(np.float32)


def _run_bf16_parity_numpy(dim: int = 64) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    a_fp32 = rng.normal(0.0, 0.5, size=(dim, dim * 2)).astype(np.float32)
    b_fp32 = rng.normal(0.0, 0.5, size=(dim * 2, dim)).astype(np.float32)

    ref = a_fp32 @ b_fp32
    a_bf16 = _round_fp32_to_bf16_numpy(a_fp32)
    b_bf16 = _round_fp32_to_bf16_numpy(b_fp32)
    approx = _round_fp32_to_bf16_numpy(a_bf16 @ b_bf16)

    diff = np.abs(ref - approx)
    max_err = float(np.max(diff))
    mean_err = float(np.mean(diff))
    finite = bool(np.all(np.isfinite(approx)))
    return {
        "matmul_backend": "numpy_bf16_sim_cpu",
        "shape": [dim, dim * 2, dim],
        "max_abs_err": round(max_err, 6),
        "mean_abs_err": round(mean_err, 6),
        "all_finite": finite,
        "parity_ok": finite and max_err < 0.25,
    }


def _run_bf16_parity_torch(device: str, dim: int = 64) -> dict[str, Any]:
    import torch  # type: ignore[import-not-found]

    gen = torch.Generator(device="cpu").manual_seed(42)
    a_fp32 = torch.randn((dim, dim * 2), generator=gen, dtype=torch.float32).to(device)
    b_fp32 = torch.randn((dim * 2, dim), generator=gen, dtype=torch.float32).to(device)

    with torch.no_grad():
        ref = a_fp32 @ b_fp32
        approx = (a_fp32.to(torch.bfloat16) @ b_fp32.to(torch.bfloat16)).to(torch.float32)
        diff = (ref - approx).abs()
        max_err = float(diff.max().item())
        mean_err = float(diff.mean().item())
        finite = bool(torch.isfinite(approx).all().item())

    return {
        "matmul_backend": f"torch_{device}_bf16",
        "shape": [dim, dim * 2, dim],
        "max_abs_err": round(max_err, 6),
        "mean_abs_err": round(mean_err, 6),
        "all_finite": finite,
        "parity_ok": finite and max_err < 0.25,
    }


def run_preflight(*, cpu_fallback: bool = False, strict_rocm: bool = False) -> dict[str, Any]:
    """Inspect runtime flags, accelerator visibility, SDPA, and BF16 matmul parity."""
    env_flags = {
        "ROCM_FA_IMPL": os.environ.get("ROCM_FA_IMPL"),
        "HIP_FORCE_DEV_KERNARG": os.environ.get("HIP_FORCE_DEV_KERNARG"),
        "HF_XET_HIGH_PERFORMANCE": os.environ.get("HF_XET_HIGH_PERFORMANCE"),
        "SAFETENSORS_FAST_GPU": os.environ.get("SAFETENSORS_FAST_GPU"),
    }

    report: dict[str, Any] = {
        "status": "failed",
        "python_version": platform.python_version(),
        "os": platform.system(),
        "machine": platform.machine(),
        "torch_installed": False,
        "torch_version": None,
        "torch_hip_version": None,
        "torch_cuda_version": None,
        "accelerator_backend": "cpu",
        "gpu_count": 0,
        "devices": [],
        "sdpa_available": False,
        "env_flags": env_flags,
        "warnings": [],
        "errors": [],
        "bf16_parity": None,
    }

    torch_mod = None
    try:
        import torch  # type: ignore[import-not-found]

        torch_mod = torch
    except Exception:
        torch_mod = None

    if torch_mod is not None:
        report["torch_installed"] = True
        report["torch_version"] = getattr(torch_mod, "__version__", None)
        hip_ver = getattr(torch_mod.version, "hip", None)
        cuda_ver = getattr(torch_mod.version, "cuda", None)
        report["torch_hip_version"] = hip_ver
        report["torch_cuda_version"] = cuda_ver
        report["sdpa_available"] = hasattr(
            torch_mod.nn.functional, "scaled_dot_product_attention"
        )

        has_gpu = False
        try:
            has_gpu = bool(torch_mod.cuda.is_available())
        except Exception:
            has_gpu = False

        if has_gpu:
            report["accelerator_backend"] = "rocm" if hip_ver else "cuda"
            count = int(torch_mod.cuda.device_count())
            report["gpu_count"] = count
            for idx in range(count):
                props = torch_mod.cuda.get_device_properties(idx)
                report["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "vram_gb": round(props.total_memory / (1024**3), 2),
                    }
                )

    backend = report["accelerator_backend"]

    if backend == "rocm":
        if env_flags["ROCM_FA_IMPL"] != "ck":
            msg = "ROCM_FA_IMPL is not set to 'ck' on ROCm host."
            if strict_rocm:
                report["errors"].append(msg)
            else:
                report["warnings"].append(msg)
        if env_flags["HIP_FORCE_DEV_KERNARG"] != "1":
            report["warnings"].append("HIP_FORCE_DEV_KERNARG=1 is recommended on MI300X.")
        if not report["sdpa_available"]:
            report["errors"].append("PyTorch SDPA is unavailable in this build.")
    elif strict_rocm:
        report["errors"].append(
            f"--strict-rocm requires a ROCm GPU backend; detected '{backend}'."
        )
    elif backend == "cpu" and not cpu_fallback:
        report["errors"].append(
            "No ROCm/CUDA GPU detected (pass --cpu-fallback to run CPU parity check)."
        )

    # Execute BF16 matmul parity check on the best available device.
    if backend in {"rocm", "cuda"} and torch_mod is not None:
        report["bf16_parity"] = _run_bf16_parity_torch("cuda")
    elif cpu_fallback:
        if torch_mod is not None:
            report["bf16_parity"] = _run_bf16_parity_torch("cpu")
        else:
            report["bf16_parity"] = _run_bf16_parity_numpy()

    parity = report["bf16_parity"]
    if parity is None or not parity.get("parity_ok"):
        report["errors"].append("BF16 vs FP32 matmul parity check did not pass.")

    report["status"] = "ok" if not report["errors"] else "failed"
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run ROCm/CUDA accelerator and BF16 matmul pre-flight checks."
    )
    parser.add_argument(
        "--cpu-fallback",
        action="store_true",
        help="Allow CPU BF16 parity check when no GPU is present (useful in CI).",
    )
    parser.add_argument(
        "--strict-rocm",
        action="store_true",
        help="Fail unless running on ROCm with ROCM_FA_IMPL=ck and SDPA enabled.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional path to write JSON pre-flight output.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    report = run_preflight(cpu_fallback=args.cpu_fallback, strict_rocm=args.strict_rocm)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
