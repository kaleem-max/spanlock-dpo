"""Exact full-rank multi-anchor delta-W model souping.

When post-training applies K sequential rank-r LoRA stages (e.g., SFT -> DPO1
-> DPO2 with r=32), each anchor m along the lineage is:

    W^(m) = W_0 + sum_{k=1}^{K} L[m, k] * dW_k

Because each dW_k = (alpha_k / r_k) * B_k @ A_k spans a different subspace,
their linear combination sum_k s_k * dW_k has rank up to min(d_out, d_in, r*K).
Refitting that sum back into a single rank-32 LoRA discards singular values.
Instead, a convex soup over anchors W_soup = sum_m w_m * W^(m) collapses
exactly to W_0 + sum_k s_k * dW_k where s = w^T @ L, merged in dense FP32
accumulation before casting back to the target storage dtype.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def compute_effective_delta_scales(
    convex_weights: Sequence[float] | np.ndarray,
    lineage_matrix: Sequence[Sequence[float]] | np.ndarray,
    *,
    simplex_tol: float = 1e-6,
) -> np.ndarray:
    """Compute exact per-adapter delta scales s = w^T @ L for a convex anchor soup.

    Args:
        convex_weights: Length-M simplex weights over candidate anchors.
        lineage_matrix: (M, K) matrix where row m encodes which of the K
            sequential adapter deltas compose anchor m.
        simplex_tol: Tolerance for |sum(w) - 1.0|.

    Raises:
        ValueError: On shape mismatch, negative/non-finite weights, or sum != 1.
    """
    w = np.asarray(convex_weights, dtype=np.float64)
    if w.ndim != 1 or w.size == 0:
        raise ValueError("convex_weights must be a non-empty 1D sequence.")
    if not np.all(np.isfinite(w)):
        raise ValueError("convex_weights must contain only finite values.")
    if np.any(w < -simplex_tol):
        raise ValueError("convex_weights must be non-negative.")
    weight_sum = float(np.sum(w))
    if abs(weight_sum - 1.0) >= simplex_tol:
        raise ValueError(
            f"convex_weights must sum to 1.0 within {simplex_tol}; got {weight_sum:.8f}."
        )

    lineage = np.asarray(lineage_matrix, dtype=np.float64)
    if lineage.ndim != 2 or lineage.shape[0] != w.size or lineage.shape[1] == 0:
        raise ValueError(
            f"lineage_matrix must have shape ({w.size}, K) with K >= 1; got {lineage.shape}."
        )
    if not np.all(np.isfinite(lineage)):
        raise ValueError("lineage_matrix must contain only finite values.")

    return w @ lineage


def blend_state_dicts_numpy(
    base_weights: Mapping[str, np.ndarray],
    adapter_deltas: Sequence[Mapping[str, np.ndarray]],
    scales: Sequence[float] | np.ndarray,
) -> dict[str, np.ndarray]:
    """Merge base weights and weighted dense adapter deltas with FP32 accumulation."""
    scale_arr = np.asarray(scales, dtype=np.float64)
    if scale_arr.ndim != 1 or len(adapter_deltas) != scale_arr.size:
        raise ValueError(
            f"adapter_deltas length ({len(adapter_deltas)}) must match scales ({scale_arr.size})."
        )

    blended: dict[str, np.ndarray] = {}
    for name, base_tensor in base_weights.items():
        acc = base_tensor.astype(np.float32, copy=True)
        for delta_dict, scale in zip(adapter_deltas, scale_arr, strict=True):
            if scale == 0.0 or name not in delta_dict:
                continue
            delta = delta_dict[name]
            if delta.shape != base_tensor.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: base {base_tensor.shape} vs delta {delta.shape}."
                )
            acc += np.float32(scale) * delta.astype(np.float32, copy=False)
        blended[name] = acc.astype(base_tensor.dtype, copy=False)
    return blended


def blend_state_dicts_torch(
    base_weights: Mapping[str, object],
    adapter_deltas: Sequence[Mapping[str, object]],
    scales: Sequence[float] | np.ndarray,
) -> dict[str, object]:
    """Optional PyTorch path mirroring blend_state_dicts_numpy with FP32 accumulation."""
    import torch

    scale_list = [float(s) for s in scales]
    if len(adapter_deltas) != len(scale_list):
        raise ValueError(
            f"adapter_deltas length ({len(adapter_deltas)}) must match scales ({len(scale_list)})."
        )

    blended: dict[str, object] = {}
    with torch.no_grad():
        for name, base_tensor in base_weights.items():
            assert isinstance(base_tensor, torch.Tensor)
            acc = base_tensor.to(dtype=torch.float32).clone()
            for delta_dict, scale in zip(adapter_deltas, scale_list, strict=True):
                if scale == 0.0 or name not in delta_dict:
                    continue
                delta = delta_dict[name]
                assert isinstance(delta, torch.Tensor)
                if delta.shape != base_tensor.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: base {tuple(base_tensor.shape)} "
                        f"vs delta {tuple(delta.shape)}."
                    )
                acc.add_(delta.to(device=acc.device, dtype=torch.float32), alpha=scale)
            blended[name] = acc.to(dtype=base_tensor.dtype)
    return blended


def verify_blend_parity(
    blended: Mapping[str, np.ndarray],
    reference: Mapping[str, np.ndarray],
    *,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> tuple[bool, float]:
    """Compare blended parameters against a dense anchor-averaged reference."""
    if set(blended.keys()) != set(reference.keys()):
        return False, float("inf")

    max_abs_diff = 0.0
    all_close = True
    for key in blended:
        a = np.asarray(blended[key], dtype=np.float64)
        b = np.asarray(reference[key], dtype=np.float64)
        if a.shape != b.shape:
            return False, float("inf")
        diff = float(np.max(np.abs(a - b))) if a.size else 0.0
        if diff > max_abs_diff:
            max_abs_diff = diff
        if not np.allclose(a, b, atol=atol, rtol=rtol):
            all_close = False
    return all_close, max_abs_diff
