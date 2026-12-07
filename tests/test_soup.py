"""Unit tests for spanlock.soup (exact full-rank multi-anchor delta-W souping)."""

from __future__ import annotations

import numpy as np
import pytest

from spanlock.soup import (
    blend_state_dicts_numpy,
    compute_effective_delta_scales,
    verify_blend_parity,
)


@pytest.mark.parametrize(
    "bad_weights",
    [
        [0.4, 0.4],
        [0.6, 0.6],
        [-0.2, 1.2],
        [],
        [float("nan"), 1.0],
        [float("inf"), 0.0],
    ],
)
def test_compute_effective_delta_scales_rejects_non_simplex_weights(
    bad_weights: list[float],
) -> None:
    lineage = np.ones((max(1, len(bad_weights)), 2), dtype=np.float64)
    with pytest.raises(ValueError):
        compute_effective_delta_scales(bad_weights, lineage)


def test_compute_effective_delta_scales_exact_sequential_lineage() -> None:
    # Anchors: base, SFT, SFT+DPO1, SFT+DPO1+DPO2.
    lineage = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [1.0, 1.0, 1.0],
    ]
    weights = [0.10, 0.20, 0.30, 0.40]
    scales = compute_effective_delta_scales(weights, lineage)
    np.testing.assert_allclose(scales, np.array([0.90, 0.70, 0.40]), atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_blend_state_dicts_matches_naive_dense_anchor_averaging(dtype: type) -> None:
    rng = np.random.default_rng(2026)
    shapes = {"q_proj.weight": (64, 64), "o_proj.weight": (32, 64), "mlp.down": (64, 48)}
    base = {k: rng.normal(0.0, 0.25, size=s).astype(dtype) for k, s in shapes.items()}

    # Construct 3 sequential rank-4 LoRA deltas dW_k = B_k @ A_k.
    rank = 4
    deltas = []
    for _ in range(3):
        stage_delta = {}
        for k, (rows, cols) in shapes.items():
            b_mat = rng.normal(0.0, 0.05, size=(rows, rank)).astype(np.float32)
            a_mat = rng.normal(0.0, 0.05, size=(rank, cols)).astype(np.float32)
            stage_delta[k] = (b_mat @ a_mat).astype(dtype)
        deltas.append(stage_delta)

    lineage = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    weights = np.array([0.05, 0.25, 0.35, 0.35], dtype=np.float64)

    # Naive reference: materialize each anchor in FP32 and average densely.
    naive_ref: dict[str, np.ndarray] = {}
    for k in shapes:
        acc = np.zeros(shapes[k], dtype=np.float32)
        for m in range(len(weights)):
            anchor_w = base[k].astype(np.float32)
            for stage in range(3):
                if lineage[m, stage] != 0.0:
                    anchor_w = anchor_w + np.float32(lineage[m, stage]) * deltas[stage][k].astype(
                        np.float32
                    )
            acc += np.float32(weights[m]) * anchor_w
        naive_ref[k] = acc.astype(dtype)

    scales = compute_effective_delta_scales(weights, lineage)
    souped = blend_state_dicts_numpy(base, deltas, scales)

    atol = 1e-6 if dtype is np.float32 else 1e-3
    ok, max_diff = verify_blend_parity(souped, naive_ref, atol=atol, rtol=1e-5)
    assert ok is True
    assert max_diff <= atol
    for k in shapes:
        assert souped[k].dtype == dtype
