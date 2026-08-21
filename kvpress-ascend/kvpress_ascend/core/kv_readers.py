"""Dense key readers: normalize the physical KV layouts for scoring presses.

vllm-ascend v0.23.0 stores KV per group as ``(num_blocks, block_size,
num_kv_heads, head_size)`` (split key/value caches).  The reader also accepts
the NZ 5D layout and the flattened 3D single-head layout for robustness
(bug C6: never guess — return None and let the press fall back).
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _as_numpy(tensor: Any) -> np.ndarray | None:
    """Device-agnostic CPU numpy conversion (bug B4/G19)."""
    if tensor is None:
        return None
    if isinstance(tensor, np.ndarray):
        return tensor
    if hasattr(tensor, "detach") and hasattr(tensor, "cpu") and hasattr(tensor, "numpy"):
        try:
            return tensor.detach().cpu().numpy()
        except Exception:  # noqa: BLE001
            return None
    return None


def gather_dense_keys(
    cache: Any,
    block_ids: list[int] | tuple[int, ...],
    block_size: int,
    device: str = "cpu",
) -> Any | None:
    """Gather the keys of ``block_ids`` into a dense ``[T, kv_heads, head_dim]``
    tensor (or numpy array on CPU).  Returns None for unreadable layouts or
    out-of-range block ids (the caller falls back to unscored selection).
    """
    if cache is None:
        return None
    if not hasattr(cache, "detach") or not hasattr(cache, "shape") or not hasattr(cache, "ndim"):
        return None  # not a torch tensor (numpy / other) -> unreadable
    ndim = int(cache.ndim)
    try:
        num_blocks = int(cache.shape[0])
        if num_blocks <= 0:
            return None
    except Exception:  # noqa: BLE001
        return None
    ids = [int(b) for b in (block_ids or [])]
    if not ids:
        return None
    if any(b < 0 or b >= num_blocks for b in ids):
        return None
    if ndim == 4:
        # [num_blocks, block_size, kv_heads, head_dim] (canonical ascend split)
        return _gather_4d(cache, ids, block_size, device)
    if ndim == 5:
        # NZ layout [num_blocks, block_size, kv_heads, dim_o, dim_i]
        return _gather_5d_nz(cache, ids, block_size, device)
    if ndim == 3:
        # flattened single-head [num_blocks, block_size, head_dim*...]
        return _gather_3d_flat(cache, ids, block_size, device)
    return None


def _gather_4d(cache, ids, block_size, device):
    import torch

    blocks = cache[ids]  # [n_blocks, bs, kvh, hd]
    try:
        dense = blocks.reshape(-1, int(blocks.shape[2]), int(blocks.shape[3]))
    except Exception:  # noqa: BLE001
        return None
    if device != "cpu":
        return dense
    return dense.detach().cpu().numpy() if isinstance(dense, torch.Tensor) else dense


def _gather_5d_nz(cache, ids, block_size, device):
    import torch

    blocks = cache[ids]  # [n_blocks, bs, kvh, dim_o, dim_i]
    try:
        dense = blocks.reshape(-1, int(blocks.shape[2]), int(blocks.shape[3]) * int(blocks.shape[4]))
    except Exception:  # noqa: BLE001
        return None
    if device != "cpu":
        return dense
    return dense.detach().cpu().numpy() if isinstance(dense, torch.Tensor) else dense


def _gather_3d_flat(cache, ids, block_size, device):
    import torch

    blocks = cache[ids]  # [n_blocks, bs, flat]
    try:
        dense = blocks.reshape(-1, 1, int(blocks.shape[2]))
    except Exception:  # noqa: BLE001
        return None
    if device != "cpu":
        return dense
    return dense.detach().cpu().numpy() if isinstance(dense, torch.Tensor) else dense


def key_norm_scores(dense: Any) -> list[float]:
    """Per-token key-norm scores: ``-||k||_2`` (Knorm).  Never raises."""
    arr = _as_numpy(dense)
    if arr is None:
        return []
    try:
        norms = np.linalg.norm(arr.reshape(int(arr.shape[0]), -1), axis=1)
        return [-float(n) for n in norms]
    except Exception:  # noqa: BLE001
        return []
