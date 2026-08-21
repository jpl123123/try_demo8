"""HiddenSimilarityScorer: per-layer cos-sim capture via forward hooks.

Port of SqueezeAttention's layer-importance metric: during the first prefill
step, for every decoder layer, capture ``cos_sim(layer_input, layer_output)``
per token (upstream modify_llama_drop.py:294-314).

The hook wraps ``model.layers[i].self_attn.forward``; the input tensor is
resolved by parameter name (``hidden_states``) or as the first 2D+ tensor
argument (works for the standard vLLM Attention and the qwen3_next
``AscendQwen3NextAttention.forward(positions, output, hidden_states)``).
All capture paths are fail-soft (bug C3/C8: no hook signal -> uniform
fallback in the calibration).
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import nn

from squeezeattention_ascend.log import logger


class HiddenSimilarityScorer:
    """Installs per-layer forward hooks that measure cos-sim per token."""

    def __init__(self, model: nn.Module, num_layers: int) -> None:
        self.model = model
        self.num_layers = int(num_layers)
        self._hooks: list[Any] = []
        self._installed = False
        self._armed = False
        self.buffers: dict[str, torch.Tensor] = {}
        self._param_names: dict[int, str] = {}

    # -- install / uninstall ------------------------------------------------------
    def install(self) -> bool:
        layers = getattr(self.model, "layers", None)
        if not isinstance(layers, (list, tuple, nn.ModuleList)) or len(layers) == 0:
            return False
        installed_any = False
        for i, layer in enumerate(layers[: self.num_layers]):
            attn = getattr(layer, "self_attn", None)
            if attn is None or not callable(getattr(attn, "forward", None)):
                continue
            original = attn.forward
            self._param_names[id(attn)] = self._hidden_param_name(original)
            layer_name = self._layer_name(i)

            def _make_hook(_orig, _name, _attn):
                def _hook(*args, **kwargs):
                    return self._forward(_orig, _name, _attn, args, kwargs)
                return _hook

            wrapped = _make_hook(original, layer_name, attn)
            try:
                attn.forward = wrapped  # instance-level monkeypatch
                self._hooks.append((attn, original))
                installed_any = True
            except Exception:  # noqa: BLE001
                continue
        self._installed = installed_any
        return installed_any

    def uninstall(self) -> None:
        for attn, original in self._hooks:
            try:
                attn.forward = original
            except Exception:  # noqa: BLE001
                continue
        self._hooks = []
        self._installed = False
        self._armed = False
        self.buffers = {}

    # -- arm / disarm ---------------------------------------------------------------
    def arm(self, req_ids: list[Any]) -> bool:
        """Reset buffers and arm capture (returns whether capture is live)."""
        self.buffers = {}
        self._armed = bool(self._installed)
        return self._armed

    def disarm(self) -> None:
        self._armed = False

    # -- capture ---------------------------------------------------------------------
    @staticmethod
    def _hidden_param_name(forward) -> str:
        try:
            params = list(inspect.signature(forward).parameters)
            if "hidden_states" in params:
                return "hidden_states"
        except Exception:  # noqa: BLE001
            pass
        return ""

    def _capture_input(self, attn: Any, args: tuple, kwargs: dict) -> torch.Tensor | None:
        name = self._param_names.get(id(attn), "")
        if name and name in kwargs:
            return kwargs[name]
        named_args = None
        try:
            named_args = inspect.signature(attn.forward).bind(*args, **kwargs).arguments
        except Exception:  # noqa: BLE001
            named_args = None
        if named_args is not None and name and name in named_args:
            return named_args[name]
        # fallback: first 2D+ tensor argument (test fakes call ``attn(x)``)
        for value in args:
            if isinstance(value, torch.Tensor) and value.ndim >= 2:
                return value
        return None

    def _forward(self, original, layer_name: str, attn: Any, args: tuple, kwargs: dict):
        output = original(*args, **kwargs)
        if not self._armed:
            return output
        try:
            inp = self._capture_input(attn, args, kwargs)
            if inp is None:
                return output
            out_tensor = output[0] if isinstance(output, (list, tuple)) else output
            if not isinstance(out_tensor, torch.Tensor) or out_tensor.ndim < 2:
                return output
            x = inp.detach().float()
            y = out_tensor.detach().float()
            if x.shape != y.shape:
                y = y[: x.shape[0]]
            if x.shape[0] != y.shape[0]:
                return output
            sim = torch.nn.functional.cosine_similarity(x, y, dim=1)
            self.buffers[layer_name] = sim.detach().cpu()
        except Exception as exc:  # noqa: BLE001
            logger.debug("squeeze-ascend capture failed layer=%s: %s", layer_name, exc)
        return output

    def _layer_name(self, i: int) -> str:
        return f"layer.{i}"

    # -- slicing ----------------------------------------------------------------------
    def slice_into(self, store: Any, batch: Any) -> bool:
        """Slice per-request cos-sim into ``store.states[req_id][layer]``.

        Returns False when the batch lacks ``query_start_loc`` / request
        mapping, or any request is unknown to the store.
        """
        query_start_loc = getattr(batch, "query_start_loc", None)
        if query_start_loc is None:
            return False
        req_id_to_index = getattr(batch, "req_id_to_index", None)
        if not isinstance(req_id_to_index, dict) or not req_id_to_index:
            return False
        if store is None or not callable(getattr(store, "get", None)):
            return False
        if not self.buffers:
            return False
        try:
            qsl = [int(x) for x in query_start_loc]
        except Exception:  # noqa: BLE001
            return False
        for layer_name, tensor in self.buffers.items():
            arr = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor
            if arr.ndim == 0:
                arr = arr.reshape(1)
            for req_id, idx in req_id_to_index.items():
                idx = int(idx)
                if idx + 1 >= len(qsl):
                    continue
                start, end = qsl[idx], qsl[idx + 1]
                if end > int(arr.shape[0]):
                    return False
                state = store.get(req_id)
                if state is None:
                    return False
                state[layer_name] = [float(v) for v in arr[start:end]]
        return True
