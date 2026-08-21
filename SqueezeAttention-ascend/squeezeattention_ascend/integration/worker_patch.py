"""SqueezeModelRunnerProxy: the worker-side squeeze drop proxy.

Flow per step:
1. compression pass (cached requests): prefill completion -> calibrate
   (layer importance from the captured hooks) + prefill drop; decode steps ->
   interval drop when the effective length exceeds the group window;
2. capture pass: when the step schedules NEW requests, the layer hooks are
   armed around the base execute (the model forward computes per-layer
   cos-sim) and sliced into the calibration store afterwards;
3. effective-input overrides are armed for the base execute (positions /
   slot mapping / seq_lens rebased after every drop).
"""

from __future__ import annotations

from typing import Any

from squeezeattention_ascend.core import drop as drop_core
from squeezeattention_ascend.core.calibration import calibrate_windows
from squeezeattention_ascend.core.events import build_compression_event
from squeezeattention_ascend.core.events import read_events  # noqa: F401 (API parity)
from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.input_override import (
    blocks_needed_for,
    build_request_overrides,
    clear_active_overrides,
    effective_base_before_step,
    overrides_consumed,
    prep_patch_installed,
    set_active_overrides,
)
from squeezeattention_ascend.integration.layer_hooks import HiddenSimilarityScorer
from squeezeattention_ascend.log import log_core, logger
from squeezeattention_ascend.registry import registry


# ---------------------------------------------------------------------------
# row helpers (BlockTable surface verified in vllm_ascend/worker/block_table.py)
# ---------------------------------------------------------------------------

def _row_block_ids(table: Any, row_idx: int) -> list[int]:
    try:
        if table is None:
            return []
        buf = getattr(table, "block_table", None)
        if buf is None:
            return []
        np_buf = getattr(buf, "np", None)
        if np_buf is None:
            return []
        count = int(table.num_blocks_per_row[row_idx])
        return [int(b) for b in np_buf[row_idx, :count]]
    except Exception:  # noqa: BLE001
        return []


def _rewrite_row(table: Any, row_idx: int, kept_ids: list[int]) -> bool:
    try:
        if table is None:
            return False
        buf = getattr(table, "block_table", None)
        if buf is None:
            return False
        ids = [int(b) for b in (kept_ids or [])]
        add_row = getattr(table, "add_row", None)
        if callable(add_row):
            add_row(ids, row_idx)
        else:
            np_buf = getattr(buf, "np", None)
            if np_buf is None:
                return False
            width = int(np_buf.shape[1])
            np_buf[row_idx, :width] = 0
            if ids:
                np_buf[row_idx, : min(len(ids), width)] = ids[: min(len(ids), width)]
        try:
            table.num_blocks_per_row[row_idx] = len(ids)
        except Exception:  # noqa: BLE001
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


def _resolve_group_tables(block_table: Any) -> list[Any]:
    tables = getattr(block_table, "block_tables", None)
    if isinstance(tables, (list, tuple)) and tables:
        return list(tables)
    return [block_table]


def _detect_spec_decode(runner: Any) -> bool:
    try:
        if int(getattr(runner, "num_spec_tokens", 0) or 0) > 0:
            return True
    except Exception:  # noqa: BLE001
        pass
    sc = getattr(runner, "speculative_config", None)
    if sc is not None:
        try:
            if int(getattr(sc, "num_speculative_tokens", 0) or 0) > 0:
                return True
        except Exception:  # noqa: BLE001
            pass
    return False


def _num_spec_tokens(runner: Any) -> int:
    try:
        ns = int(getattr(runner, "num_spec_tokens", 0) or 0)
        if ns > 0:
            return ns
    except Exception:  # noqa: BLE001
        pass
    sc = getattr(runner, "speculative_config", None)
    if sc is not None:
        try:
            return int(getattr(sc, "num_speculative_tokens", 0) or 0)
        except Exception:  # noqa: BLE001
            return 0
    return 0


# ---------------------------------------------------------------------------
# per-request state
# ---------------------------------------------------------------------------

class SqueezeRequestState:
    __slots__ = (
        "req_id", "prefill_len", "windows", "global_window", "window_group",
        "calibrated", "compression_count", "cache_len_after", "nct_at_compress",
        "last_compress_step", "last_seen_nct", "captured", "finished",
    )

    def __init__(self, req_id: Any, prefill_len: int) -> None:
        self.req_id = req_id
        self.prefill_len = int(prefill_len or 0)
        self.windows: list[int] = []
        self.global_window = 0
        self.window_group: dict[int, int] = {}
        self.calibrated = False
        self.compression_count = 0
        self.cache_len_after = 0
        self.nct_at_compress = 0
        self.last_compress_step = -1
        self.last_seen_nct = 0
        self.captured = False
        self.finished = False

    def apply_drop(self, cache_len_after: int, nct_at_compress: int, step: int) -> None:
        self.compression_count += 1
        self.cache_len_after = int(cache_len_after)
        self.nct_at_compress = int(nct_at_compress)
        self.last_compress_step = int(step)


class SqueezeStateStore:
    def __init__(self) -> None:
        self._states: dict[Any, SqueezeRequestState] = {}

    def ensure(self, req_id: Any, prefill_len: int | None = None) -> SqueezeRequestState:
        state = self._states.get(req_id)
        if state is None:
            state = SqueezeRequestState(req_id, int(prefill_len or 0))
            self._states[req_id] = state
        elif prefill_len is not None and state.prefill_len == 0:
            state.prefill_len = int(prefill_len)
        return state

    def get(self, req_id: Any) -> SqueezeRequestState | None:
        return self._states.get(req_id)

    def remove(self, req_id: Any) -> None:
        self._states.pop(req_id, None)


class CalibrationStore:
    """stores[req_id] = {layer_name: [per-token cos-sim, ...]} (sliced)."""

    def __init__(self) -> None:
        self.states: dict[Any, dict[str, list[float]]] = {}

    def get(self, req_id: Any) -> dict[str, list[float]] | None:
        return self.states.get(req_id)

    def ensure(self, req_id: Any) -> dict[str, list[float]]:
        state = self.states.get(req_id)
        if state is None:
            state = {}
            self.states[req_id] = state
        return state


# ---------------------------------------------------------------------------
# the proxy
# ---------------------------------------------------------------------------

class SqueezeModelRunnerProxy:
    """Worker-side squeeze proxy over the base model runner."""

    def __init__(self, base_runner: Any, cfg: SqueezeConfig) -> None:
        self.base = base_runner
        self.cfg = cfg
        self.state_store = SqueezeStateStore()
        self.calibration_store = CalibrationStore()
        self._pending_events: list[dict[str, Any]] = []
        self._step = 0
        self._gate_warned = False
        self._scorer = None
        self._install_scorer()
        self._spec_decode_active = _detect_spec_decode(base_runner)
        self._num_spec = _num_spec_tokens(base_runner)
        try:
            base_runner._squeeze_ascend_proxy = self  # seam probe
        except Exception:  # noqa: BLE001
            pass

    def _install_scorer(self) -> None:
        model = getattr(self.base, "model", None)
        num_layers = int(getattr(self.base, "_num_layers", 0) or 0)
        if model is None or num_layers <= 0:
            return
        try:
            scorer = HiddenSimilarityScorer(model, num_layers)
            if scorer.install():
                self._scorer = scorer
                registry.mark_installed("layer_hooks")
        except Exception as exc:  # noqa: BLE001
            logger.warning("squeeze-ascend layer hooks install failed: %s: %s",
                           type(exc).__name__, exc)

    # -- forwarding -----------------------------------------------------------
    def execute_model(self, scheduler_output, intermediate_tensors=None):
        self._step += 1
        registry.mark_hit("worker_proxy")
        base_called = False
        try:
            if not self.cfg.enabled:
                return self.base.execute_model(scheduler_output, intermediate_tensors)
            if self._spec_gate_active():
                return self.base.execute_model(scheduler_output, intermediate_tensors)

            self._register_new_requests(scheduler_output)
            events: list[dict[str, Any]] = []
            try:
                events = self._compression_pass(scheduler_output)
            except Exception as exc:  # noqa: BLE001
                registry.bump("skipped_error")
                logger.warning("squeeze-ascend compression pass failed (fail-soft): %s: %s",
                               type(exc).__name__, exc)
            self._trim_stale_new_block_ids(scheduler_output)

            overrides = build_request_overrides(
                self.state_store, scheduler_output, self._req_id_to_index()
            )
            set_active_overrides(overrides)

            capture_reqs = self._capture_pending()
            scorer_armed = False
            if capture_reqs and self._scorer is not None:
                scorer_armed = bool(self._scorer.arm(capture_reqs))
            try:
                out = self.base.execute_model(scheduler_output, intermediate_tensors)
                base_called = True
            finally:
                if scorer_armed:
                    try:
                        self._scorer.disarm()
                        self._scorer.slice_into(self.calibration_store, self.base.input_batch)
                        for req_id in capture_reqs:
                            state = self.state_store.get(req_id)
                            if state is not None:
                                state.captured = True
                        registry.mark_hit("layer_hooks")
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("squeeze-ascend capture slice failed: %s: %s",
                                       type(exc).__name__, exc)
                consumed = overrides_consumed()
                clear_active_overrides()
                if overrides and prep_patch_installed() and not consumed:
                    logger.error(
                        "squeeze-ascend overrides armed but not consumed by "
                        "_prepare_inputs (install mismatch?)"
                    )
            self._cleanup_finished(scheduler_output)
            if events:
                self._pending_events.extend(events)
            self._heartbeat(events)
            return out
        except Exception as exc:  # noqa: BLE001
            registry.bump("skipped_error")
            logger.warning("squeeze-ascend execute_model wrapper failed (fail-soft): %s: %s",
                           type(exc).__name__, exc)
            if not base_called:
                try:
                    return self.base.execute_model(scheduler_output, intermediate_tensors)
                except Exception:  # noqa: BLE001
                    return None
            return None

    def sample_tokens(self, *args, **kwargs):
        return self.base.sample_tokens(*args, **kwargs)

    def __getattr__(self, name: str):
        base = object.__getattribute__(self, "base")
        return getattr(base, name)

    # -- spec gate ---------------------------------------------------------------
    def _spec_gate_active(self) -> bool:
        if not self.cfg.disable_spec:
            return False
        if not self._gate_warned:
            self._gate_warned = True
            logger.warning(
                "SQZ_ASCEND_DISABLE_SPEC=1: squeeze drops disabled under "
                "speculative decoding (kill switch)"
            )
        return True

    def _compressible_gids(self, n_groups: int) -> set[int]:
        if self._spec_decode_active:
            gids = set(self.cfg.spec_compress_gids)
        else:
            gids = set(range(int(n_groups)))
        return {g for g in gids if 0 <= g < int(n_groups)}

    # -- scheduler-output accessors ------------------------------------------------
    def _req_id_to_index(self) -> dict[Any, int]:
        input_batch = getattr(self.base, "input_batch", None)
        mapping = getattr(input_batch, "req_id_to_index", None)
        return mapping if isinstance(mapping, dict) else {}

    def _iter_cached(self, scheduler_output: Any):
        cached = getattr(scheduler_output, "cached", None)
        if isinstance(cached, (list, tuple)):
            for item in cached:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    yield item[0], int(item[1])
            return
        req_data = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if req_data is None:
            return
        req_ids = getattr(req_data, "req_ids", None)
        nct_list = getattr(req_data, "num_computed_tokens", None)
        if isinstance(req_ids, (list, tuple)) and isinstance(nct_list, (list, tuple)):
            for req_id, nct in zip(req_ids, nct_list):
                yield req_id, int(nct)

    def _iter_new(self, scheduler_output: Any):
        new = getattr(scheduler_output, "new", None)
        if isinstance(new, (list, tuple)):
            for item in new:
                yield item[0] if isinstance(item, (list, tuple)) else item
            return
        reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
        if isinstance(reqs, (list, tuple)):
            for req in reqs:
                req_id = getattr(req, "req_id", None)
                if req_id is not None:
                    yield req_id

    def _iter_finished(self, scheduler_output: Any):
        finished = getattr(scheduler_output, "finished", None)
        if isinstance(finished, (list, tuple)):
            for req_id in finished:
                yield req_id
            return
        reqs = getattr(scheduler_output, "finished_reqs", None)
        if isinstance(reqs, (list, tuple)):
            for req_id in reqs:
                yield req_id

    def _num_scheduled(self, scheduler_output: Any, req_id: Any) -> int:
        mapping = getattr(scheduler_output, "num_scheduled_tokens", None)
        if isinstance(mapping, dict):
            try:
                return max(1, int(mapping.get(req_id, 1) or 1))
            except Exception:  # noqa: BLE001
                return 1
        return 1

    def _prefill_len_for(self, req_id: Any) -> int:
        """Resolve the prompt length (lazy backfill — real-machine feedback
        2026-08-21: runner.requests is populated during base _update_states,
        AFTER our registration; retry from the input-batch mirror)."""
        state = self.state_store.get(req_id)
        if state is not None and state.prefill_len > 0:
            return state.prefill_len
        requests = getattr(self.base, "requests", None)
        if isinstance(requests, dict):
            req = requests.get(req_id)
            if req is not None:
                for attr in ("prefill_len", "num_prompt_tokens", "num_tokens"):
                    try:
                        value = getattr(req, attr, None)
                        if value:
                            return int(value)
                    except Exception:  # noqa: BLE001
                        continue
        input_batch = getattr(self.base, "input_batch", None)
        idx = self._req_id_to_index().get(req_id)
        if idx is not None:
            prompt = getattr(input_batch, "num_prompt_tokens", None)
            if prompt is not None:
                try:
                    value = int(prompt[idx])
                    if value > 0:
                        return value
                except Exception:  # noqa: BLE001
                    pass
        return 0

    # -- lifecycle ---------------------------------------------------------------
    def _register_new_requests(self, scheduler_output: Any) -> None:
        for req_id in self._iter_new(scheduler_output):
            state = self.state_store.ensure(req_id, self._prefill_len_for(req_id))
            if not state.captured:
                self.calibration_store.ensure(req_id)

    def _capture_pending(self) -> list[Any]:
        out: list[Any] = []
        for req_id, state in list(self.state_store._states.items()):
            if not state.captured and not state.finished:
                out.append(req_id)
        return out

    def _cleanup_finished(self, scheduler_output: Any) -> None:
        for req_id in self._iter_finished(scheduler_output):
            self.state_store.remove(req_id)
            self.calibration_store.states.pop(req_id, None)

    # -- compression pass -----------------------------------------------------------
    def _prefill_complete(self, state: SqueezeRequestState, nct_before: int,
                          scheduled: int, scheduler_output: Any) -> bool:
        plen = int(state.prefill_len or 0)
        if plen <= 0 or plen < int(self.cfg.min_compress_tokens):
            return False
        if state.compression_count > 0:
            return False
        if any(req_id == state.req_id for req_id in self._iter_new(scheduler_output)):
            return False
        if nct_before + scheduled >= plen:
            return True
        return int(getattr(state, "last_seen_nct", 0) or 0) < plen <= nct_before

    def _decode_trigger(self, state: SqueezeRequestState, nct_before: int,
                        scheduled: int) -> bool:
        if not state.calibrated:
            return False
        effective = effective_base_before_step(state, nct_before)
        if effective is None:
            effective = int(nct_before)
        effective += int(scheduled)
        window = self._group_window(0, state)
        if window <= 0:
            return False
        if not drop_core.should_drop(effective, window):
            return False
        interval = max(1, int(self.cfg.drop_interval))
        return (self._step - int(state.last_compress_step)) >= interval

    def _compression_pass(self, scheduler_output: Any) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for req_id, nct_before in self._iter_cached(scheduler_output):
            state = self.state_store.get(req_id)
            if state is None or state.finished:
                continue
            state.last_seen_nct = int(nct_before)
            # Lazy backfill (real-machine feedback 2026-08-21).
            if state.prefill_len <= 0:
                state.prefill_len = self._prefill_len_for(req_id)
                if state.prefill_len <= 0:
                    registry.bump("skipped_no_prefill_len")
                    continue
            scheduled = self._num_scheduled(scheduler_output, req_id)

            if not state.calibrated and self._prefill_complete(
                state, nct_before, scheduled, scheduler_output
            ):
                event = self._calibrate_and_drop(req_id, scheduler_output, nct_before, scheduled)
            elif self._compose_active():
                # compose: squeeze only contributes budgets; kvpress does the
                # single physical eviction (bug D-series discipline).
                if state.calibrated:
                    registry.bump("compose_deferred_views")
                event = None
            elif self._decode_trigger(state, nct_before, scheduled):
                event = self._drop_one(req_id, scheduler_output, "decode", nct_before, scheduled)
            else:
                event = None
            if event:
                events.append(event)
        return events

    # -- group layer mapping --------------------------------------------------------
    def _group_layer_names(self, gid: int) -> list[str]:
        runner = self.base
        kv_config = getattr(runner, "kv_cache_config", None)
        groups = getattr(kv_config, "kv_cache_groups", None)
        if groups is not None and gid < len(groups):
            names = getattr(groups[gid], "layer_names", None)
            if isinstance(names, (list, tuple)) and names:
                return list(names)
        num_layers = int(getattr(runner, "_num_layers", 0) or 0)
        if num_layers > 0:
            return [f"layer.{i}" for i in range(num_layers)]
        return []

    def _group_window(self, gid: int, state: SqueezeRequestState) -> int:
        if gid in state.window_group:
            return int(state.window_group[gid])
        layer_names = self._group_layer_names(gid)
        windows = state.windows
        if not windows:
            return 0
        if layer_names:
            values: list[int] = []
            for name in layer_names:
                idx = self._layer_index(name)
                if 0 <= idx < len(windows):
                    values.append(windows[idx])
            if values:
                mean_window = int(round(float(sum(values)) / len(values)))
            else:
                mean_window = int(round(float(sum(windows)) / len(windows)))
        else:
            mean_window = int(round(float(sum(windows)) / len(windows)))
        state.window_group[gid] = max(1, mean_window)
        return int(state.window_group[gid])

    @staticmethod
    def _layer_index(layer_name: str) -> int:
        parts = layer_name.split(".")
        for part in parts:
            if part.isdigit():
                return int(part)
        return -1

    # -- compose mode (skill §2.3d / §5.5): we decide HOW MANY, kvpress WHICH ---
    def _kvpress_proxy_present(self) -> bool:
        """Is a KVPressModelRunner in the chain (self or any base)?
        (Attribute probe — never imports the other package, bug C4.)"""
        if getattr(self, "_kvpress_ascend_proxy", None) is not None:
            return True
        node = self.base
        seen: set[int] = set()
        while node is not None and id(node) not in seen:
            if getattr(node, "_kvpress_ascend_proxy", None) is not None:
                return True
            seen.add(id(node))
            node = getattr(node, "base", None)
        return False

    def _compose_active(self) -> bool:
        """Pure-env detection (bug D4 / F4): both gates on, no explicit
        primary|defer policy, AND the kvpress proxy is actually installed in
        this worker's runner chain (single-proxy chains must not defer)."""
        import os

        kvpress_policy = (os.environ.get("KVPRESS_ASCEND_POLICY") or "").strip().lower()
        squeeze_policy = (os.environ.get("SQZ_ASCEND_POLICY") or "").strip().lower()
        if kvpress_policy in ("primary", "defer") or squeeze_policy in ("primary", "defer"):
            return False
        if not self.cfg.enabled:
            return False
        kvpress_on = os.environ.get("kvpress", "0").strip().lower() in {
            "1", "true", "yes", "on",
        } or os.environ.get("KVPRESS_ASCEND_ENABLE", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        return kvpress_on and self._kvpress_proxy_present()

    def _innermost_base(self) -> Any:
        """Walk the nested proxy chain to the real runner (bridge target)."""
        target = self.base
        seen: set[int] = set()
        while hasattr(target, "base") and id(target) not in seen:
            seen.add(id(target))
            inner = getattr(target, "base", None)
            if inner is None or inner is target:
                break
            target = inner
        return target

    def _publish_windows(self, state: SqueezeRequestState) -> None:
        """Publish per-group windows on the innermost runner bridge (kvpress
        consumes via attribute forwarding)."""
        target = self._innermost_base()
        bridge = getattr(target, "_squeeze_ascend_windows", None)
        if not isinstance(bridge, dict):
            bridge = {}
            try:
                target._squeeze_ascend_windows = bridge
            except Exception:  # noqa: BLE001
                return
        for gid in self._compressible_gids(len(_resolve_group_tables(
            getattr(getattr(self.base, "input_batch", None), "block_table", None)
        ))):
            window = self._group_window(gid, state)
            by_req = bridge.setdefault(int(gid), {})
            by_req[state.req_id] = window

    # -- calibrate + drop -------------------------------------------------------------
    def _calibrate_and_drop(self, req_id: Any, scheduler_output: Any,
                            nct_before: int, scheduled: int) -> dict[str, Any] | None:
        state = self.state_store.get(req_id)
        if state is None:
            return None
        captured = self.calibration_store.get(req_id)
        num_layers = len(self._group_layer_names(0))
        if num_layers <= 0:
            # Unknown layer count (fake/small runners): uniform fallback.
            num_layers = 1
            scores: list[Any] = [[]]
        else:
            scores = [captured.get(f"layer.{i}", []) for i in range(num_layers)] if captured else [[] for _ in range(num_layers)]
        result = calibrate_windows(
            scores, num_layers, float(self.cfg.ini_size), float(self.cfg.kv_class3),
            int(state.prefill_len or 0),
        )
        state.windows = [int(w) for w in result["windows"]]
        state.global_window = int(result["global_window"])
        state.calibrated = True
        state.window_group = {}
        if self.cfg.log_core:
            log_core(
                f"entered calibration req={req_id} ini_size={self.cfg.ini_size:.3f} "
                f"kv_class3={self.cfg.kv_class3:.3f} global_window={state.global_window} "
                f"layers={len(state.windows)} windows_min={min(state.windows) if state.windows else 0} "
                f"windows_max={max(state.windows) if state.windows else 0}"
            )
        registry.bump("calibrated")
        if self._compose_active():
            # compose: publish budgets only; kvpress performs the eviction.
            self._publish_windows(state)
            registry.bump("compose_deferred_views")
            return None
        return self._drop_one(req_id, scheduler_output, "prefill", nct_before, scheduled)

    def _drop_one(self, req_id: Any, scheduler_output: Any, stage: str,
                  nct_before: int, scheduled: int) -> dict[str, Any] | None:
        idx = self._req_id_to_index().get(req_id)
        if idx is None:
            return None
        state = self.state_store.get(req_id)
        if state is None:
            return None
        input_batch = getattr(self.base, "input_batch", None)
        block_table = getattr(input_batch, "block_table", None)
        if block_table is None:
            return None
        tables = _resolve_group_tables(block_table)
        gids = sorted(self._compressible_gids(len(tables)))
        groups: list[dict[str, Any]] = []
        total_kept_tokens = 0
        orig_len = effective_base_before_step(state, nct_before)
        if orig_len is None:
            orig_len = int(nct_before)
        orig_len = max(1, orig_len)
        for gid in gids:
            if gid >= len(tables):
                continue
            table = tables[gid]
            row = _row_block_ids(table, idx)
            if not row:
                continue
            bs = max(1, int(getattr(table, "block_size", 1) or 1))
            window = self._group_window(gid, state)
            if window <= 0:
                continue
            if stage == "decode" and not drop_core.should_drop(orig_len + int(scheduled), window):
                continue
            kept = drop_core.drop_block_ids(row, bs, window, int(self.cfg.start_size))
            if not kept or len(kept) >= len(row):
                registry.bump("skipped_no_shrink")
                continue
            if any(b < 0 for b in kept) or len(set(kept)) != len(kept):
                registry.bump("skipped_bad_row")
                continue
            ok = True
            if not self.cfg.dry_run:
                ok = _rewrite_row(table, idx, kept)
            if not ok:
                registry.bump("skipped_rewrite_failed")
                continue
            groups.append({
                "gid": gid,
                "block_size": bs,
                "block_ids_before": list(row),
                "block_ids_after": list(kept),
            })
            total_kept_tokens += len(kept) * bs
            registry.bump("applied")

        if not groups:
            return None
        state.apply_drop(total_kept_tokens, int(nct_before), self._step)
        core_params = (
            f"ini_size={self.cfg.ini_size:.3f} kv_class3={self.cfg.kv_class3:.3f} "
            f"stage={stage} window={self._group_window(gids[0], state) if gids else 0} "
            f"orig={orig_len} kept_tokens={total_kept_tokens} groups={len(groups)}"
        )
        if self.cfg.log_core:
            log_core(
                f"entered drop_block_ids req={req_id} stage={stage} "
                f"ini_size={self.cfg.ini_size:.3f} kv_class3={self.cfg.kv_class3:.3f} "
                f"kept_blocks={sum(len(g['block_ids_after']) for g in groups)}/"
                f"{sum(len(g['block_ids_before']) for g in groups)}"
            )
        return build_compression_event(
            req_id=req_id,
            step=self._step,
            press_name="SqueezeAttention",
            core_params=core_params,
            status="applied",
            stage=stage,
            cache_len_after=total_kept_tokens,
            retained_cache_len=total_kept_tokens,
            prefill_len=int(state.prefill_len or orig_len),
            scheduled_tokens=int(scheduled),
            num_computed_tokens=int(nct_before),
            groups=groups,
            stats={"calibrated": state.calibrated, "global_window": state.global_window},
        )

    # -- stale new_block_ids trimming (async scheduling) ---------------------------
    def _trim_stale_new_block_ids(self, scheduler_output: Any) -> None:
        req_data = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if req_data is None:
            return
        req_ids = getattr(req_data, "req_ids", None)
        new_block_ids = getattr(req_data, "new_block_ids", None)
        if not isinstance(req_ids, (list, tuple)) or not isinstance(new_block_ids, (list, tuple)):
            return
        idx_map = self._req_id_to_index()
        block_table = getattr(getattr(self.base, "input_batch", None), "block_table", None)
        tables = _resolve_group_tables(block_table) if block_table is not None else []
        for i, req_id in enumerate(req_ids):
            if i >= len(new_block_ids):
                continue
            entry = new_block_ids[i]
            if not isinstance(entry, (list, tuple)):
                continue
            nested = bool(entry) and isinstance(entry[0], (list, tuple))
            entries = list(entry) if nested else [entry]
            if not entries:
                continue
            row_idx = idx_map.get(req_id)
            if row_idx is None:
                continue
            scheduled = self._num_scheduled(scheduler_output, req_id)
            spec_pad = (self._num_spec + 1) if self._spec_decode_active else 0
            trimmed: list[Any] = []
            for gid, group_entry in enumerate(entries):
                if not isinstance(group_entry, (list, tuple)):
                    continue
                if gid >= len(tables):
                    trimmed.append(list(group_entry))
                    continue
                table = tables[gid]
                bs = max(1, int(getattr(table, "block_size", 1) or 1))
                try:
                    current_blocks = int(table.num_blocks_per_row[row_idx])
                except Exception:  # noqa: BLE001
                    current_blocks = len(_row_block_ids(table, row_idx))
                cap = current_blocks + blocks_needed_for(int(scheduled) + int(spec_pad), bs)
                trimmed.append(list(group_entry)[: max(0, cap)])
            if trimmed:
                new_block_ids[i] = trimmed[0] if not nested else trimmed

    # -- heartbeat -------------------------------------------------------------------
    def _heartbeat(self, events: list[dict[str, Any]]) -> None:
        if not self.cfg.step_log:
            return
        counters = registry.counters()
        core = (
            f"press=SqueezeAttention step_events={len(events)} "
            f"applied={counters.get('applied', 0)} "
            f"calibrated={counters.get('calibrated', 0)}"
        )
        registry.heartbeat(self._step, core=core)
