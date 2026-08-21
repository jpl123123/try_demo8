"""KVPressModelRunner: the worker-side compression proxy.

Wraps the base model runner; at the START of ``execute_model`` it runs the
compression pass (anchored on the PRE-step rows — skill §4.4 anchor
semantics), rewrites the block-table rows per compressible group, trims stale
``new_block_ids`` (async scheduling), arms the effective-input overrides for
the base execute, and emits compression events for the scheduler-side
reclaim.
"""

from __future__ import annotations

from typing import Any

from kvpress_ascend.core import block_selection
from kvpress_ascend.core.events import build_compression_event
from kvpress_ascend.core.kv_readers import gather_dense_keys, key_norm_scores
from kvpress_ascend.core.overrides import (
    blocks_needed_for,
    build_request_overrides,
    effective_base_before_step,
)
from kvpress_ascend.core.state import RequestStateStore
from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.input_override import (
    clear_active_overrides,
    overrides_consumed,
    prep_patch_installed,
    set_active_overrides,
)
from kvpress_ascend.log import log_core, logger
from kvpress_ascend.presses import build_press
from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.registry import registry


# ---------------------------------------------------------------------------
# row helpers (BlockTable surface verified in vllm_ascend/worker/block_table.py)
# ---------------------------------------------------------------------------

def _row_block_ids(table: Any, row_idx: int) -> list[int]:
    """Read a row's physical block ids (graceful: [] on any failure)."""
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
    """Rewrite one block-table row to ``kept_ids`` (replace semantics).

    Uses ``BlockTable.add_row`` (sets count=0 then appends — verified in
    vllm_ascend/worker/block_table.py:125) and re-asserts the count.  Any
    failure returns False (fail-soft; the row stays untouched).
    """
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
            n = min(len(ids), width)
            np_buf[row_idx, :width] = 0
            if n > 0:
                np_buf[row_idx, :n] = ids[:n]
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
        ns = int(getattr(runner, "num_spec_tokens", 0) or 0)
        if ns > 0:
            return True
    except Exception:  # noqa: BLE001
        pass
    sc = getattr(runner, "speculative_config", None)
    if sc is not None:
        try:
            n = int(getattr(sc, "num_speculative_tokens", 0) or 0)
            if n > 0:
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
# the proxy
# ---------------------------------------------------------------------------

class KVPressModelRunner:
    """Worker-side compression proxy over the base model runner."""

    def __init__(self, base_runner: Any, cfg: KVPressAscendConfig) -> None:
        self.base = base_runner
        self.cfg = cfg
        self.state_store = RequestStateStore()
        self._pending_events: list[dict[str, Any]] = []
        self._step = 0
        self._gate_warned = False
        self._press = None
        self._press_error: str | None = None
        if cfg.enabled:
            try:
                self._press = build_press(cfg.press_name)
            except Exception as exc:  # noqa: BLE001
                self._press_error = f"{type(exc).__name__}: {exc}"
                logger.warning("kvpress-ascend press %r build failed: %s", cfg.press_name, self._press_error)
        self._spec_decode_active = _detect_spec_decode(base_runner)
        self._num_spec = _num_spec_tokens(base_runner)
        try:
            base_runner._kvpress_ascend_proxy = self  # seam probe (sandbox s05)
        except Exception:  # noqa: BLE001
            pass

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
                logger.warning("kvpress-ascend compression pass failed (fail-soft): %s: %s",
                               type(exc).__name__, exc)
            self._trim_stale_new_block_ids(scheduler_output)

            overrides = build_request_overrides(
                self.state_store, scheduler_output, self._req_id_to_index()
            )
            set_active_overrides(overrides)
            try:
                out = self.base.execute_model(scheduler_output, intermediate_tensors)
                base_called = True
            finally:
                consumed = overrides_consumed()
                clear_active_overrides()
                if overrides and prep_patch_installed() and not consumed:
                    logger.error(
                        "kvpress-ascend overrides armed but not consumed by _prepare_inputs "
                        "(install mismatch?)"
                    )
            self._cleanup_finished(scheduler_output)
            if events:
                self._pending_events.extend(events)
            self._heartbeat(events)
            return out
        except Exception as exc:  # noqa: BLE001
            registry.bump("skipped_error")
            logger.warning("kvpress-ascend execute_model wrapper failed (fail-soft): %s: %s",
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

    # -- spec gate --------------------------------------------------------------
    def _spec_gate_active(self) -> bool:
        if not self.cfg.disable_spec:
            return False
        if not self._gate_warned:
            self._gate_warned = True
            logger.warning(
                "KVPRESS_ASCEND_DISABLE_SPEC=1: kvpress compression disabled "
                "under speculative decoding (kill switch)"
            )
        return True

    def _compressible_gids(self, n_groups: int) -> set[int]:
        if self._spec_decode_active:
            gids = set(self.cfg.spec_compress_gids)
        else:
            gids = set(range(int(n_groups)))
        return {g for g in gids if 0 <= g < int(n_groups)}

    # -- scheduler-output accessors (fake + real vllm V1) ------------------------
    def _req_id_to_index(self) -> dict[Any, int]:
        input_batch = getattr(self.base, "input_batch", None)
        mapping = getattr(input_batch, "req_id_to_index", None)
        if isinstance(mapping, dict):
            return mapping
        return {}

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
                if isinstance(item, (list, tuple)):
                    yield item[0]
                else:
                    yield item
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
        """Resolve the prompt length for a request.

        Real-machine order (2026-08-21 feedback): the runner's ``requests``
        dict is populated by the base ``_update_states`` DURING the first
        execute — AFTER our registration.  Resolution must therefore fall
        back to the input-batch ``num_prompt_tokens`` mirror and be
        re-attempted lazily on later steps (triattention-style backfill).
        """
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

    # -- lifecycle ----------------------------------------------------------------
    def _register_new_requests(self, scheduler_output: Any) -> None:
        for req_id in self._iter_new(scheduler_output):
            self.state_store.ensure(req_id, self._prefill_len_for(req_id))

    def _cleanup_finished(self, scheduler_output: Any) -> None:
        for req_id in self._iter_finished(scheduler_output):
            self.state_store.remove(req_id)

    # -- triggers -----------------------------------------------------------------
    def _prefill_complete(self, state: Any, nct_before: int, scheduled: int,
                          scheduler_output: Any, req_id: Any) -> bool:
        plen = int(state.prefill_len or 0)
        if plen <= 0:
            return False
        if plen < int(self.cfg.min_compress_tokens):
            return False
        if req_id in set(self._iter_new(scheduler_output)):
            return False  # still writing this step; compress next step
        # G1/A5: before + sched >= prefill (before may be 0); G20 补检:
        # last_before < prefill <= nct_before
        if nct_before + scheduled >= plen:
            return True
        last_seen = int(getattr(state, "last_seen_nct", 0) or 0)
        return last_seen < plen <= nct_before

    def _mid_prefill_trigger(self, state: Any, nct_before: int, scheduled: int) -> bool:
        if not self.cfg.mid_prefill:
            return False
        plen = int(state.prefill_len or 0)
        if plen <= 0 or plen < int(self.cfg.min_compress_tokens):
            return False
        if state.compressed_prefill:
            return False
        if nct_before + scheduled >= plen:
            return False  # completion handles it
        anchor = int(getattr(state, "next_mid_anchor", 0) or 0)
        if anchor <= 0:
            anchor = int(self.cfg.mid_prefill_budget)
        if nct_before + scheduled >= anchor:
            state.next_mid_anchor = anchor + int(self.cfg.mid_prefill_refresh)
            return True
        return False

    def _decode_interval_trigger(self, state: Any, nct_before: int, scheduled: int) -> bool:
        press = self._press
        if press is None or not hasattr(press, "should_compress"):
            return False
        effective = effective_base_before_step(state, nct_before)
        if effective is None:
            effective = int(nct_before)
        try:
            return bool(press.should_compress(
                step=self._step,
                last_compress_step=int(getattr(state, "last_compress_step", -1) or -1),
                cache_len=effective + int(scheduled),
            ))
        except Exception:  # noqa: BLE001
            return False

    # -- compose mode (skill §2.3d / §5.5): squeeze decides HOW MANY ------------
    def _squeeze_proxy_present(self) -> bool:
        """Is a SqueezeModelRunnerProxy in the chain (self or any base)?
        (Attribute probe — never imports the other package, bug C4.)"""
        if getattr(self, "_squeeze_ascend_proxy", None) is not None:
            return True
        node = self.base
        seen: set[int] = set()
        while node is not None and id(node) not in seen:
            if getattr(node, "_squeeze_ascend_proxy", None) is not None:
                return True
            seen.add(id(node))
            node = getattr(node, "base", None)
        return False

    def _compose_active(self) -> bool:
        """Pure-env detection (bug D4 / F4): both gates on, no explicit
        primary|defer policy, AND the squeeze proxy is actually installed in
        this worker's runner chain (workbench spec tests set both gates but
        construct single-proxy chains — those must NOT defer)."""
        import os

        kvpress_policy = (os.environ.get("KVPRESS_ASCEND_POLICY") or "").strip().lower()
        squeeze_policy = (os.environ.get("SQZ_ASCEND_POLICY") or "").strip().lower()
        if kvpress_policy in ("primary", "defer") or squeeze_policy in ("primary", "defer"):
            return False
        if not self.cfg.enabled:
            return False
        squeeze_on = os.environ.get("squeeze", "0").strip().lower() in {
            "1", "true", "yes", "on",
        } or os.environ.get("SQZ_ASCEND_ENABLE", "0").strip().lower() in {
            "1", "true", "yes", "on",
        }
        return squeeze_on and self._squeeze_proxy_present()

    def _compose_budget(self, req_id: Any, gid: int) -> int | None:
        """Read the squeeze-published per-group window (runner attribute bridge)."""
        if not self._compose_active():
            return None
        bridge = getattr(self.base, "_squeeze_ascend_windows", None)
        if not isinstance(bridge, dict):
            return None
        by_req = bridge.get(int(gid))
        if not isinstance(by_req, dict):
            return None
        window = by_req.get(req_id)
        if not isinstance(window, int) or window <= 0:
            return None
        return int(window)

    # -- compression pass -----------------------------------------------------------
    def _compression_pass(self, scheduler_output: Any) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for req_id, nct_before in self._iter_cached(scheduler_output):
            state = self.state_store.get(req_id)
            if state is None or state.finished:
                continue
            state.last_seen_nct = int(nct_before)
            # Lazy backfill: prefill_len may only be resolvable after the base
            # runner's _update_states populated its request mirrors.
            if state.prefill_len <= 0:
                state.prefill_len = self._prefill_len_for(req_id)
                if state.prefill_len <= 0:
                    registry.bump("skipped_no_prefill_len")
                    continue
            scheduled = self._num_scheduled(scheduler_output, req_id)

            if self._mid_prefill_trigger(state, nct_before, scheduled):
                event = self._compress_one(req_id, scheduler_output, "mid_prefill",
                                           nct_before, scheduled)
                if event:
                    events.append(event)
                    continue
            if not state.compressed_prefill:
                if self._prefill_complete(state, nct_before, scheduled, scheduler_output, req_id):
                    event = self._compress_one(req_id, scheduler_output, "prefill",
                                               nct_before, scheduled)
                    if event:
                        events.append(event)
            elif self._decode_interval_trigger(state, nct_before, scheduled):
                event = self._compress_one(req_id, scheduler_output, "decode_interval",
                                           nct_before, scheduled)
                if event:
                    events.append(event)
        return events

    def _layer_scores(self, req_id: Any, gid: int, row: list[int],
                      block_size: int, orig_len: int) -> list[float] | None:
        """Best-effort per-token scores for the group's layers (mean over
        layers; capped by ``score_max_layers``).  Returns None when the KV
        tensors are unavailable (the press falls back to recency — bug D2)."""
        runner = self.base
        kv_config = getattr(runner, "kv_cache_config", None)
        groups = getattr(kv_config, "kv_cache_groups", None)
        if groups is None or gid >= len(groups):
            return None
        group = groups[gid]
        layer_names = getattr(group, "layer_names", None)
        if not isinstance(layer_names, (list, tuple)) or not layer_names:
            return None
        static_ctx = getattr(getattr(runner, "compilation_config", None),
                             "static_forward_context", None) or {}
        layers = layer_names
        if len(layers) > 8:  # score cap (triattention Ascend default)
            layers = layers[:: max(1, len(layers) // 8)][:8]
        score_vectors: list[list[float]] = []
        for layer_name in layers:
            try:
                module = static_ctx.get(layer_name)
                if module is None:
                    continue
                kv_cache = getattr(module, "kv_cache", None)
                if kv_cache is None or not isinstance(kv_cache, (list, tuple)) or len(kv_cache) < 2:
                    continue
                key_cache = kv_cache[0]
                if key_cache is None:
                    continue
                dense = gather_dense_keys(key_cache, row, block_size, device="cpu")
                if dense is None:
                    continue
                scores = key_norm_scores(dense)
                if len(scores) >= orig_len:
                    score_vectors.append(scores[:orig_len])
            except Exception:  # noqa: BLE001
                continue
        if not score_vectors:
            return None
        return block_selection.mean_scores(score_vectors, int(orig_len))

    def _tail_protect(self, row: list[int], kept: list[int]) -> list[int]:
        """The last block always survives (current write + in-flight draft
        slots) — the MTP 0%-acceptance root cause (bug E1/E2)."""
        if not row or not kept:
            return list(kept)
        kept = list(kept)
        if row[-1] not in kept:
            kept.append(row[-1])
        return kept

    def _compress_one(self, req_id: Any, scheduler_output: Any, reason: str,
                      nct_before: int, scheduled: int) -> dict[str, Any] | None:
        idx = self._req_id_to_index().get(req_id)
        if idx is None:
            registry.bump("skipped_no_row")
            return None
        state = self.state_store.get(req_id)
        if state is None or self._press is None:
            return None
        input_batch = getattr(self.base, "input_batch", None)
        block_table = getattr(input_batch, "block_table", None)
        if block_table is None:
            return None
        tables = _resolve_group_tables(block_table)
        gids = sorted(self._compressible_gids(len(tables)))
        groups: list[dict[str, Any]] = []
        total_kept_tokens = 0
        if reason == "prefill":
            # Completion re-anchor on the FULL prompt length (bug G17: after
            # mid-prefill anchors the effective length is short, but the row
            # holds the whole prompt — the press must see the full prompt).
            orig_len = int(state.prefill_len or nct_before)
        else:
            orig_len = effective_base_before_step(state, nct_before)
            if orig_len is None:
                orig_len = int(nct_before)
        orig_len = max(1, orig_len)
        kept_all: list[list[int]] = []
        for gid in gids:
            if gid >= len(tables):
                continue
            table = tables[gid]
            row = _row_block_ids(table, idx)
            if not row:
                registry.bump("skipped_empty_row")
                continue
            bs = int(getattr(table, "block_size", 1) or 1)
            if bs <= 0:
                bs = 1
            scores = self._layer_scores(req_id, gid, row, bs, orig_len)
            budget = self._compose_budget(req_id, gid)
            if self._compose_active() and budget is None and reason == "prefill":
                # Completion compression waits one step for the squeeze budget
                # (install-order race; G20 re-check fires next step).  Mid /
                # decode anchors proceed with the press's own ratio.
                registry.bump("compose_wait_budget")
                continue
            if budget is not None:
                registry.bump("compose_budget_used")
            # Physical-capacity clamp: the press input must never exceed what
            # the row actually holds.  Logical effective length (mid-prefill /
            # decode) and the completion re-anchor (full prompt) both describe
            # the coordinate space, NOT the physical row, which only contains
            # kept + appended tokens (2026-08-21 real-machine fix).
            row_capacity = len(row) * bs
            press_tokens = max(1, min(orig_len, row_capacity))
            p = PressInput(
                req_id=req_id,
                block_ids=row,
                block_size=bs,
                total_tokens=press_tokens,
                prefill_len=int(state.prefill_len or orig_len),
                scores=scores,
                layer_idx=0,
                num_layers=1,
                budget_tokens=budget,
            )
            try:
                result = self._press.compress(p)
                kept = self._tail_protect(row, result.kept_block_ids)
            except Exception as exc:  # noqa: BLE001
                registry.bump("skipped_error")
                logger.warning("kvpress-ascend press compress failed req=%s gid=%d: %s",
                               req_id, gid, exc)
                continue
            if not kept:
                registry.bump("skipped_empty_keep")
                continue
            if len(kept) >= len(row):
                registry.bump("skipped_no_shrink")
                continue
            # validate ids (bug G9/B8: never let a bad id reach the device)
            if any(b < 0 for b in kept) or len(set(kept)) != len(kept):
                registry.bump("skipped_bad_row")
                logger.warning("kvpress-ascend kept ids invalid req=%s gid=%d kept=%s",
                               req_id, gid, kept)
                continue
            ok = True
            if not self.cfg.dry_run:
                ok = _rewrite_row(table, idx, kept)
            if not ok:
                registry.bump("skipped_rewrite_failed")
                logger.warning("kvpress-ascend row rewrite failed req=%s gid=%d (row untouched)",
                               req_id, gid)
                continue
            kept_all.append(kept)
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

        state.apply_compression(total_kept_tokens, int(nct_before), self._step)
        if reason == "prefill":
            state.compressed_prefill = True
        if reason == "mid_prefill":
            state.mid_anchored = True

        ratio = float(self.cfg.ratio)
        core_params = (
            f"ratio={ratio:.3f} press={self.cfg.press_name} reason={reason} "
            f"orig={orig_len} kept_tokens={total_kept_tokens} groups={len(groups)}"
        )
        if self.cfg.log_core:
            log_core(
                f"press={self.cfg.press_name} entered compress() req={req_id} "
                f"reason={reason} ratio={ratio:.3f} orig={orig_len} "
                f"kept_blocks={sum(len(g['block_ids_after']) for g in groups)}/"
                f"{sum(len(g['block_ids_before']) for g in groups)}"
            )
        stats: dict[str, Any] = {"groups": len(groups)}
        if self._press_error:
            stats["press_error"] = self._press_error

        return build_compression_event(
            req_id=req_id,
            step=self._step,
            press_name=self.cfg.press_name,
            core_params=core_params,
            status="applied",
            reason=reason,
            cache_len_after=total_kept_tokens,
            retained_cache_len=total_kept_tokens,
            prefill_len=int(state.prefill_len or orig_len),
            scheduled_tokens=int(scheduled),
            num_computed_tokens=int(nct_before),
            groups=groups,
            stats=stats,
        )

    # -- stale new_block_ids trimming (async scheduling, bug E-series) -------------
    def _trim_stale_new_block_ids(self, scheduler_output: Any) -> None:
        req_data = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if req_data is None:
            return
        req_ids = getattr(req_data, "req_ids", None)
        new_block_ids = getattr(req_data, "new_block_ids", None)
        if not isinstance(req_ids, (list, tuple)) or not isinstance(new_block_ids, (list, tuple)):
            return
        nct_list = getattr(req_data, "num_computed_tokens", None)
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

    # -- heartbeat ------------------------------------------------------------------
    def _heartbeat(self, events: list[dict[str, Any]]) -> None:
        if not self.cfg.step_log:
            return
        counters = registry.counters()
        core = (
            f"press={self.cfg.press_name} step_events={len(events)} "
            f"completed={counters.get('applied', 0)} "
            f"skipped={counters.get('skipped_no_shrink', 0) + counters.get('skipped_empty_row', 0)}"
        )
        registry.heartbeat(self._step, core=core)
