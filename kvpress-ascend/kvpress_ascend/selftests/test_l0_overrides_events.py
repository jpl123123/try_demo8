"""L0: effective-override math + event transport."""

from __future__ import annotations

import pickle

from kvpress_ascend.core.events import (
    KVPressEventBag,
    attach_events,
    build_compression_event,
    read_events,
)
from kvpress_ascend.core.overrides import (
    RequestOverride,
    blocks_needed_for,
    build_effective_slot_positions,
    build_request_overrides,
    clamp_seq_len_to_capacity,
    effective_base_before_step,
    effective_seq_len,
)
from kvpress_ascend.core.state import RequestStateStore

import numpy as np


def _state(cache_len_after=1024, nct_at_compress=2048, compression_count=1):
    class S:
        pass

    s = S()
    s.cache_len_after = cache_len_after
    s.nct_at_compress = nct_at_compress
    s.compression_count = compression_count
    return s


def test_effective_base_math():
    state = _state()
    assert effective_base_before_step(state, 2049) == 1025
    assert effective_base_before_step(state, 2048) == 1024
    assert effective_base_before_step(None, 2048) is None
    assert effective_base_before_step(_state(compression_count=0), 2048) is None


def test_overrides_build():
    store = RequestStateStore()
    state = store.ensure("r1", prefill_len=2048)
    state.compression_count = 1
    state.cache_len_after = 1024
    state.nct_at_compress = 2048

    class Out:
        cached = [("r1", 2049)]

    overrides = build_request_overrides(store, Out(), {"r1": 0})
    assert 0 in overrides
    assert overrides[0].effective_base == 1025
    assert overrides[0].pos_delta == 1025 - 2049


def test_slot_positions():
    positions = np.array([2048, 2049, 2048, 2049, 2050], dtype=np.int64)
    req_indices = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    overrides = {
        0: RequestOverride(0, 1024, -1024),
        1: RequestOverride(1, 2048, 0),
    }
    out = build_effective_slot_positions(positions, req_indices, overrides)
    assert list(out[:2]) == [1024, 1025]
    assert list(out[2:]) == [2048, 2049, 2050]
    assert build_effective_slot_positions(positions, req_indices, {}) is None


def test_seq_len_and_blocks():
    assert effective_seq_len(1024, 4) == 1028
    assert clamp_seq_len_to_capacity(1028, 1040) == 1028
    assert clamp_seq_len_to_capacity(1028, 1024) == 1024
    assert clamp_seq_len_to_capacity(1028, None) == 1028
    assert blocks_needed_for(1024, 16) == 64
    assert blocks_needed_for(1025, 16) == 65


def _event():
    return build_compression_event(
        req_id="r1", step=3, press_name="SnapKV", core_params="ratio=0.5",
        status="applied", reason="prefill", cache_len_after=1024,
        retained_cache_len=1024, prefill_len=2048, scheduled_tokens=0,
        num_computed_tokens=2048,
        groups=[{"gid": 0, "block_size": 16, "block_ids_before": [1, 2, 3, 4],
                 "block_ids_after": [1, 4]}],
        stats={"kept": 1024},
    )


def test_event_pickle_round_trip():
    bag = KVPressEventBag([_event()])
    restored = pickle.loads(pickle.dumps(bag))
    assert restored.events[0]["groups"][0]["block_ids_after"] == [1, 4]


def test_event_attach_read():
    output = type("Out", (), {})()
    _, attached = attach_events(output, [_event()])
    assert attached is True
    assert read_events(output)[0]["req_id"] == "r1"


def test_event_attach_none():
    output, attached = attach_events(None, [_event()])
    assert output is None and attached is False
    assert read_events(None) == []
