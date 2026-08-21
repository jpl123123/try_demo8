"""Request compression state (per-request, worker side)."""

from __future__ import annotations

from typing import Any


class RequestState:
    """Per-request compression anchor state (triattention effective-base port).

    Attributes mirror the triattention abstraction: after a compression at
    logical progress ``nct_at_compress`` the request's effective cache length
    is ``cache_len_after``; at any later step with scheduler progress
    ``scheduler_nct`` the effective pre-step base is
    ``cache_len_after + (scheduler_nct - nct_at_compress)``.
    """

    __slots__ = (
        "req_id",
        "prefill_len",
        "compression_count",
        "cache_len_after",
        "nct_at_compress",
        "compressed_prefill",
        "last_seen_nct",
        "last_compress_step",
        "next_mid_anchor",
        "mid_anchored",
        "decode_done",
        "finished",
    )

    def __init__(self, req_id: Any, prefill_len: int) -> None:
        self.req_id = req_id
        self.prefill_len = int(prefill_len or 0)
        self.compression_count = 0
        self.cache_len_after = 0
        self.nct_at_compress = 0
        self.compressed_prefill = False
        self.last_seen_nct = 0
        self.last_compress_step = -1
        self.next_mid_anchor = 0
        self.mid_anchored = False
        self.decode_done = False
        self.finished = False

    def apply_compression(self, cache_len_after: int, nct_at_compress: int, step: int) -> None:
        self.compression_count += 1
        self.cache_len_after = int(cache_len_after)
        self.nct_at_compress = int(nct_at_compress)
        self.last_compress_step = int(step)

    @property
    def has_compressed(self) -> bool:
        return self.compression_count > 0


class RequestStateStore:
    """Holds :class:`RequestState` per req_id; finished requests are removed."""

    def __init__(self) -> None:
        self._states: dict[Any, RequestState] = {}

    def ensure(self, req_id: Any, prefill_len: int | None = None) -> RequestState:
        state = self._states.get(req_id)
        if state is None:
            state = RequestState(req_id, int(prefill_len or 0))
            self._states[req_id] = state
        elif prefill_len is not None and state.prefill_len == 0:
            state.prefill_len = int(prefill_len)
        return state

    def get(self, req_id: Any) -> RequestState | None:
        return self._states.get(req_id)

    def remove(self, req_id: Any) -> None:
        self._states.pop(req_id, None)

    def has_active_compressed_requests(self) -> bool:
        return any(s.compression_count > 0 and not s.finished for s in self._states.values())

    def __contains__(self, req_id: Any) -> bool:
        return req_id in self._states

    def __len__(self) -> int:
        return len(self._states)
