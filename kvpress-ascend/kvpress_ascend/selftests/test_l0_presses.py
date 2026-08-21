"""L0: press math (ratio validation, no-op, block selection)."""

from __future__ import annotations

from kvpress_ascend.presses import build_press
from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.presses.decoding_press import DecodingPress
from kvpress_ascend.presses.h2o import H2OPress
from kvpress_ascend.presses.knorm import KnormPress
from kvpress_ascend.presses.pyramidkv import PyramidKVPress
from kvpress_ascend.presses.snapkv import SnapKVPress
from kvpress_ascend.presses.streaming_llm import StreamingLLMPress
from kvpress_ascend.presses.tova import TOVAPress


def test_ratio_out_of_range():
    for cls in (SnapKVPress, StreamingLLMPress, H2OPress, PyramidKVPress, KnormPress, TOVAPress):
        for bad in (1.0, -0.1):
            try:
                cls(compression_ratio=bad)
                raise AssertionError(f"{cls.__name__} accepted ratio {bad}")
            except AssertionError:
                pass


def test_ratio_zero_is_noop():
    p = PressInput(req_id="r", block_ids=[1, 2, 3], block_size=16, total_tokens=48,
                   prefill_len=48, scores=[1.0, 2.0, 3.0])
    result = SnapKVPress(compression_ratio=0.0).compress(p)
    assert result.kept_block_ids == [1, 2, 3]
    assert result.stats["compressed"] is False


def test_empty_blocks_noop():
    p = PressInput(req_id="r", block_ids=[], block_size=16, total_tokens=0, prefill_len=0)
    for press in (SnapKVPress(), StreamingLLMPress(), H2OPress(), PyramidKVPress(),
                  KnormPress(), TOVAPress()):
        assert press.compress(p).kept_block_ids == []


def test_decoding_press_requires_scorer():
    try:
        DecodingPress(base_press=StreamingLLMPress())
        raise AssertionError("DecodingPress accepted a non-scorer press")
    except AssertionError:
        pass


def test_pyramidkv_beta():
    try:
        PyramidKVPress(compression_ratio=0.5, beta=0)
        raise AssertionError("beta=0 accepted")
    except AssertionError:
        pass


def test_knorm_fallback_without_scores():
    p = PressInput(req_id="r", block_ids=list(range(8)), block_size=16, total_tokens=128,
                   prefill_len=128)
    result = KnormPress(compression_ratio=0.5).compress(p)
    assert 0 < len(result.kept_block_ids) <= 8


def test_streaming_llm_layout():
    p = PressInput(req_id="r", block_ids=list(range(128)), block_size=16, total_tokens=2048,
                   prefill_len=2048)
    result = StreamingLLMPress(compression_ratio=0.5, start_size=32).compress(p)
    kept = result.kept_block_ids
    assert len(kept) < 128
    assert kept[-1] == 127  # tail protected
    assert 0 in kept and 1 in kept  # sink blocks


def test_h2o_short_scores_padded():
    p = PressInput(req_id="r", block_ids=list(range(8)), block_size=16, total_tokens=128,
                   prefill_len=128, scores=[1.0])
    result = H2OPress(compression_ratio=0.5).compress(p)
    assert result.kept_block_ids == sorted(result.kept_block_ids)
    assert len(result.kept_block_ids) <= 8


def test_build_press_unknown():
    try:
        build_press("NoSuchPress")
        raise AssertionError("unknown press accepted")
    except ValueError:
        pass
