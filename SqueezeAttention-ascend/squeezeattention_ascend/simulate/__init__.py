"""SqueezeAttention-ascend simulate package."""

from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeBlockTable,
    FakeInputBatch,
    FakeMultiGroupBlockTable,
    FakeRequest,
    FakeScheduler,
    FakeSchedulerOutput,
    FakeSingleTypeManager,
)

__all__ = [
    "FakeBlockPool",
    "FakeBlockTable",
    "FakeInputBatch",
    "FakeMultiGroupBlockTable",
    "FakeRequest",
    "FakeScheduler",
    "FakeSchedulerOutput",
    "FakeSingleTypeManager",
]
