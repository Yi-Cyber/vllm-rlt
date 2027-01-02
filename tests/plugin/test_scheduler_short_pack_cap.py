"""Regression tests for the short-prompt prefill pack cap."""

from types import SimpleNamespace

from tests.plugin._scheduler_helpers import request
from vllm_rlt.core.batch_builder import LoopBatchBuilder
from vllm_rlt.core.ready_queue import ReadyQueueView


def _scheduler(batch_scheduler_factory, *, slots=8):
    return batch_scheduler_factory(
        tokens=8256,
        slots=slots,
        max_model_len=2048,
        num_kv_blocks=512,
        block_size=64,
        text_config=SimpleNamespace(model_type="arloop", loop_count=2),
        architecture="ARLoopForCausalLM",
    )


def _builder(s):
    ready = s._collect_ready_work(False, s._prefill_capacity())
    return ready, LoopBatchBuilder(s, ReadyQueueView(s, ready), s._prefill_capacity())


def test_short_prefill_burst_caps_pack_and_keeps_total_budget(batch_scheduler_factory):
    s = _scheduler(batch_scheduler_factory)
    s.add_request(request("a", prompt=[1] * 400, max_tokens=4))
    s.add_request(request("b", prompt=[1] * 400, max_tokens=4))
    ready, builder = _builder(s)
    assert builder.pack_token_cap == 640
    packed = builder.pack(ready, cross=False, reserve=False)
    assert packed
    assert 0 < sum(item.token_count for item in packed) <= 640


def test_lone_short_prompt_keeps_full_budget(batch_scheduler_factory):
    s = _scheduler(batch_scheduler_factory)
    s.add_request(request("lone", prompt=[1] * 800, max_tokens=4))
    ready, builder = _builder(s)
    assert builder.pack_token_cap == 0
    packed = builder.pack(ready, cross=False, reserve=False)
    assert sum(item.token_count for item in packed) > 640


def test_long_prompt_burst_is_not_capped(batch_scheduler_factory):
    s = _scheduler(batch_scheduler_factory)
    for name in ("a", "b"):
        s.add_request(request(name, prompt=[1] * 1200, max_tokens=4))
    _, builder = _builder(s)
    assert builder.pack_token_cap == 0


def test_large_active_set_keeps_full_budget(batch_scheduler_factory):
    s = _scheduler(batch_scheduler_factory, slots=8)
    for index in range(9):
        s.add_request(request(f"r{index}", prompt=[1] * 100, max_tokens=4))
    _, builder = _builder(s)
    assert builder.pack_token_cap == 0
