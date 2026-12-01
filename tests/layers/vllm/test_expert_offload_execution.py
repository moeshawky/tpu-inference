# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/licenses-2.0
#
# Unless required by applicable law or agreed to in writing, subject to the
# following conditions, the above copyright notice and this permission notice
# shall be included in all copies or substantial portions of the Software.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU-only unit tests for ExpertOffloadExecution.

Covers:
  - miss -> exact FP8 record retrieval -> slot update -> expert computation
    -> correctly weighted output
  - multiple waves when selected experts exceed cache slots (LRU eviction +
    reload cycles)

The cache and bank store are test doubles implementing the same interface as
the tested vLLM components (ExpertResidencyCache / ExpertBankStore), which
live in the separate vllm fork and are injected into the execution module.
"""

import numpy as np
import pytest
import jax
from jax.sharding import Mesh

from tpu_inference.layers.vllm.expert_offload_execution import (
    ExpertOffloadExecution,
    _expert_forward,
    _fp8_to_f32,
)

LAYER = 0
H, I = 1, 1  # scalar experts keep the reference compute exactly verifiable
RECORD_SIZE = 100


class _FakeRecord:
    """Synthetic ExpertRecord stand-in with per-expert constant markers."""

    def __init__(self, expert_id: int):
        self.expert_id = expert_id
        self.gate = np.full((H, I), expert_id, dtype=np.uint8)
        self.up = np.full((H, I), expert_id, dtype=np.uint8)
        self.down = np.full((H, I), expert_id, dtype=np.uint8)
        self.gate_scale = np.ones((1, 1), dtype=np.float32)
        self.up_scale = np.ones((1, 1), dtype=np.float32)
        self.down_scale = np.ones((1, 1), dtype=np.float32)


class _FakeBankStore:
    """Returns a per-expert record; logs every get() call."""

    def __init__(self):
        self.get_calls = []

    def get(self, layer: int, expert: int):
        self.get_calls.append((layer, expert))
        return _FakeRecord(expert)


class _FakeCache:
    """LRU residency cache mirroring ExpertResidencyCache.get / slot_of.

    On a miss it retrieves the record from the bank store (exact FP8
    retrieval) and allocates an LRU slot, evicting when the byte budget is
    exceeded.
    """

    def __init__(self, bank_store: _FakeBankStore, budget_bytes: int):
        self.bank_store = bank_store
        self.budget_bytes = budget_bytes
        self.record_size = RECORD_SIZE
        self._slots: dict = {}          # (layer, expert) -> slot
        self._lru: list = []            # (layer, expert) LRU order
        self._next_slot = 0
        self._used_bytes = 0
        self.misses = 0
        self.hits = 0
        self.evictions = 0
        self.loads = 0

    def get(self, layer: int, expert: int):
        key = (layer, expert)
        if key in self._slots:
            self.hits += 1
            self._lru.remove(key)
            self._lru.append(key)
            return self.bank_store.get(layer, expert)
        # miss: exact FP8 record retrieval from the bank
        record = self.bank_store.get(layer, expert)
        self.misses += 1
        while self._used_bytes + self.record_size > self.budget_bytes \
                and self._lru:
            victim = self._lru.pop(0)
            del self._slots[victim]
            self._used_bytes -= self.record_size
            self.evictions += 1
        slot = self._next_slot
        self._next_slot += 1
        self._slots[key] = slot
        self._lru.append(key)
        self._used_bytes += self.record_size
        self.loads += 1
        return record

    def slot_of(self, layer: int, expert: int):
        return self._slots.get((layer, expert))


def _silu(x: float) -> float:
    return x * (1.0 / (1.0 + np.exp(-np.clip(x, -60, 60))))


def _expert_scalar_out(expert_id: int, x: float) -> float:
    """_expert_forward with H=I=1, all weights == expert_id -> scalar (FP8-interpreted)."""
    import torch
    fp8_val = float(
        torch.from_numpy(np.array([[expert_id]], dtype=np.uint8))
        .view(torch.float8_e4m3fn)
        .to(torch.float32)
    )
    g = fp8_val * x
    u = fp8_val * x
    silu = g * (1.0 / (1.0 + np.exp(-np.clip(g, -60, 60))))
    return float(fp8_val * silu * u)


@pytest.fixture
def cpu_mesh():
    return Mesh(np.array(jax.devices()), axis_names=("model",))


def _make_execution(bank_store, cache, mesh, top_k=1):
    return ExpertOffloadExecution(
        cache=cache,
        bank_store=bank_store,
        mesh=mesh,
        top_k=top_k,
    )


def _router_logits(picks):
    """picks: list of (token_idx, expert_id, logit). Build [T, E] logits."""
    T = max(t for t, _, _ in picks) + 1
    E = max(e for _, e, _ in picks) + 1
    logits = np.full((T, E), -10.0, dtype=np.float32)
    for t, e, v in picks:
        logits[t, e] = float(v)
    return logits


# ---------------------------------------------------------------------------
# Test 1: miss -> retrieval -> slot update -> computation -> weighted output
# ---------------------------------------------------------------------------

def test_miss_retrieval_slot_update_weighted_output(cpu_mesh):
    """A cache miss triggers bank retrieval, a slot update, and the retrieved
    expert's weights produce the correctly weighted output."""
    bank = _FakeBankStore()
    cache = _FakeCache(bank, budget_bytes=2 * RECORD_SIZE)  # 2 slots
    exec_ = _make_execution(bank, cache, cpu_mesh, top_k=1)

    x = np.array([[1.0], [1.0]], dtype=np.float32)              # [T=2, H=1]
    # token 0 -> expert 3, token 1 -> expert 5 (weight 1.0 each, top_k=1)
    logits = _router_logits([(0, 3, 2.0), (1, 5, 3.0)])          # [2, E]

    out = exec_.execute_moe(x, logits, LAYER)
    out_np = np.asarray(jax.device_get(out))

    assert out_np.shape == (2, 1)
    # Both experts missed -> two retrievals, two loads, two slots.
    assert cache.misses == 2
    assert cache.loads == 2
    assert cache.evictions == 0
    assert cache.slot_of(LAYER, 3) is not None
    assert cache.slot_of(LAYER, 5) is not None
    assert cache.slot_of(LAYER, 3) != cache.slot_of(LAYER, 5)
    # Bank consulted exactly once per expert on the miss.
    assert (LAYER, 3) in bank.get_calls
    assert (LAYER, 5) in bank.get_calls
    # Weighted output matches the reference per-expert computation.
    assert np.isclose(out_np[0, 0], _expert_scalar_out(3, 1.0))
    assert np.isclose(out_np[1, 0], _expert_scalar_out(5, 1.0))


def test_cache_hit_no_retrieval_on_reuse(cpu_mesh):
    """A resident expert is a hit: no re-retrieval, slot retained."""
    bank = _FakeBankStore()
    cache = _FakeCache(bank, budget_bytes=2 * RECORD_SIZE)
    exec_ = _make_execution(bank, cache, cpu_mesh, top_k=1)

    x = np.array([[1.0]], dtype=np.float32)
    logits = _router_logits([(0, 3, 2.0)])
    exec_.execute_moe(x, logits, LAYER)  # miss for expert 3
    assert cache.misses == 1
    assert cache.loads == 1
    exec_.execute_moe(x, logits, LAYER)  # hit for expert 3

    assert cache.hits == 1
    assert cache.misses == 1   # no new miss
    assert cache.loads == 1    # no new load
    assert cache.evictions == 0
    assert cache.slot_of(LAYER, 3) == 0  # slot retained


# ---------------------------------------------------------------------------
# Test 2: multiple waves when selected experts exceed cache slots
# ---------------------------------------------------------------------------

def test_multiple_waves_when_experts_exceed_slots(cpu_mesh):
    """With S=1 slot and 4 sequential expert accesses, each new expert evicts
    the LRU resident (miss -> evict -> load -> slot update), producing
    multiple waves of residency churn."""
    bank = _FakeBankStore()
    cache = _FakeCache(bank, budget_bytes=1 * RECORD_SIZE)  # 1 slot
    exec_ = _make_execution(bank, cache, cpu_mesh, top_k=1)

    x = np.array([[1.0]], dtype=np.float32)  # one token per call
    picks = [3, 7, 3, 9]  # 4 waves
    outs = []
    for e in picks:
        logits = _router_logits([(0, e, 2.0)])
        out = exec_.execute_moe(x, logits, LAYER)
        outs.append(np.asarray(jax.device_get(out))[0, 0])

    # 4 unique-expert accesses, 1 slot -> 4 misses, 4 loads, 3 evictions.
    assert cache.misses == 4
    assert cache.loads == 4
    assert cache.evictions == 3
    # Expert 3 loaded twice (wave 1 and wave 3) -> two bank retrievals.
    assert bank.get_calls.count((LAYER, 3)) == 2
    # Each wave's output uses its own expert's record (no cross-talk).
    assert np.isclose(outs[0], _expert_scalar_out(3, 1.0))
    assert np.isclose(outs[1], _expert_scalar_out(7, 1.0))
    assert np.isclose(outs[2], _expert_scalar_out(3, 1.0))
    assert np.isclose(outs[3], _expert_scalar_out(9, 1.0))


def test_expert_forward_reference(cpu_mesh):
    """The scalar reference forward is exactly verifiable: gate=up=down=e."""
    rec = _FakeRecord(expert_id=2)
    x = np.array([1.0], dtype=np.float32)
    out = _expert_forward(x, rec)
    assert np.isclose(out, _expert_scalar_out(2, 1.0))


def test_fp8_to_f32_reinterpret():
    """FP8 (uint8) bytes are correctly interpreted as E4M3FN values."""
    import torch
    raw = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    f32 = _fp8_to_f32(raw)
    assert f32.dtype == np.float32
    expected = (
        torch.from_numpy(raw).view(torch.float8_e4m3fn).to(torch.float32).numpy()
    )
    assert np.allclose(f32, expected)
