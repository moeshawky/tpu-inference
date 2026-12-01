"""Connects router output to host-backed expert retrieval.

Synchronization boundary at MoE-layer granularity:

- Router output is extracted host-side (``jax.device_get`` on the traced
  value) so routing decisions are made outside the JIT trace.
- Expert IDs determine cache hits/misses through ``ExpertResidencyCache``.
- Misses trigger exact FP8 record retrieval from ``ExpertBankStore`` plus a
  slot update (evict LRU, load record, push to device slot).
- Expert computation uses the updated slot mapping and produces the
  correctly weighted output.

The ``cache`` and ``bank_store`` are injected duck-typed dependencies so
this module stays free of the vLLM fork:

    cache.get(layer, expert) -> ExpertRecord   # hit or miss+load
    cache.slot_of(layer, expert) -> int | None # current slot
    bank_store.get(layer, expert) -> ExpertRecord  # exact FP8 record

A ``compute_fn`` may be injected for the device expert matmul; a numpy
reference implementation is used when none is provided (CPU-testable).
"""

from __future__ import annotations

from typing import Callable, Optional

import jax
import jax.numpy as jnp
import numpy as np


# ---------------------------------------------------------------------------
# Reference (CPU) expert computation. Production swaps this for the TPU
# GMM/fused kernel via ``compute_fn``.
# ---------------------------------------------------------------------------

def _fp8_to_f32(raw_uint8: np.ndarray) -> np.ndarray:
    """Reinterpret FP8 E4M3FN bytes as float32 for reference compute."""
    import torch
    return torch.from_numpy(raw_uint8).view(torch.float8_e4m3fn).to(torch.float32).numpy()


def _expert_forward(x: np.ndarray, record) -> np.ndarray:
    """Single-expert forward: down(silu(gate @ x) * (up @ x)).

    record.gate/up: (H, I) uint8 FP8; record.down: (I, H) uint8 FP8.
    x: (H,) float32. Returns (H,) float32.
    """
    gate = _fp8_to_f32(record.gate)   # (H, I)
    up = _fp8_to_f32(record.up)       # (H, I)
    down = _fp8_to_f32(record.down)   # (I, H)
    g = gate.T @ x                    # (I,)
    u = up.T @ x                      # (I,)
    silu = g * (1.0 / (1.0 + np.exp(-np.clip(g, -60, 60))))
    return down @ (silu * u)          # (H,)


class ExpertOffloadExecution:
    """Connects router output to host-backed expert retrieval.

    Args:
        cache: Residency cache with ``get(layer, expert)`` and
            ``slot_of(layer, expert)``.
        bank_store: Bank store with ``get(layer, expert)`` returning the
            exact FP8 ``ExpertRecord`` on a miss.
        mesh: JAX device mesh (carried for device_put sharding).
        top_k: Number of experts selected per token.
        compute_fn: Optional ``(hidden_states, records, slot_map,
            topk_ids, weights, layer_idx) -> output`` override for the
            device expert matmul. Defaults to a numpy reference.
    """

    def __init__(
        self,
        cache,
        bank_store,
        mesh,
        top_k: int = 2,
        compute_fn: Optional[Callable] = None,
    ):
        self.cache = cache
        self.bank_store = bank_store
        self.mesh = mesh
        self.top_k = int(top_k)
        self.compute_fn = compute_fn
        # Records captured during resolve_experts so execute_moe reuses them
        # instead of re-triggering cache misses under a tight slot budget.
        self._resolved_records: dict[tuple[int, int], object] = {}

    # ------------------------------------------------------------------
    # Host-side resolution: cache hit / miss -> slot mapping.
    # ------------------------------------------------------------------

    def resolve_experts(self, router_expert_ids, layer_idx: int) -> dict:
        """Check cache, retrieve misses, return expert_id -> slot mapping.

        Each unique expert id is looked up in the residency cache. A hit
        returns the resident record; a miss triggers exact FP8 record
        retrieval from the bank store, an LRU slot allocation (eviction if
        the budget is exceeded), and a device slot update. The returned map
        is used by ``execute_moe`` to gather the resident weights.
        """
        slot_map: dict[int, int] = {}
        self._resolved_records.clear()
        for expert_id in dict.fromkeys(int(e) for e in router_expert_ids):
            # cache.get performs hit-check + miss load + slot allocation.
            record = self.cache.get(layer_idx, expert_id)
            self._resolved_records[(layer_idx, expert_id)] = record
            slot = self.cache.slot_of(layer_idx, expert_id)
            if slot is None:
                raise RuntimeError(
                    f"expert {expert_id} has no slot after resolve (layer "
                    f"{layer_idx})")
            slot_map[expert_id] = slot
        return slot_map

    # ------------------------------------------------------------------
    # Full MoE execution with expert offload.
    # ------------------------------------------------------------------

    def execute_moe(self, hidden_states, router_output, layer_idx: int):
        """Run one MoE layer with host-backed expert offload.

        Steps:
          1. device_get router_output + hidden_states (host-side).
          2. top-k per token -> expert ids + router logits.
          3. resolve_experts -> slot mapping (misses load from bank).
          4. Expert computation at the mapped slots; weight by router
             logits and sum -> correctly weighted output.

        Args:
            hidden_states: [T, H] device array.
            router_output: [T, E] router logits device array.
            layer_idx: MoE layer index.

        Returns:
            [T, H] device array with the weighted expert output.
        """
        x = np.asarray(jax.device_get(hidden_states))      # [T, H]
        logits = np.asarray(jax.device_get(router_output))  # [T, E]
        T, E = logits.shape
        H = x.shape[1]

        # top-k per token (host-side selection outside the JIT trace).
        topk_ids = np.argpartition(logits, -self.top_k, axis=-1)[:, -self.top_k:]
        topk_vals = np.take_along_axis(logits, topk_ids, axis=-1)

        # Router weights: softmax over the selected top-k logits.
        shifted = topk_vals - topk_vals.max(axis=-1, keepdims=True)
        exp_vals = np.exp(shifted)
        weights = exp_vals / exp_vals.sum(axis=-1, keepdims=True)

        # Unique experts across the batch -> resolve slots (misses load).
        unique_ids = np.unique(topk_ids)
        slot_map = self.resolve_experts(unique_ids, layer_idx)

        # Gather the resident records captured during resolution (retrieved
        # exactly once per expert, no re-triggering of misses).
        records = {
            int(e): self._resolved_records[(layer_idx, int(e))]
            for e in unique_ids
        }

        if self.compute_fn is not None:
            out = self.compute_fn(
                x, records, slot_map, topk_ids, weights, layer_idx)
            return jax.device_put(np.asarray(out))

        # Numpy reference computation (CPU-testable).
        out = np.zeros_like(x, dtype=np.float32)
        for t in range(T):
            acc = np.zeros(H, dtype=np.float32)
            for k in range(self.top_k):
                e = int(topk_ids[t, k])
                acc += float(weights[t, k]) * _expert_forward(x[t], records[e])
            out[t] = acc

        return jax.device_put(out)
