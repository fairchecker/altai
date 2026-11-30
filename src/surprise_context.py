"""Stage A.5 D-5: surprise-gated event segmentation for c_slow.

The slow channel is a continuous float accumulator.  A large situational shift
opens a boundary gate and resets the accumulator sharply; within a noisy scene
the gate stays closed and the accumulator averages noise.  Exact-zero ties are
broken deterministically from (episode_id, step), never a shared vector.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional

import numpy as np

from src.context import ContextState, ContextTracker
from src.hdc_ops import pack_bipolar, permute_bits, random_bipolar


def _sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + np.exp(-x))


class SurpriseGatedContextTracker:
    """Deterministic surprise-gated slow context with the existing fast channel."""

    def __init__(
        self,
        hdc_dim: int,
        *,
        rho: int = 1,
        alpha_fast: float = 0.60,
        alpha_slow: float = 0.92,
        tau_seg: float = 0.55,
        k_seg: float = 12.0,
        max_history: int = 64,
    ) -> None:
        self.hdc_dim = int(hdc_dim)
        self.alpha_slow = float(alpha_slow)
        self.tau_seg = float(tau_seg)
        self.k_seg = float(k_seg)
        self._fast = ContextTracker(
            hdc_dim,
            rho=rho,
            alpha_fast=alpha_fast,
            alpha_slow=alpha_slow,
            max_history=max_history,
        )
        self.episode_id = -1
        self._step = 0
        self._g = np.zeros(self.hdc_dim, dtype=np.float32)
        self.last_sigma = 0.0
        self.last_gate = 0.0

    def reset(self, episode_id: int = -1) -> None:
        self.episode_id = int(episode_id)
        self._step = 0
        self._g = np.zeros(self.hdc_dim, dtype=np.float32)
        self._fast.reset(episode_id)
        self.last_sigma = 0.0
        self.last_gate = 0.0

    def _tie_bits(self) -> np.ndarray:
        h = hashlib.blake2b(
            f"{self.episode_id}:{self._step}".encode("ascii"), digest_size=8
        ).digest()
        seed = int.from_bytes(h, "little", signed=False)
        return random_bipolar(np.random.default_rng(seed), self.hdc_dim)

    def _sign(self, g: np.ndarray) -> np.ndarray:
        out = np.where(g > 0.0, 1, -1).astype(np.int8)
        ties = np.abs(g) <= 1e-12
        if bool(np.any(ties)):
            out[ties] = self._tie_bits()[ties]
        return out

    def _sigma(self, context: np.ndarray) -> float:
        if float(np.max(np.abs(self._g))) < 1e-12:
            return 1.0
        g_sign = np.where(self._g > 0.0, 1.0, -1.0)
        return float(1.0 - max(0.0, float(np.mean(context * g_sign))))

    def _update_slow(self, context: np.ndarray) -> np.ndarray:
        sigma = self._sigma(context)
        gate = _sigmoid(self.k_seg * (sigma - self.tau_seg))
        alpha_eff = self.alpha_slow * (1.0 - gate)
        self._g = (alpha_eff * self._g + (1.0 - alpha_eff) * context.astype(np.float32)).astype(
            np.float32
        )
        self.last_sigma = sigma
        self.last_gate = gate
        return self._sign(self._g)

    def scene_cut(self, context_bits: np.ndarray) -> bool:
        ctx = np.asarray(context_bits, dtype=np.int8).reshape(-1)
        if ctx.shape[0] != self.hdc_dim:
            raise ValueError("context dimension mismatch")
        sigma = self._sigma(ctx)
        return _sigmoid(self.k_seg * (sigma - self.tau_seg)) >= 0.5

    def observe(self, event_bits: np.ndarray, context_bits: np.ndarray) -> ContextState:
        event = np.asarray(event_bits, dtype=np.int8).reshape(-1)
        context = np.asarray(context_bits, dtype=np.int8).reshape(-1)
        if event.shape[0] != self.hdc_dim or context.shape[0] != self.hdc_dim:
            raise ValueError("event/context dimension mismatch")
        fast_state = self._fast.observe(event, context)
        slow = self._update_slow(context)
        self._step += 1
        return ContextState(fast=fast_state.fast, slow=slow)

    def state(self, query_context: Optional[np.ndarray] = None) -> ContextState:
        if query_context is None:
            if not self._fast._events:
                raise ValueError("empty context history and no query context")
            fast = self._fast.state().fast
            return ContextState(fast=fast, slow=self._sign(self._g))
        ctx = np.asarray(query_context, dtype=np.int8).reshape(-1)
        if ctx.shape[0] != self.hdc_dim:
            raise ValueError("query context dimension mismatch")
        fast = self._fast.state(query_context=ctx).fast
        # Preview the post-cue state without mutating the permanent accumulator.
        sigma = self._sigma(ctx)
        gate = _sigmoid(self.k_seg * (sigma - self.tau_seg))
        alpha_eff = self.alpha_slow * (1.0 - gate)
        g_preview = alpha_eff * self._g + (1.0 - alpha_eff) * ctx.astype(np.float32)
        return ContextState(fast=fast, slow=self._sign(g_preview))
