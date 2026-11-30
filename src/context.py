"""Milestone 1: separate fast (permuted, order-sensitive) and slow contexts.

The two channels are deliberately distinct:
  * c_fast:  sum_i alpha_fast^(t-i) * rho^(t-i)(event_i), order-sensitive.
  * c_slow:  sum_i alpha_slow^(t-i) * context_i, no permutation, order-tolerant.

Both are deterministic bundles with the weighted input-hash tie-breaker from
hdc_ops.  Contexts are reset per episode; retrieval may add the current query
context as the freshest slow-context token.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from src.hdc_ops import bundle, pack_bipolar, permute_bits, unpack_bipolar


@dataclass(frozen=True)
class ContextState:
    """Bipolar context pair (unpacked +-1 bits) for one moment."""

    fast: np.ndarray  # int8 [D]
    slow: np.ndarray  # int8 [D]

    def fast_packed(self) -> np.ndarray:
        return pack_bipolar(self.fast)

    def slow_packed(self) -> np.ndarray:
        return pack_bipolar(self.slow)


class ContextTracker:
    """Episode-scoped fast/slow context builder.

    Event tokens drive c_fast (order matters via rho); context tokens drive
    c_slow (recency-weighted, permutation-free).  Histories are bounded to
    ``max_history`` tokens so tracking remains O(max_history*D).
    """

    def __init__(
        self,
        hdc_dim: int,
        *,
        rho: int = 1,
        alpha_fast: float = 0.60,
        alpha_slow: float = 0.92,
        max_history: int = 64,
    ) -> None:
        if not (0.0 < alpha_fast <= 1.0) or not (0.0 < alpha_slow <= 1.0):
            raise ValueError("alphas must lie in (0, 1]")
        self.hdc_dim = int(hdc_dim)
        self.rho = int(rho)
        self.alpha_fast = float(alpha_fast)
        self.alpha_slow = float(alpha_slow)
        self.max_history = int(max_history)
        self.episode_id: int = -1
        self._events: List[np.ndarray] = []
        self._contexts: List[np.ndarray] = []

    # -- lifecycle ---------------------------------------------------------
    def reset(self, episode_id: int = -1) -> None:
        self.episode_id = int(episode_id)
        self._events.clear()
        self._contexts.clear()

    def _trim(self, buf: List[np.ndarray]) -> None:
        excess = len(buf) - self.max_history
        if excess > 0:
            del buf[:excess]

    # -- observation -------------------------------------------------------
    def observe(self, event_bits: np.ndarray, context_bits: np.ndarray) -> ContextState:
        """Append an event/context token pair and return the updated state."""
        event = np.asarray(event_bits, dtype=np.int8).reshape(-1)
        context = np.asarray(context_bits, dtype=np.int8).reshape(-1)
        if event.shape[0] != self.hdc_dim or context.shape[0] != self.hdc_dim:
            raise ValueError("event/context dimension mismatch")
        self._events.append(event.copy())
        self._contexts.append(context.copy())
        self._trim(self._events)
        self._trim(self._contexts)
        return self.state()

    def state(self, query_context: Optional[np.ndarray] = None) -> ContextState:
        """Build the current fast/slow state.

        If query_context is supplied it is treated as the freshest slow-context
        token (retrieval does not permanently append it).
        """
        if not self._events:
            if query_context is None:
                raise ValueError("empty context history and no query context")
            ctx = np.asarray(query_context, dtype=np.int8).reshape(-1)
            return ContextState(
                fast=permute_bits(ctx, self.rho),
                slow=ctx.copy(),
            )

        n = len(self._events)
        fast_terms = []
        fast_weights = []
        for i, event in enumerate(self._events):
            age = n - 1 - i
            fast_terms.append(permute_bits(event, self.rho * age))
            fast_weights.append(self.alpha_fast**age)
        fast = bundle(np.stack(fast_terms, axis=0), np.asarray(fast_weights))

        slow_terms = list(self._contexts)
        if query_context is None:
            slow_weights = [self.alpha_slow ** (n - 1 - i) for i in range(n)]
        else:
            # Age stored history by one extra step so the query cue (weight 1.0)
            # is the freshest term instead of tying with the latest stored cue.
            slow_weights = [self.alpha_slow ** (n - i) for i in range(n)]
            slow_terms.append(np.asarray(query_context, dtype=np.int8).reshape(-1))
            slow_weights.append(1.0)
        slow = bundle(np.stack(slow_terms, axis=0), np.asarray(slow_weights))
        return ContextState(fast=fast, slow=slow)


def direct_context_state(context_bits: np.ndarray, rho: int = 1) -> ContextState:
    """Encode a single situational context without episode history.

    Used by the context-disambiguation benchmark, where the situation is given
    directly and the question is whether the partitioned index can separate
    200 contexts sharing one content key.
    """
    ctx = np.asarray(context_bits, dtype=np.int8).reshape(-1)
    return ContextState(fast=permute_bits(ctx, rho), slow=ctx.copy())


def context_state_from_packed(fast_words: np.ndarray, slow_words: np.ndarray) -> ContextState:
    return ContextState(fast=unpack_bipolar(fast_words), slow=unpack_bipolar(slow_words))
