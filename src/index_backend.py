"""Milestone 1: relation-partitioned exact packed backend (no stage-1 truncation).

Every active slot in partition M_r is scored for each query.  Content, fast
context, and slow context are scored separately and combined by the configured
weights; identity is metadata and never derived from the content score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Tuple

import numpy as np

from src.hdc_ops import hamming_similarity

INT64_MAX = np.iinfo(np.int64).max
INT64_MIN = np.iinfo(np.int64).min


class CapacityError(RuntimeError):
    """Raised when a relation partition has no free slots."""


@dataclass(frozen=True)
class Handle:
    """Generational slot handle; stale once the generation changes."""

    rel_id: int
    slot: int
    generation: int


@dataclass(frozen=True)
class RetrievalHit:
    rel_id: int
    slot: int
    generation: int
    score: float
    content_sim: float
    fast_sim: float
    slow_sim: float
    subject_id: int
    value_id: int
    record_id: int
    reliability: float
    salience: float
    valence: float
    flagged: bool
    valid_from: int
    valid_until: int
    episode_id: int


@dataclass(frozen=True)
class SlotRecord:
    content_key: np.ndarray
    c_fast: np.ndarray
    c_slow: np.ndarray
    value: np.ndarray
    subject_id: int
    value_id: int
    record_id: int
    reliability: float
    salience: float
    valence: float
    flagged: bool
    valid_from: int
    valid_until: int
    episode_id: int
    generation: int


class PartitionBackend:
    """Packed SoA arena for one relation partition."""

    def __init__(
        self,
        hdc_dim: int,
        capacity: int,
        *,
        rel_id: int = -1,
        omega_cont: float = 0.65,
        omega_ctx: float = 0.35,
        lambda_fast: float = 0.35,
    ) -> None:
        if hdc_dim % 64 != 0:
            raise ValueError("hdc_dim must be a multiple of 64")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.hdc_dim = int(hdc_dim)
        self.words = self.hdc_dim // 64
        self.capacity = int(capacity)
        self.rel_id = int(rel_id)
        self.omega_cont = float(omega_cont)
        self.omega_ctx = float(omega_ctx)
        self.lambda_fast = float(lambda_fast)

        self.content = np.zeros((capacity, self.words), dtype=np.uint64)
        self.fast = np.zeros((capacity, self.words), dtype=np.uint64)
        self.slow = np.zeros((capacity, self.words), dtype=np.uint64)
        self.value = np.zeros((capacity, self.words), dtype=np.uint64)

        self.subject_id = np.full(capacity, -1, dtype=np.int64)
        self.value_id = np.full(capacity, -1, dtype=np.int64)
        self.record_id = np.full(capacity, -1, dtype=np.int64)
        self.generation = np.zeros(capacity, dtype=np.int64)
        self.valid_from = np.zeros(capacity, dtype=np.int64)
        self.valid_until = np.full(capacity, INT64_MAX, dtype=np.int64)
        self.reliability = np.zeros(capacity, dtype=np.float32)
        self.salience = np.zeros(capacity, dtype=np.float32)
        self.valence = np.zeros(capacity, dtype=np.float32)
        self.flagged = np.zeros(capacity, dtype=bool)
        self.episode_id = np.full(capacity, -1, dtype=np.int64)
        self.active = np.zeros(capacity, dtype=bool)

        self._free: List[int] = list(range(capacity - 1, -1, -1))
        self.n_active = 0
        self.n_writes = 0

    # -- arena -------------------------------------------------------------
    def _allocate(self) -> int:
        if not self._free:
            raise CapacityError(f"partition capacity {self.capacity} exhausted")
        slot = self._free.pop()
        self.generation[slot] += 1
        return slot

    def add(
        self,
        content_key: np.ndarray,
        c_fast: np.ndarray,
        c_slow: np.ndarray,
        value: np.ndarray,
        *,
        subject_id: int,
        value_id: int,
        record_id: int,
        reliability: float = 1.0,
        salience: float = 0.0,
        valence: float = 0.0,
        valid_from: int = 0,
        valid_until: int = INT64_MAX,
        episode_id: int = -1,
    ) -> Handle:
        slot = self._allocate()
        self.content[slot] = content_key
        self.fast[slot] = c_fast
        self.slow[slot] = c_slow
        self.value[slot] = value
        self.subject_id[slot] = int(subject_id)
        self.value_id[slot] = int(value_id)
        self.record_id[slot] = int(record_id)
        self.valid_from[slot] = int(valid_from)
        self.valid_until[slot] = int(valid_until)
        self.reliability[slot] = float(np.clip(reliability, 0.0, 1.0))
        self.salience[slot] = float(salience)
        self.valence[slot] = float(valence)
        self.flagged[slot] = False
        self.episode_id[slot] = int(episode_id)
        self.active[slot] = True
        self.n_active += 1
        self.n_writes += 1
        return Handle(rel_id=self.rel_id, slot=slot, generation=int(self.generation[slot]))

    def _valid_handle(self, slot: int, generation: int) -> bool:
        return (
            0 <= slot < self.capacity
            and bool(self.active[slot])
            and int(self.generation[slot]) == int(generation)
        )

    def get(self, handle: Handle) -> Optional[SlotRecord]:
        if not self._valid_handle(handle.slot, handle.generation):
            return None
        s = handle.slot
        return SlotRecord(
            content_key=self.content[s].copy(),
            c_fast=self.fast[s].copy(),
            c_slow=self.slow[s].copy(),
            value=self.value[s].copy(),
            subject_id=int(self.subject_id[s]),
            value_id=int(self.value_id[s]),
            record_id=int(self.record_id[s]),
            reliability=float(self.reliability[s]),
            salience=float(self.salience[s]),
            valence=float(self.valence[s]),
            flagged=bool(self.flagged[s]),
            valid_from=int(self.valid_from[s]),
            valid_until=int(self.valid_until[s]),
            episode_id=int(self.episode_id[s]),
            generation=int(self.generation[s]),
        )

    def invalidate(self, handle: Handle, at_time: int = INT64_MAX) -> bool:
        if not self._valid_handle(handle.slot, handle.generation):
            return False
        s = handle.slot
        self.active[s] = False
        self.valid_until[s] = int(at_time)
        self.reliability[s] = 0.0
        self.n_active -= 1
        self._free.append(s)
        return True

    def iter_handles(self, only_active: bool = True) -> Iterator[Handle]:
        for s in range(self.capacity):
            if (not only_active) or self.active[s]:
                yield Handle(rel_id=self.rel_id, slot=s, generation=int(self.generation[s]))

    # -- search ------------------------------------------------------------
    def search(
        self,
        content_key: np.ndarray,
        c_fast: Optional[np.ndarray] = None,
        c_slow: Optional[np.ndarray] = None,
        *,
        top_k: Optional[int] = 5,
        at_time: Optional[int] = None,
    ) -> List[RetrievalHit]:
        """Score every active, temporally valid slot; return top-k hits."""
        if top_k is not None and top_k <= 0:
            return []
        mask = self.active.copy()
        if at_time is not None:
            # Half-open validity [valid_from, valid_until): a state transition at
            # step t supersedes the old record without overlapping the new one.
            mask &= self.valid_from <= at_time
            mask &= at_time < self.valid_until
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []

        content_sims = hamming_similarity(self.content[idx], content_key, self.hdc_dim)
        if c_fast is not None:
            fast_sims = hamming_similarity(self.fast[idx], c_fast, self.hdc_dim)
        else:
            fast_sims = np.zeros(idx.size, dtype=np.float64)
        if c_slow is not None:
            slow_sims = hamming_similarity(self.slow[idx], c_slow, self.hdc_dim)
        else:
            slow_sims = np.zeros(idx.size, dtype=np.float64)

        ctx = self.lambda_fast * fast_sims + (1.0 - self.lambda_fast) * slow_sims
        scores = self.omega_cont * content_sims + self.omega_ctx * ctx

        if top_k is not None and top_k < idx.size:
            part = np.argpartition(scores, -top_k)[-top_k:]
            order = part[np.argsort(scores[part])[::-1]]
        else:
            order = np.argsort(scores)[::-1]

        hits: List[RetrievalHit] = []
        for j in order:
            s = int(idx[j])
            hits.append(
                RetrievalHit(
                    rel_id=self.rel_id,
                    slot=s,
                    generation=int(self.generation[s]),
                    score=float(scores[j]),
                    content_sim=float(content_sims[j]),
                    fast_sim=float(fast_sims[j]),
                    slow_sim=float(slow_sims[j]),
                    subject_id=int(self.subject_id[s]),
                    value_id=int(self.value_id[s]),
                    record_id=int(self.record_id[s]),
                    reliability=float(self.reliability[s]),
                    salience=float(self.salience[s]),
                    valence=float(self.valence[s]),
                    flagged=bool(self.flagged[s]),
                    valid_from=int(self.valid_from[s]),
                    valid_until=int(self.valid_until[s]),
                    episode_id=int(self.episode_id[s]),
                )
            )
        return hits

    # -- budget ------------------------------------------------------------
    def nbytes(self) -> int:
        arrays = (
            self.content,
            self.fast,
            self.slow,
            self.value,
            self.subject_id,
            self.value_id,
            self.record_id,
            self.generation,
            self.valid_from,
            self.valid_until,
            self.reliability,
            self.salience,
            self.valence,
            self.flagged,
            self.episode_id,
            self.active,
        )
        return int(sum(a.nbytes for a in arrays))


class RelationPartitionedExactBackend:
    """One PartitionBackend per relation; identity and scores stay separate."""

    def __init__(
        self,
        hdc_dim: int,
        max_slots_per_rel: int,
        *,
        omega_cont: float = 0.65,
        omega_ctx: float = 0.35,
        lambda_fast: float = 0.35,
        relation_weights: Optional[Mapping[int, Tuple[float, float, float]]] = None,
        use_relation_weights: bool = True,
    ) -> None:
        self.hdc_dim = int(hdc_dim)
        self.max_slots_per_rel = int(max_slots_per_rel)
        self.omega_cont = float(omega_cont)
        self.omega_ctx = float(omega_ctx)
        self.lambda_fast = float(lambda_fast)
        self.relation_weights = dict(relation_weights) if relation_weights else {}
        self.use_relation_weights = bool(use_relation_weights)
        self._parts: Dict[int, PartitionBackend] = {}

    def weights_for(self, rel_id: int) -> Tuple[float, float, float]:
        if self.use_relation_weights and int(rel_id) in self.relation_weights:
            return self.relation_weights[int(rel_id)]
        return (self.omega_cont, self.omega_ctx, self.lambda_fast)

    def partition(self, rel_id: int) -> PartitionBackend:
        key = int(rel_id)
        part = self._parts.get(key)
        if part is None:
            wc, wx, lf = self.weights_for(key)
            part = PartitionBackend(
                self.hdc_dim,
                self.max_slots_per_rel,
                rel_id=key,
                omega_cont=wc,
                omega_ctx=wx,
                lambda_fast=lf,
            )
            self._parts[key] = part
        return part

    def add(self, rel_id: int, *args, **kwargs) -> Handle:
        h = self.partition(rel_id).add(*args, **kwargs)
        return Handle(rel_id=int(rel_id), slot=h.slot, generation=h.generation)

    def get(self, handle: Handle) -> Optional[SlotRecord]:
        return self.partition(handle.rel_id).get(handle)

    def invalidate(self, handle: Handle, at_time: int = INT64_MAX) -> bool:
        return self.partition(handle.rel_id).invalidate(handle, at_time)

    def search(self, rel_id: int, *args, **kwargs) -> List[RetrievalHit]:
        return self.partition(rel_id).search(*args, **kwargs)

    def handles(self, rel_id: int, only_active: bool = True) -> List[Handle]:
        part = self._parts.get(int(rel_id))
        if part is None:
            return []
        return [
            Handle(rel_id=int(rel_id), slot=h.slot, generation=h.generation)
            for h in part.iter_handles(only_active=only_active)
        ]

    def all_handles(self, only_active: bool = True) -> List[Handle]:
        out: List[Handle] = []
        for rel_id in self._parts:
            out.extend(self.handles(rel_id, only_active=only_active))
        return out

    def total_active(self) -> int:
        return int(sum(p.n_active for p in self._parts.values()))

    def total_capacity(self) -> int:
        return int(sum(p.capacity for p in self._parts.values()))

    def nbytes(self) -> int:
        return int(sum(p.nbytes() for p in self._parts.values()))

    def bytes_per_slot(self) -> float:
        total = self.total_capacity()
        return 0.0 if total == 0 else self.nbytes() / total

    def stats(self) -> Dict[str, float]:
        return {
            "relations": len(self._parts),
            "active": self.total_active(),
            "capacity": self.total_capacity(),
            "bytes": self.nbytes(),
            "bytes_per_slot": self.bytes_per_slot(),
        }
