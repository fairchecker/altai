"""Milestone 0 Baselines: PlainKNN, TripleBound, NoContext, and FIFO memory + evaluator."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np

from config import AbstentionConfig, SimConfig
from src.entity_store import UNRESOLVED_ID
from src.relation_proposer import RelationType
from src.world_sim import Observation, QuerySpec


@dataclass(frozen=True)
class QueryAnswer:
    predicted_id: int  # UNRESOLVED_ID (-1) if abstained
    confidence: float
    margin: float
    abstained: bool


class BaseBaselineMemory:
    """Common interface for Milestone 0 baseline memories."""

    def ingest(self, obs: Observation) -> None:
        raise NotImplementedError

    def query(self, q: QuerySpec) -> QueryAnswer:
        raise NotImplementedError


class PlainKNNMemory(BaseBaselineMemory):
    """Stores raw continuous subject embeddings and retrieves by pure cosine similarity.

    Deliberately ignores entity identity and context to demonstrate failure on
    Quadrant B (look-alikes) and contextual exceptions.
    """

    def __init__(self, abstention: Optional[AbstentionConfig] = None) -> None:
        self.abstention = abstention or AbstentionConfig(min_similarity=0.30, min_margin=0.0)
        self._records: List[Tuple[RelationType, np.ndarray, int]] = []

    def ingest(self, obs: Observation) -> None:
        if obs.rel_hint is None or obs.target_vec is None:
            return
        self._records.append((obs.rel_hint, obs.subject_vec.copy(), obs.target_id))

    def query(self, q: QuerySpec) -> QueryAnswer:
        scored: List[Tuple[float, int]] = []
        for rel, vec, val_id in self._records:
            if rel != q.rel_id:
                continue
            sim = float(np.dot(vec, q.subject_vec))
            scored.append((sim, val_id))

        if not scored:
            return QueryAnswer(UNRESOLVED_ID, 0.0, 0.0, True)

        scored.sort(key=lambda x: x[0], reverse=True)
        top_sim, top_id = scored[0]
        margin = top_sim - scored[1][0] if len(scored) > 1 else top_sim
        if top_sim < self.abstention.min_similarity or margin < self.abstention.min_margin:
            return QueryAnswer(UNRESOLVED_ID, top_sim, margin, True)
        return QueryAnswer(top_id, top_sim, margin, False)


class NoContextMemory(BaseBaselineMemory):
    """Stores (rel, subject_vec) -> value_id without context; overwrites on exact subject_id."""

    def __init__(self, abstention: Optional[AbstentionConfig] = None) -> None:
        self.abstention = abstention or AbstentionConfig(min_similarity=0.50, min_margin=0.0)
        self._records: Dict[Tuple[RelationType, int], Tuple[np.ndarray, int]] = {}

    def ingest(self, obs: Observation) -> None:
        if obs.rel_hint is None or obs.target_vec is None:
            return
        self._records[(obs.rel_hint, obs.subject_id)] = (obs.subject_vec.copy(), obs.target_id)

    def query(self, q: QuerySpec) -> QueryAnswer:
        scored: List[Tuple[float, int]] = []
        for (rel, _sid), (vec, val_id) in self._records.items():
            if rel != q.rel_id:
                continue
            scored.append((float(np.dot(vec, q.subject_vec)), val_id))
        if not scored:
            return QueryAnswer(UNRESOLVED_ID, 0.0, 0.0, True)
        scored.sort(key=lambda x: x[0], reverse=True)
        top_sim, top_id = scored[0]
        margin = top_sim - scored[1][0] if len(scored) > 1 else top_sim
        if top_sim < self.abstention.min_similarity:
            return QueryAnswer(UNRESOLVED_ID, top_sim, margin, True)
        return QueryAnswer(top_id, top_sim, margin, False)


class TripleBoundMemory(BaseBaselineMemory):
    """Baseline using element-wise triple-bound bipolar keys: sign(R*s) * r * sign(R*c)."""

    def __init__(
        self,
        embed_dim: int = 128,
        hdc_dim: int = 4096,
        seed: int = 101,
        abstention: Optional[AbstentionConfig] = None,
    ) -> None:
        self.hdc_dim = hdc_dim
        self.abstention = abstention or AbstentionConfig(min_similarity=0.15, min_margin=0.02)
        rng = np.random.default_rng(seed)
        self._proj = rng.standard_normal((hdc_dim, embed_dim)).astype(np.float32)
        self._rel_vecs = {
            rel: rng.choice(np.array([-1, 1], dtype=np.int8), size=hdc_dim)
            for rel in RelationType
        }
        self._keys: List[np.ndarray] = []
        self._vals: List[int] = []

    def _binarize(self, vec: np.ndarray) -> np.ndarray:
        proj = self._proj @ vec
        return np.where(proj >= 0.0, 1, -1).astype(np.int8)

    def _make_key(self, subj: np.ndarray, rel: RelationType, ctx: Optional[np.ndarray]) -> np.ndarray:
        h_s = self._binarize(subj)
        h_r = self._rel_vecs[rel]
        if ctx is None:
            return (h_s * h_r).astype(np.int8)
        h_c = self._binarize(ctx)
        return (h_s * h_r * h_c).astype(np.int8)

    def ingest(self, obs: Observation) -> None:
        if obs.rel_hint is None or obs.target_vec is None:
            return
        self._keys.append(self._make_key(obs.subject_vec, obs.rel_hint, obs.context_vec))
        self._vals.append(obs.target_id)

    def query(self, q: QuerySpec) -> QueryAnswer:
        if not self._keys:
            return QueryAnswer(UNRESOLVED_ID, 0.0, 0.0, True)
        qk = self._make_key(q.subject_vec, q.rel_id, q.context_vec).astype(np.float32)
        mat = np.stack(self._keys, axis=0).astype(np.float32)
        sims = (mat @ qk) / float(self.hdc_dim)
        order = np.argsort(sims)[::-1]
        top_sim = float(sims[order[0]])
        second_sim = float(sims[order[1]]) if len(order) > 1 else 0.0
        margin = top_sim - second_sim
        if top_sim < self.abstention.min_similarity or margin < self.abstention.min_margin:
            return QueryAnswer(UNRESOLVED_ID, top_sim, margin, True)
        return QueryAnswer(self._vals[int(order[0])], top_sim, margin, False)


class FIFOMemory(BaseBaselineMemory):
    """Fixed-capacity FIFO eviction baseline over (rel, subject_vec, context_vec) -> value_id."""

    def __init__(
        self,
        capacity: int = 16,
        abstention: Optional[AbstentionConfig] = None,
    ) -> None:
        self.capacity = capacity
        self.abstention = abstention or AbstentionConfig(min_similarity=0.50, min_margin=0.0)
        self._buf: Deque[Tuple[RelationType, np.ndarray, np.ndarray, int]] = deque(maxlen=capacity)

    def ingest(self, obs: Observation) -> None:
        if obs.rel_hint is None or obs.target_vec is None:
            return
        self._buf.append(
            (obs.rel_hint, obs.subject_vec.copy(), obs.context_vec.copy(), obs.target_id)
        )

    def query(self, q: QuerySpec) -> QueryAnswer:
        scored: List[Tuple[float, int]] = []
        for rel, s_vec, c_vec, val_id in self._buf:
            if rel != q.rel_id:
                continue
            s_sim = float(np.dot(s_vec, q.subject_vec))
            c_sim = float(np.dot(c_vec, q.context_vec)) if q.context_vec is not None else 0.0
            scored.append((0.65 * s_sim + 0.35 * c_sim, val_id))
        if not scored:
            return QueryAnswer(UNRESOLVED_ID, 0.0, 0.0, True)
        scored.sort(key=lambda x: x[0], reverse=True)
        top_sim, top_id = scored[0]
        margin = top_sim - scored[1][0] if len(scored) > 1 else top_sim
        if top_sim < self.abstention.min_similarity:
            return QueryAnswer(UNRESOLVED_ID, top_sim, margin, True)
        return QueryAnswer(top_id, top_sim, margin, False)


def evaluate_queries(
    memory: BaseBaselineMemory,
    queries: List[QuerySpec],
    cfg: Optional[SimConfig] = None,
) -> Dict[str, float]:
    """Evaluate a memory on delayed queries with +1 / 0 / -1 scoring and quadrant breakdown."""
    sim_cfg = cfg or SimConfig()
    total_reward = 0.0
    correct = 0
    wrong = 0
    abstained = 0
    by_quad_hits: Dict[str, int] = {}
    by_quad_tot: Dict[str, int] = {}

    for q in queries:
        ans = memory.query(q)
        by_quad_tot[q.quadrant] = by_quad_tot.get(q.quadrant, 0) + 1

        if q.expected_value_id == UNRESOLVED_ID:
            # No valid association exists: abstention is the desired safe behavior
            if ans.abstained:
                abstained += 1
                by_quad_hits[q.quadrant] = by_quad_hits.get(q.quadrant, 0) + 1
                total_reward += sim_cfg.query_reward_abstain
            else:
                wrong += 1
                total_reward += sim_cfg.query_reward_wrong
        else:
            if ans.abstained:
                abstained += 1
                total_reward += sim_cfg.query_reward_abstain
            elif ans.predicted_id == q.expected_value_id:
                correct += 1
                by_quad_hits[q.quadrant] = by_quad_hits.get(q.quadrant, 0) + 1
                total_reward += sim_cfg.query_reward_correct
            else:
                wrong += 1
                total_reward += sim_cfg.query_reward_wrong

    n = max(1, len(queries))
    metrics: Dict[str, float] = {
        "total_reward": total_reward,
        "mean_reward": total_reward / n,
        "accuracy": correct / n,
        "wrong_rate": wrong / n,
        "abstention_rate": abstained / n,
    }
    for quad, tot in by_quad_tot.items():
        metrics[f"quad_{quad}_pass_rate"] = by_quad_hits.get(quad, 0) / tot
    return metrics