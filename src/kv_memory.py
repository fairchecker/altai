"""Milestone 1: factored KV arena, identity-gated retrieval, calibrated abstention.

The memory stores four packed vectors per slot (content_key, c_fast, c_slow,
value) plus metadata.  Invariants enforced here:
  * content_key = h_subject inside the relation partition (Option A);
  * perceptual scores never resolve identity: slots with a different
    non-null subject_id are excluded from evidence, and null-ID (-1) queries
    always abstain;
  * retrieval scores every active slot in the partition (no stage-1 cap);
  * answers expose confidence, ambiguity margin, reliability and abstention,
    with thresholds calibrated on held-out samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from config import AbstentionConfig, DEFAULT_RELATION_WEIGHTS, MemoryConfig
from src.context import ContextState, direct_context_state
from src.hdc_ops import SimHashProjection
from src.index_backend import (
    INT64_MAX,
    CapacityError,
    Handle,
    RelationPartitionedExactBackend,
    RetrievalHit,
    SlotRecord,
)
from src.relation_proposer import CandidateRelation, RelationType

UNRESOLVED_ID = -1
_FEATURE_NAMES = (
    "content_sim",
    "fast_sim",
    "slow_sim",
    "ambiguity_margin",
    "reliability",
    "log1p_support",
)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


class ConfidenceCalibrator:
    """L2-regularized logistic map from retrieval features to P(answer correct)."""

    def __init__(self, n_features: int = len(_FEATURE_NAMES), l2: float = 1e-2) -> None:
        self.n_features = int(n_features)
        self.l2 = float(l2)
        self.mean = np.zeros(self.n_features, dtype=np.float64)
        self.std = np.ones(self.n_features, dtype=np.float64)
        self.weights: Optional[np.ndarray] = None

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean) / self.std

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConfidenceCalibrator":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if X.ndim != 2 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be [n, f] and y [n]")
        if X.shape[0] == 0:
            raise ValueError("cannot fit on zero samples")
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.std = np.where(std < 1e-8, 1.0, std)

        Xs = self._standardize(X)
        Xa = np.concatenate([Xs, np.ones((Xs.shape[0], 1))], axis=1)
        w = np.zeros(Xa.shape[1], dtype=np.float64)
        reg = np.eye(Xa.shape[1]) * self.l2
        reg[-1, -1] = 0.0  # do not regularize bias
        for _ in range(50):
            p = _sigmoid(Xa @ w)
            grad = Xa.T @ (p - y) / len(y) + reg @ w
            weights_diag = p * (1.0 - p) + 1e-9
            hess = (Xa.T * weights_diag) @ Xa / len(y) + reg
            try:
                step = np.linalg.solve(hess, grad)
            except np.linalg.LinAlgError:
                step = grad * 0.1
            w -= step
            if float(np.max(np.abs(step))) < 1e-9:
                break
        self.weights = w
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("calibrator is not fitted")
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        Xa = np.concatenate([self._standardize(X), np.ones((X.shape[0], 1))], axis=1)
        return _sigmoid(Xa @ self.weights)


@dataclass
class CalibrationSample:
    features: np.ndarray
    correct: int
    reward_if_answered: float  # +1 correct, -1 wrong (unknown associations are wrong if answered)
    true_value_id: int


@dataclass
class CalibrationReport:
    coverage: float
    risk: float
    mean_reward: float
    ece: float
    tau_p: float
    tau_m: float
    tau_r: float
    n_samples: int


class DecisionPolicy:
    """Abstain unless calibrated confidence, margin and reliability clear taus."""

    def __init__(self, abstention: Optional[AbstentionConfig] = None) -> None:
        a = abstention or AbstentionConfig()
        self.tau_p = float(a.min_similarity)
        self.tau_m = float(a.min_margin)
        self.tau_r = float(a.min_reliability)
        self.calibrator: Optional[ConfidenceCalibrator] = None

    @property
    def calibrated(self) -> bool:
        return self.calibrator is not None

    def confidence(self, features: np.ndarray, raw_score: float) -> float:
        if self.calibrator is None:
            return float(np.clip(raw_score, 0.0, 1.0))
        return float(self.calibrator.predict_proba(np.asarray(features).reshape(1, -1))[0])

    def should_answer(self, confidence: float, margin: float, reliability: float) -> bool:
        return (
            confidence > self.tau_p
            and margin > self.tau_m
            and reliability > self.tau_r
        )

    # -- calibration -------------------------------------------------------
    def fit(
        self,
        samples: Sequence[CalibrationSample],
        *,
        min_coverage: float = 0.0,
    ) -> CalibrationReport:
        if not samples:
            raise ValueError("no calibration samples")
        X = np.stack([s.features for s in samples], axis=0)
        y = np.array([s.correct for s in samples], dtype=np.float64)
        self.calibrator = ConfidenceCalibrator(n_features=X.shape[1]).fit(X, y)
        probs = self.calibrator.predict_proba(X)
        margins = X[:, 3]
        reliabilities = X[:, 4]
        rewards = np.array([s.reward_if_answered for s in samples], dtype=np.float64)

        best = None  # (expected_reward, coverage, tau_p, tau_m, tau_r)
        tau_p_grid = np.linspace(0.02, 0.94, 24)
        tau_m_grid = np.linspace(-0.25, 0.95, 25)
        tau_r_grid = np.array([0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9])
        n_samples = len(samples)
        for tp in tau_p_grid:
            pass_p = probs > tp
            for tm in tau_m_grid:
                pass_m = margins > tm
                base = pass_p & pass_m
                if not np.any(base):
                    continue
                for tr in tau_r_grid:
                    answer = base & (reliabilities > tr)
                    coverage = float(answer.mean())
                    if coverage < min_coverage:
                        continue
                    # Expected per-query reward over ALL samples: correct +1,
                    # wrong -1, abstain 0.  This avoids the conditional-precision
                    # degenerate solution that answers only a trivial subset.
                    expected_reward = float(rewards[answer].sum() / n_samples)
                    if best is None or (expected_reward, coverage, tp) > best[:3]:
                        best = (expected_reward, coverage, float(tp), float(tm), float(tr))
        if best is None:  # fall back to the defaults
            best = (0.0, 0.0, self.tau_p, self.tau_m, self.tau_r)
        expected_reward, coverage, tp, tm, tr = best
        self.tau_p, self.tau_m, self.tau_r = tp, tm, tr

        answer = (probs > tp) & (margins > tm) & (reliabilities > tr)
        risk = 1.0 - float(y[answer].mean()) if np.any(answer) else 0.0
        return CalibrationReport(
            coverage=coverage,
            risk=risk,
            mean_reward=expected_reward,
            ece=_expected_calibration_error(probs, y, n_bins=10),
            tau_p=tp,
            tau_m=tm,
            tau_r=tr,
            n_samples=len(samples),
        )


def _expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if not np.any(m):
            continue
        ece += (m.sum() / n) * abs(probs[m].mean() - y[m].mean())
    return float(ece)


def risk_coverage_curve(
    probs: np.ndarray,
    correct: np.ndarray,
    n_points: int = 20,
) -> List[Tuple[float, float]]:
    """Return [(coverage, risk)] sweeping a confidence threshold."""
    probs = np.asarray(probs, dtype=np.float64)
    correct = np.asarray(correct, dtype=np.float64)
    order = np.argsort(probs)[::-1]
    correct = correct[order]
    total = len(correct)
    points: List[Tuple[float, float]] = []
    for frac in np.linspace(1.0 / n_points, 1.0, n_points):
        k = max(1, int(round(frac * total)))
        points.append((k / total, float(1.0 - correct[:k].mean())))
    return points


@dataclass
class QueryAnswer:
    value_id: int
    confidence: float
    margin: float
    reliability: float
    abstained: bool
    source: str
    hits: List[RetrievalHit] = field(default_factory=list)
    features: Optional[np.ndarray] = None
    support: int = 0
    provenance: List[int] = field(default_factory=list)


@dataclass
class MultiHopAnswer:
    value_id: int
    confidence: float
    abstained: bool
    path: List[int]
    steps: List[QueryAnswer]
    cycle: bool = False


class KVMemory:
    """Factored relation-partitioned memory over the packed exact backend."""

    def __init__(
        self,
        cfg: Optional[MemoryConfig] = None,
        *,
        embed_dim: int = 128,
        seed: int = 0,
        max_slots_per_rel: Optional[int] = None,
        decision_policy: Optional[DecisionPolicy] = None,
    ) -> None:
        self.cfg = cfg or MemoryConfig()
        self.embed_dim = int(embed_dim)
        self.projection = SimHashProjection(
            embed_dim=self.embed_dim, hdc_dim=self.cfg.hdc_dim, seed=seed
        )
        cap = self.cfg.max_slots_per_rel if max_slots_per_rel is None else max_slots_per_rel
        self.backend = RelationPartitionedExactBackend(
            hdc_dim=self.cfg.hdc_dim,
            max_slots_per_rel=int(cap),
            omega_cont=self.cfg.omega_cont,
            omega_ctx=self.cfg.omega_ctx,
            lambda_fast=self.cfg.lambda_fast,
            relation_weights=self.cfg.relation_weights or DEFAULT_RELATION_WEIGHTS,
            use_relation_weights=self.cfg.use_relation_weights,
        )
        self.policy = decision_policy or DecisionPolicy()
        self._next_record_id = 1
        self._write_count = 0

    # -- writes ------------------------------------------------------------
    def write(
        self,
        candidate: CandidateRelation,
        context: ContextState,
        *,
        reliability: float = 1.0,
        valid_from: Optional[int] = None,
        valid_until: int = INT64_MAX,
        episode_id: Optional[int] = None,
    ) -> Optional[Handle]:
        """Store an identity-bound association; null-ID candidates are rejected.

        Null-ID entities are never merged into memory: returning None keeps the
        arena free of records that later queries could mistake for evidence.
        """
        if candidate.subject_id == UNRESOLVED_ID or candidate.value_id == UNRESOLVED_ID:
            return None
        content_key = self.projection.project(candidate.subject_vec)
        value_key = self.projection.project(candidate.value_vec)
        rid = self._next_record_id
        self._next_record_id += 1
        self._write_count += 1
        try:
            handle = self.backend.add(
                int(candidate.rel_id),
                content_key,
                context.fast_packed(),
                context.slow_packed(),
                value_key,
                subject_id=int(candidate.subject_id),
                value_id=int(candidate.value_id),
                record_id=rid,
                reliability=float(np.clip(reliability, 0.0, 1.0)),
                salience=abs(float(candidate.world_reward)),
                valence=float(candidate.world_reward),
                valid_from=int(candidate.step_t if valid_from is None else valid_from),
                valid_until=int(valid_until),
                episode_id=int(candidate.episode_id if episode_id is None else episode_id),
            )
        except CapacityError:
            return None
        return handle

    # -- retrieval ---------------------------------------------------------
    @staticmethod
    def _features(hit: RetrievalHit, margin: float, reliability: float, support: int) -> np.ndarray:
        return np.array(
            [
                hit.content_sim,
                hit.fast_sim,
                hit.slow_sim,
                margin,
                reliability,
                np.log1p(support),
            ],
            dtype=np.float64,
        )

    def _score_key(
        self,
        rel_id: int,
        content_key: np.ndarray,
        subject_id: int,
        fast_words: Optional[np.ndarray],
        slow_words: Optional[np.ndarray],
        *,
        at_time: Optional[int],
    ) -> QueryAnswer:
        if int(subject_id) == UNRESOLVED_ID:
            return QueryAnswer(
                value_id=UNRESOLVED_ID,
                confidence=0.0,
                margin=0.0,
                reliability=0.0,
                abstained=True,
                source="LTM",
                hits=[],
            )
        hits = self.backend.search(
            int(rel_id),
            content_key,
            fast_words,
            slow_words,
            top_k=None,
            at_time=at_time,
        )
        # Identity gate: only records of the same explicit subject are evidence.
        evidence = [h for h in hits if h.subject_id == int(subject_id)]
        if not evidence:
            return QueryAnswer(
                value_id=UNRESOLVED_ID,
                confidence=0.0,
                margin=0.0,
                reliability=0.0,
                abstained=True,
                source="LTM",
                hits=[],
            )

        by_value: Dict[int, Dict[str, float]] = {}
        for h in evidence:
            entry = by_value.setdefault(
                h.value_id,
                {
                    "best": -np.inf,
                    "support": 0,
                    "content": 0.0,
                    "fast": 0.0,
                    "slow": 0.0,
                    "reliability": 0.0,
                },
            )
            rho = self.cfg.rho_flag if h.flagged else 1.0
            r_eff = float(h.reliability) * float(rho)
            eff_score = h.score - (self.cfg.delta_flag if h.flagged else 0.0)
            entry["support"] += 1
            entry["reliability"] += r_eff
            if eff_score > entry["best"]:
                entry["best"] = eff_score
                entry["content"] = h.content_sim
                entry["fast"] = h.fast_sim
                entry["slow"] = h.slow_sim
        ordered = sorted(by_value.items(), key=lambda kv: kv[1]["best"], reverse=True)
        top_value, top_stats = ordered[0]
        second_score = ordered[1][1]["best"] if len(ordered) > 1 else 0.0
        margin = float(top_stats["best"] - second_score)
        support = int(top_stats["support"])
        r_sum = float(top_stats["reliability"])
        reliability = float(r_sum / (r_sum + 0.5))
        top_hit = max(
            (h for h in evidence if h.value_id == top_value),
            key=lambda h: h.score - (self.cfg.delta_flag if h.flagged else 0.0),
        )
        features = self._features(top_hit, margin, reliability, support)
        confidence = self.policy.confidence(features, float(top_stats["best"]))
        abstained = not self.policy.should_answer(confidence, margin, reliability)
        return QueryAnswer(
            value_id=int(top_value),
            confidence=float(confidence),
            margin=margin,
            reliability=reliability,
            abstained=bool(abstained),
            source="LTM",
            hits=[h for h in evidence if h.value_id == top_value],
            features=features,
            support=support,
        )

    def query(
        self,
        rel_id: int,
        subject_id: int,
        subject_vec: np.ndarray,
        context: Optional[ContextState] = None,
        *,
        at_time: Optional[int] = None,
    ) -> QueryAnswer:
        content_key = self.projection.project(subject_vec)
        if context is None:
            return self._score_key(rel_id, content_key, subject_id, None, None, at_time=at_time)
        return self._score_key(
            rel_id,
            content_key,
            subject_id,
            context.fast_packed(),
            context.slow_packed(),
            at_time=at_time,
        )

    def query_by_value(
        self,
        rel_id: int,
        subject_id: int,
        subject_value_bits: np.ndarray,
        context: ContextState,
        *,
        at_time: Optional[int] = None,
    ) -> QueryAnswer:
        """Query using packed h_subject bits (used by calibrated multi-hop)."""
        return self._score_key(
            rel_id,
            subject_value_bits,
            subject_id,
            context.fast_packed(),
            context.slow_packed(),
            at_time=at_time,
        )

    def query_multihop(
        self,
        chain: Sequence,
        subject_id: int,
        subject_vec: np.ndarray,
        context: ContextState,
        *,
        gamma_hop: float = 0.9,
        at_time: Optional[int] = None,
    ) -> MultiHopAnswer:
        """Calibrated multi-hop retrieval: prod P(correct_step) * gamma_hop^(k-1).

        ``chain`` accepts either relation ids or backwards-compatible
        ``(rel_id, _)`` tuples.  A repeated entity id terminates the walk and
        abstains with ``cycle=True``.
        """
        if not chain:
            raise ValueError("chain must contain at least one hop")
        rel_ids = [int(hop[0]) if isinstance(hop, (tuple, list)) else int(hop) for hop in chain]
        steps: List[QueryAnswer] = []
        path: List[int] = []
        visited = {int(subject_id)}
        first_rel = rel_ids[0]
        ans = self.query(first_rel, subject_id, subject_vec, context, at_time=at_time)
        steps.append(ans)
        if ans.abstained:
            return MultiHopAnswer(UNRESOLVED_ID, 0.0, True, path, steps)
        if int(ans.value_id) in visited:
            return MultiHopAnswer(UNRESOLVED_ID, 0.0, True, path, steps, cycle=True)
        visited.add(int(ans.value_id))
        path.append(int(ans.value_id))
        combined = float(ans.confidence)

        current_key: Optional[np.ndarray] = None
        if ans.hits:
            hit = ans.hits[0]
            rec = self.backend.partition(first_rel).get(
                Handle(rel_id=first_rel, slot=hit.slot, generation=hit.generation)
            )
            current_key = None if rec is None else rec.value

        for hop_idx in range(1, len(rel_ids)):
            rel_id = rel_ids[hop_idx]
            if current_key is None:
                return MultiHopAnswer(UNRESOLVED_ID, 0.0, True, path, steps)
            ans = self.query_by_value(
                rel_id, path[-1], current_key, context, at_time=at_time
            )
            steps.append(ans)
            if ans.abstained:
                return MultiHopAnswer(UNRESOLVED_ID, 0.0, True, path, steps)
            if int(ans.value_id) in visited:
                return MultiHopAnswer(UNRESOLVED_ID, 0.0, True, path, steps, cycle=True)
            visited.add(int(ans.value_id))
            path.append(int(ans.value_id))
            rec = None
            if ans.hits:
                hit = ans.hits[0]
                rec = self.backend.partition(rel_id).get(
                    Handle(rel_id=rel_id, slot=hit.slot, generation=hit.generation)
                )
            current_key = None if rec is None else rec.value
            combined *= float(ans.confidence) * (gamma_hop if hop_idx >= 1 else 1.0)

        if combined <= self.policy.tau_p:
            return MultiHopAnswer(UNRESOLVED_ID, combined, True, path, steps)
        return MultiHopAnswer(int(path[-1]), float(combined), False, path, steps)

    # -- handles / maintenance --------------------------------------------
    def read(self, handle: Handle) -> Optional[SlotRecord]:
        return self.backend.get(handle)

    def invalidate(self, handle: Handle, at_time: int = INT64_MAX) -> bool:
        return self.backend.invalidate(handle, at_time)

    def flag_records(self, record_ids: Sequence[int], flagged: bool = True) -> int:
        ids = {int(r) for r in record_ids}
        count = 0
        for handle in self.handles(only_active=True):
            rec = self.read(handle)
            if rec is not None and rec.record_id in ids:
                part = self.backend.partition(handle.rel_id)
                part.flagged[handle.slot] = flagged
                count += 1
        return count

    def flag(self, handles: Sequence[Handle], flagged: bool = True) -> int:
        """Flag records for factual examination without changing salience."""
        count = 0
        for h in handles:
            part = self.backend.partition(h.rel_id)
            if part._valid_handle(h.slot, h.generation):
                part.flagged[h.slot] = flagged
                count += 1
        return count

    def handles(self, rel_id: Optional[int] = None, only_active: bool = True) -> List[Handle]:
        if rel_id is None:
            return self.backend.all_handles(only_active=only_active)
        return self.backend.handles(int(rel_id), only_active=only_active)

    def stats(self) -> Dict[str, float]:
        s = self.backend.stats()
        s.update(
            {
                "writes": float(self._write_count),
                "embed_dim": float(self.embed_dim),
                "hdc_dim": float(self.cfg.hdc_dim),
            }
        )
        return s

    def calibration_samples_for_queries(
        self,
        queries: Iterable,
        context: Optional[ContextState] = None,
        *,
        at_time: Optional[int] = None,
    ) -> List[CalibrationSample]:
        """Build calibration samples from (QuerySpec-like) queries.

        Each query object must expose rel_id, subject_id, subject_vec,
        expected_value_id. Context is either shared or per-query
        ``context_state``.
        """
        samples: List[CalibrationSample] = []
        for q in queries:
            ctx = getattr(q, "context_state", None)
            if ctx is None:
                q_ctx_vec = getattr(q, "context_vec", None)
                if q_ctx_vec is not None:
                    ctx = direct_context_state(self.projection.project_bits(q_ctx_vec))
                else:
                    ctx = context
            ans = self.query(q.rel_id, q.subject_id, q.subject_vec, ctx, at_time=at_time)
            if ans.features is None:
                # No evidence: feature vector of an abstain-with-zero-evidence case.
                features = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
            else:
                features = ans.features
            correct = int(not ans.abstained and ans.value_id == q.expected_value_id)
            samples.append(
                CalibrationSample(
                    features=features,
                    correct=correct,
                    reward_if_answered=1.0 if correct else -1.0,
                    true_value_id=int(q.expected_value_id),
                )
            )
        return samples
