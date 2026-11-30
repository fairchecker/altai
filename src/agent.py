"""Milestone 2: end-to-end online loop with explicit LTM/WM/joint provenance.

The agent keeps a long-term relation-partitioned memory and a small working
memory.  Predictions are made before writing each observed event; the
TemporalProcessor therefore sees genuine held-out occurrences.  Query feedback
only flags contributing LTM records and never feeds pragmatic salience.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from config import MemoryConfig
from src.context import ContextState, ContextTracker, direct_context_state
from src.consolidation import Consolidator
from src.eligibility import EligibilityTracker, Signature
from src.hdc_ops import SimHashProjection, hamming_similarity, permute_bits
from src.index_backend import INT64_MAX, Handle
from src.kv_memory import DecisionPolicy, KVMemory, QueryAnswer
from src.relation_proposer import CandidateRelation, RelationProposer, RelationType
from src.temporal_processor import ProgressSnapshot, TemporalProcessor


@dataclass
class WMRecord:
    rel_id: int
    subject_id: int
    value_id: int
    content_key: np.ndarray
    value_key: np.ndarray
    fast: np.ndarray
    slow: np.ndarray
    episode_id: int
    step_t: int
    valid_until: int = INT64_MAX


class WorkingMemory:
    """Bounded recent-episodic buffer; source of the WM-memorization echo."""

    def __init__(
        self,
        hdc_dim: int,
        *,
        capacity: int = 32,
        omega_cont: float = 0.65,
        omega_ctx: float = 0.35,
        lambda_fast: float = 0.35,
        abstention: Optional[DecisionPolicy] = None,
    ) -> None:
        self.hdc_dim = int(hdc_dim)
        self.capacity = int(capacity)
        self.omega_cont = float(omega_cont)
        self.omega_ctx = float(omega_ctx)
        self.lambda_fast = float(lambda_fast)
        self.policy = abstention or DecisionPolicy()
        self._records: List[WMRecord] = []

    def reset(self) -> None:
        self._records.clear()

    def add(self, candidate: CandidateRelation, context: ContextState, projection: SimHashProjection) -> None:
        if candidate.subject_id == -1 or candidate.value_id == -1:
            return
        rec = WMRecord(
            rel_id=int(candidate.rel_id),
            subject_id=int(candidate.subject_id),
            value_id=int(candidate.value_id),
            content_key=projection.project(candidate.subject_vec),
            value_key=projection.project(candidate.value_vec),
            fast=context.fast_packed(),
            slow=context.slow_packed(),
            episode_id=int(candidate.episode_id),
            step_t=int(candidate.step_t),
        )
        self._records.append(rec)
        if len(self._records) > self.capacity:
            del self._records[: len(self._records) - self.capacity]

    def apply_state_transition(self, rel_id: int, subject_id: int, step: int) -> int:
        """Supersede prior WM records for the same (rel, subject) at step."""
        superseded = 0
        for rec in self._records:
            if rec.rel_id != int(rel_id) or rec.subject_id != int(subject_id):
                continue
            if rec.step_t < int(step) and rec.valid_until == INT64_MAX:
                rec.valid_until = int(step)
                superseded += 1
        return superseded

    def query(
        self,
        rel_id: int,
        subject_id: int,
        subject_vec: np.ndarray,
        context: ContextState,
        projection: SimHashProjection,
        *,
        at_time: Optional[int] = None,
    ) -> QueryAnswer:
        if int(subject_id) == -1:
            return QueryAnswer(-1, 0.0, 0.0, 0.0, True, "WM")
        key = projection.project(subject_vec)
        fast = context.fast_packed()
        slow = context.slow_packed()
        scored: List[tuple] = []
        for rec in self._records:
            if rec.rel_id != int(rel_id) or rec.subject_id != int(subject_id):
                continue
            if at_time is not None:
                if rec.step_t > int(at_time) or int(at_time) >= rec.valid_until:
                    continue
            c = float(hamming_similarity(rec.content_key, key, self.hdc_dim))
            f = float(hamming_similarity(rec.fast, fast, self.hdc_dim))
            s = float(hamming_similarity(rec.slow, slow, self.hdc_dim))
            score = self.omega_cont * c + self.omega_ctx * (
                self.lambda_fast * f + (1.0 - self.lambda_fast) * s
            )
            scored.append((score, c, f, s, rec.value_id))
        if not scored:
            return QueryAnswer(-1, 0.0, 0.0, 0.0, True, "WM")
        by_value: Dict[int, List[tuple]] = {}
        for row in scored:
            by_value.setdefault(int(row[4]), []).append(row)
        ordered = sorted(by_value.items(), key=lambda kv: max(r[0] for r in kv[1]), reverse=True)
        top_value, rows = ordered[0]
        top = max(rows, key=lambda r: r[0])
        second = max((max(r[0] for r in v) for _, v in ordered[1:]), default=0.0)
        margin = float(top[0] - second)
        support = len(rows)
        reliability = float(support / (support + 0.5))
        confidence = float(np.clip(top[0], 0.0, 1.0))
        abstained = not self.policy.should_answer(confidence, margin, reliability)
        features = np.array(
            [top[1], top[2], top[3], margin, reliability, np.log1p(support)], dtype=np.float64
        )
        return QueryAnswer(
            value_id=int(top_value),
            confidence=confidence,
            margin=margin,
            reliability=reliability,
            abstained=abstained,
            source="WM",
            hits=[],
            features=features,
            support=support,
        )


@dataclass
class StepDiagnostics:
    ltm_error: Optional[float]
    wm_error: Optional[float]
    joint_error: Optional[float]
    ltm_prediction: int
    wm_prediction: int
    written: int
    heldout: bool = False


@dataclass
class Agent:
    """Online Stage-A agent: propose -> predict -> write -> answer."""

    cfg: MemoryConfig = field(default_factory=MemoryConfig)
    embed_dim: int = 128
    seed: int = 0
    episode_id: int = -1
    wm_capacity: int = 32
    use_wm: bool = True
    gate: Optional[Callable[[np.ndarray], bool]] = None
    shadow_logger: Optional[Callable[[dict], None]] = None

    def __post_init__(self) -> None:
        if getattr(self, "_initialised", False):
            return
        self.ltm = KVMemory(self.cfg, embed_dim=self.embed_dim, seed=self.seed)
        self.wm = WorkingMemory(
            self.cfg.hdc_dim,
            capacity=self.wm_capacity,
            omega_cont=self.cfg.omega_cont,
            omega_ctx=self.cfg.omega_ctx,
            lambda_fast=self.cfg.lambda_fast,
        )
        self.tracker = ContextTracker(
            self.cfg.hdc_dim,
            alpha_fast=self.cfg.alpha_fast,
            alpha_slow=self.cfg.alpha_slow,
        )
        self.processor = TemporalProcessor()
        self.eligibility = EligibilityTracker()
        self.proposer = RelationProposer()
        self.projection = self.ltm.projection
        self.consolidator: Optional[Consolidator] = None
        self._prev_obs = None
        self._initialised = True

    # -- lifecycle --------------------------------------------------------
    def attach_consolidator(self, consolidator: Consolidator) -> None:
        self.consolidator = consolidator

    def start_episode(self, episode_id: int, reset_wm: bool = False) -> None:
        self.episode_id = int(episode_id)
        self.tracker.reset(episode_id)
        self._prev_obs = None
        if reset_wm:
            self.wm.reset()

    def _state_for(self, obs) -> ContextState:
        """Query-time state: order from event history, situation from the explicit ctx.

        Stage A provides the current situational context explicitly; the slow
        channel uses it directly, while the fast channel carries event order.
        This avoids averaging unrelated past situations into c_slow.
        """
        h_ctx = self.projection.project_bits(obs.context_vec)
        return self._fast_state(h_ctx)

    def _fast_state(self, h_ctx: np.ndarray) -> ContextState:
        if self.tracker._events:
            fast = self.tracker.state(query_context=h_ctx).fast
        else:
            fast = permute_bits(h_ctx, self.tracker.rho)
        return ContextState(fast=fast, slow=h_ctx.copy())

    def _predict(self, obs, state: ContextState) -> tuple:
        if obs.rel_hint is None or obs.target_id == -1:
            return -1, -1, None
        prediction_time = int(obs.step_t)
        ltm_ans = self.ltm.query(
            int(obs.rel_hint), int(obs.subject_id), obs.subject_vec, state,
            at_time=prediction_time,
        )
        ltm_pred = -1 if ltm_ans.abstained else int(ltm_ans.value_id)
        wm_pred = -1
        if self.use_wm:
            wm_ans = self.wm.query(
                int(obs.rel_hint),
                int(obs.subject_id),
                obs.subject_vec,
                state,
                self.projection,
                at_time=prediction_time,
            )
            wm_pred = -1 if wm_ans.abstained else int(wm_ans.value_id)
        ltm_err = 0.0 if ltm_pred == obs.target_id else (0.5 if ltm_pred == -1 else 1.0)
        wm_err = 0.0 if wm_pred == obs.target_id else (0.5 if wm_pred == -1 else 1.0)
        if ltm_pred == obs.target_id or wm_pred == obs.target_id:
            joint_err = 0.0
        elif ltm_pred == -1 and wm_pred == -1:
            joint_err = 0.5
        else:
            joint_err = 1.0
        return ltm_pred, wm_pred, (ltm_err, wm_err, joint_err)

    # -- observation ------------------------------------------------------
    def process_observation(self, obs, entity_store, learn: bool = True) -> StepDiagnostics:
        state = self._state_for(obs)
        ltm_pred, wm_pred, errors = self._predict(obs, state)
        if errors is not None:
            if learn:
                self.processor.observe(ltm_error=errors[0], wm_error=errors[1], joint_error=errors[2])
            else:
                self.processor.observe_probe(
                    ltm_error=errors[0], wm_error=errors[1], joint_error=errors[2]
                )

        h_subject = self.projection.project_bits(obs.subject_vec)
        h_ctx = self.projection.project_bits(obs.context_vec)
        post_state = self.tracker.observe(h_subject, h_ctx)
        write_state = ContextState(fast=post_state.fast, slow=h_ctx.copy())

        written = 0
        candidates = self.proposer.propose(obs, self._prev_obs, entity_store)
        if learn:
            sigs: List[Signature] = [
                (int(c.rel_id), int(c.subject_id), int(c.value_id)) for c in candidates
            ]
            if obs.world_reward != 0.0:
                self.eligibility.observe_group(
                    int(obs.event_group_id), sigs, success=obs.world_reward > 0.0
                )
            for cand in candidates:
                if cand.subject_id == -1 or cand.value_id == -1:
                    continue
                # Features are computed against M_-t and reused for both the
                # gate decision and the shadow log (never after the write).
                feat = self._gate_features(cand, state) if (
                    self.gate is not None or self.shadow_logger is not None
                ) else None
                if self.gate is not None and feat is not None and not self.gate(feat):
                    continue
                handle = self.ltm.write(cand, write_state)
                self.wm.add(cand, write_state, self.projection)
                written += 1
                if cand.is_state_transition:
                    self.wm.apply_state_transition(
                        int(cand.rel_id), int(cand.subject_id), int(obs.step_t)
                    )
                if handle is not None and self.consolidator is not None and cand.is_state_transition:
                    self.consolidator.apply_state_transition(
                        int(cand.rel_id),
                        int(cand.subject_id),
                        int(obs.step_t),
                        keep_handle=handle,
                    )
                if self.shadow_logger is not None and feat is not None:
                    self.shadow_logger(
                        {
                            "features": feat,
                            "signature": (int(cand.rel_id), int(cand.subject_id), int(cand.value_id)),
                            "episode_id": int(obs.episode_id),
                            "step": int(obs.step_t),
                        }
                    )
        self._prev_obs = obs
        return StepDiagnostics(
            ltm_error=errors[0] if errors else None,
            wm_error=errors[1] if errors else None,
            joint_error=errors[2] if errors else None,
            ltm_prediction=ltm_pred,
            wm_prediction=wm_pred,
            written=written,
            heldout=not learn,
        )

    def _gate_features(self, cand: CandidateRelation, state: ContextState) -> np.ndarray:
        """Features for the M4 plasticity gate (computed against pre-write memory)."""
        ans = self.ltm.query(int(cand.rel_id), int(cand.subject_id), cand.subject_vec, state)
        existing = 0.0 if ans.abstained else 1.0
        signed = float(cand.world_reward)
        dp = self.eligibility.delta_p(
            (int(cand.rel_id), int(cand.subject_id), int(cand.value_id))
        )
        return np.array(
            [
                ans.confidence,
                ans.margin,
                ans.reliability,
                existing,
                abs(signed),
                signed,
                dp,
                float(cand.is_state_transition),
                1.0 if cand.is_multi_valued else 0.0,
            ],
            dtype=np.float64,
        )

    # -- queries ----------------------------------------------------------
    def answer_query(self, query, *, at_time: Optional[int] = None) -> QueryAnswer:
        h_ctx = self.projection.project_bits(query.context_vec)
        state = self._fast_state(h_ctx)
        ltm_ans = self.ltm.query(
            int(query.rel_id), int(query.subject_id), query.subject_vec, state,
            at_time=at_time,
        )
        if not self.use_wm:
            return ltm_ans
        wm_ans = self.wm.query(
            int(query.rel_id),
            int(query.subject_id),
            query.subject_vec,
            state,
            self.projection,
            at_time=at_time,
        )
        if wm_ans.abstained:
            chosen = ltm_ans
        elif ltm_ans.abstained:
            chosen = wm_ans
        else:
            chosen = wm_ans if wm_ans.confidence > ltm_ans.confidence else ltm_ans
        if chosen.abstained and self.consolidator is not None:
            sem = self.consolidator.semantic_answer(int(query.rel_id), int(query.subject_id))
            if sem is not None and not sem.abstained:
                return sem
        return chosen

    def query_feedback(self, answer: QueryAnswer, reward: float) -> None:
        """A -1 answer flags contributing records; no pragmatic salience update."""
        if reward < 0.0:
            if answer.source == "LTM":
                handles = [
                    Handle(rel_id=h.rel_id, slot=h.slot, generation=h.generation)
                    for h in answer.hits
                ]
                self.ltm.flag(handles)
                ids = [h.record_id for h in answer.hits]
                self.eligibility.apply_query_feedback(ids, reward)
            elif answer.source == "SEMANTIC":
                ids = list(answer.provenance)
                self.ltm.flag_records(ids)
                self.eligibility.apply_query_feedback(ids, reward)

    def progress(self) -> ProgressSnapshot:
        return self.processor.snapshot()

    def stats(self) -> Dict[str, float]:
        out = self.ltm.stats()
        out["wm_size"] = float(len(self.wm._records))
        out["eligibility_groups"] = float(self.eligibility.group_count())
        return out
