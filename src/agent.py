"""Milestone 2: end-to-end online loop with explicit LTM/WM/joint provenance.

The agent keeps a long-term relation-partitioned memory and a small working
memory.  Predictions are made before writing each observed event; the
TemporalProcessor therefore sees genuine held-out occurrences.  Query feedback
only flags contributing LTM records and never feeds pragmatic salience.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from config import DEFAULT_RELATION_WEIGHTS, MemoryConfig
from src.context import ContextState, ContextTracker, direct_context_state
from src.surprise_context import SurpriseGatedContextTracker
from src.consolidation import Consolidator
from src.entity_resolver import AssociativeEntityResolver, ResolutionResult
from src.eligibility import EligibilityTracker, Signature
from src.hdc_ops import SimHashProjection, hamming_similarity, permute_bits, unpack_bipolar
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
    candidate: CandidateRelation
    valid_until: int = INT64_MAX
    committed: bool = False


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
        relation_weights: Optional[dict] = None,
        use_relation_weights: bool = True,
    ) -> None:
        self.hdc_dim = int(hdc_dim)
        self.capacity = int(capacity)
        self.omega_cont = float(omega_cont)
        self.omega_ctx = float(omega_ctx)
        self.lambda_fast = float(lambda_fast)
        self.policy = abstention or DecisionPolicy()
        self.relation_weights = dict(relation_weights) if relation_weights else {}
        self.use_relation_weights = bool(use_relation_weights)
        self._records: List[WMRecord] = []

    def weights_for(self, rel_id: int) -> tuple:
        if self.use_relation_weights and int(rel_id) in self.relation_weights:
            return self.relation_weights[int(rel_id)]
        return (self.omega_cont, self.omega_ctx, self.lambda_fast)

    def reset(self) -> None:
        self._records.clear()

    def add(
        self, candidate: CandidateRelation, context: ContextState, projection: SimHashProjection
    ) -> Optional[WMRecord]:
        if candidate.subject_id == -1 or candidate.value_id == -1:
            return None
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
            candidate=candidate,
        )
        self._records.append(rec)
        if len(self._records) > self.capacity:
            del self._records[: len(self._records) - self.capacity]
        return rec

    def recent_uncommitted(
        self, episode_id: int, step: int, horizon: int
    ) -> List[WMRecord]:
        return [
            rec
            for rec in self._records
            if (not rec.committed)
            and rec.episode_id == int(episode_id)
            and int(step) - int(horizon) <= rec.step_t <= int(step)
        ]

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
            wc, wx, lf = self.weights_for(rec.rel_id)
            score = wc * c + wx * (lf * f + (1.0 - lf) * s)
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
    delayed_captured: int = 0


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
    enable_associative_resolution: bool = False
    use_surprise_gated_context: bool = False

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
            relation_weights=self.cfg.relation_weights or DEFAULT_RELATION_WEIGHTS,
            use_relation_weights=self.cfg.use_relation_weights,
        )
        if self.use_surprise_gated_context:
            self.tracker = SurpriseGatedContextTracker(
                self.cfg.hdc_dim,
                alpha_fast=self.cfg.alpha_fast,
                alpha_slow=self.cfg.alpha_slow,
            )
        else:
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
        self.resolver: Optional[AssociativeEntityResolver] = None
        self._prev_obs = None
        self._delayed_captures = 0
        self._contradictions_resolved = 0
        self._transitions_applied = 0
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

    def _tracker_has_events(self) -> bool:
        if isinstance(self.tracker, SurpriseGatedContextTracker):
            return bool(self.tracker._fast._events)
        return bool(self.tracker._events)

    def _fast_state(self, h_ctx: np.ndarray) -> ContextState:
        if isinstance(self.tracker, SurpriseGatedContextTracker):
            if self._tracker_has_events():
                return self.tracker.state(query_context=h_ctx)
            return ContextState(fast=permute_bits(h_ctx, self.tracker._fast.rho), slow=h_ctx.copy())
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
        # BUG-2: candidates are stored with the causal pre-observation fast
        # context; the current event is appended after the candidate writes.
        if isinstance(self.tracker, SurpriseGatedContextTracker):
            write_state = ContextState(fast=state.fast.copy(), slow=state.slow.copy())
        else:
            write_state = ContextState(fast=state.fast.copy(), slow=h_ctx.copy())

        written = 0
        captured = 0
        candidates = self.proposer.propose(obs, self._prev_obs, entity_store)
        if self.enable_associative_resolution and learn:
            if self.resolver is None:
                self.resolver = AssociativeEntityResolver(entity_store)
            evidence = None
            if obs.target_vec is not None:
                if obs.rel_hint == RelationType.LOCATED_IN:
                    evidence = {"location_vec": obs.target_vec}
                elif obs.rel_hint == RelationType.CO_OCCURS:
                    evidence = {"co_entity_vec": obs.target_vec}
            resolved = []
            for cand in candidates:
                if cand.subject_id == -1:
                    rr = self.resolver.resolve(
                        obs.subject_vec, context=state, memory=self.ltm, evidence=evidence
                    )
                    if not rr.abstained:
                        cand = replace(cand, subject_id=int(rr.entity_id))
                resolved.append(cand)
            candidates = resolved
        if learn:
            sigs: List[Signature] = [
                (int(c.rel_id), int(c.subject_id), int(c.value_id)) for c in candidates
            ]
            if int(obs.event_group_id) != -1:
                self.eligibility.observe_group(
                    int(obs.event_group_id), sigs, salient=abs(float(obs.world_reward)) > 0.0
                )
            for cand in candidates:
                if cand.subject_id == -1 or cand.value_id == -1:
                    continue
                # Features are computed against M_-t and reused for both the
                # gate decision and the shadow log (never after the write).
                feat = self._gate_features(cand, state) if (
                    self.gate is not None or self.shadow_logger is not None
                ) else None
                # Working memory always sees the candidate, even if LTM rejects it.
                wm_rec = self.wm.add(cand, write_state, self.projection)
                if cand.is_state_transition:
                    self.wm.apply_state_transition(
                        int(cand.rel_id), int(cand.subject_id), int(obs.step_t)
                    )
                admit = True if self.gate is None else bool(self.gate(feat))
                if self.shadow_logger is not None and feat is not None:
                    self.shadow_logger(
                        {
                            "features": feat,
                            "signature": (int(cand.rel_id), int(cand.subject_id), int(cand.value_id)),
                            "episode_id": int(obs.episode_id),
                            "step": int(obs.step_t),
                            "admitted": bool(admit),
                        }
                    )
                if not admit:
                    continue
                if self.consolidator is not None and not cand.is_state_transition:
                    contradictions = self.consolidator.find_contradictions(
                        int(cand.rel_id),
                        int(cand.subject_id),
                        int(cand.value_id),
                        write_state.slow_packed(),
                        int(cand.step_t),
                        INT64_MAX,
                    )
                    if contradictions:
                        self._contradictions_resolved += self.consolidator.resolve_contradiction(
                            contradictions
                        )
                handle = self.ltm.write(cand, write_state)
                if handle is not None:
                    written += 1
                    if wm_rec is not None:
                        wm_rec.committed = True
                if cand.is_state_transition:
                    self._transitions_applied += 1
                if handle is not None and self.consolidator is not None and cand.is_state_transition:
                    self.consolidator.apply_state_transition(
                        int(cand.rel_id),
                        int(cand.subject_id),
                        int(obs.step_t),
                        keep_handle=handle,
                    )
            if self.cfg.enable_delayed_capture and abs(float(obs.world_reward)) > 0.0:
                captured = self._capture_delayed(obs)

        # BUG-2: only now does step t join the causal context for t+1.
        self.tracker.observe(h_subject, h_ctx)
        self._prev_obs = obs
        return StepDiagnostics(
            ltm_error=errors[0] if errors else None,
            wm_error=errors[1] if errors else None,
            joint_error=errors[2] if errors else None,
            ltm_prediction=ltm_pred,
            wm_prediction=wm_pred,
            written=written,
            heldout=not learn,
            delayed_captured=captured,
        )

    def _capture_delayed(self, obs) -> int:
        """Promote recent uncommitted WM traces on a salient world event (D-2)."""
        captured = 0
        step = int(obs.step_t)
        episode = int(obs.episode_id)
        for rec in self.wm.recent_uncommitted(episode, step, self.cfg.capture_horizon):
            sig = (int(rec.rel_id), int(rec.subject_id), int(rec.value_id))
            dp = self.eligibility.delta_p(sig)
            bridge = (
                int(rec.subject_id) in {int(obs.subject_id), int(obs.target_id)}
                or int(rec.value_id) in {int(obs.subject_id), int(obs.target_id)}
            )
            if dp <= self.cfg.tau_dp and not bridge:
                continue
            age = max(0, step - int(rec.step_t))
            reliability = float(self.cfg.capture_eta * (self.cfg.capture_decay ** age))
            inherited = replace(rec.candidate, world_reward=float(obs.world_reward))
            capture_state = ContextState(
                fast=unpack_bipolar(rec.fast),
                slow=unpack_bipolar(rec.slow),
            )
            handle = self.ltm.write(
                inherited,
                capture_state,
                reliability=reliability,
                valid_from=int(rec.step_t),
                episode_id=int(rec.episode_id),
            )
            if handle is not None:
                rec.committed = True
                captured += 1
        self._delayed_captures += captured
        return captured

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
    def answer_query(
        self,
        query,
        *,
        at_time: Optional[int] = None,
        evidence: Optional[dict] = None,
    ) -> QueryAnswer:
        h_ctx = self.projection.project_bits(query.context_vec)
        state = self._fast_state(h_ctx)
        if self.enable_associative_resolution and int(query.subject_id) == -1 and self.resolver is not None:
            rr = self.resolver.resolve(
                query.subject_vec, context=state, memory=self.ltm, evidence=evidence
            )
            if not rr.abstained:
                query = replace(query, subject_id=int(rr.entity_id))
        ltm_ans = self.ltm.query(
            int(query.rel_id), int(query.subject_id), query.subject_vec, state,
            at_time=at_time,
        )
        if not self.use_wm:
            wm_ans = QueryAnswer(-1, 0.0, 0.0, 0.0, True, "WM")
        else:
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
        out["delayed_captures"] = float(self._delayed_captures)
        out["contradictions_resolved"] = float(self._contradictions_resolved)
        out["transitions_applied"] = float(self._transitions_applied)
        return out
