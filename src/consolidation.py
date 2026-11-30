"""Milestone 3: epoch-watermarked consolidation, decay, contradictions, graduation.

Two mechanisms are deliberately separated:
  * retry idempotency: sleep(epoch) with epoch <= last_decay_epoch is a strict
    no-op, so re-running the same consolidation never decays twice;
  * temporal decay: advancing the epoch applies reliability-modulated decay
    exactly once and idempotently re-graduates qualifying semantic facts.

Graduated facts retain the record_ids that supported them, so invalidating an
episode revokes semantic support rather than leaving stale semantics behind.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.hdc_ops import hamming_similarity
from src.index_backend import INT64_MAX, Handle, SlotRecord
from src.kv_memory import KVMemory, QueryAnswer
from src.relation_proposer import MULTI_VALUED_RELATIONS

FactKey = Tuple[int, int, int]  # rel_id, subject_id, value_id


@dataclass
class SemanticFact:
    rel_id: int
    subject_id: int
    value_id: int
    record_ids: Set[int] = field(default_factory=set)
    episodes: Set[int] = field(default_factory=set)
    reliability: float = 0.0
    support_share: float = 0.0
    created_epoch: int = -1
    updated_epoch: int = -1

    @property
    def key(self) -> FactKey:
        return (self.rel_id, self.subject_id, self.value_id)

    @property
    def support(self) -> int:
        return len(self.record_ids)


@dataclass(frozen=True)
class SleepReport:
    applied: bool
    epoch: int
    decayed: int
    pruned: int
    graduated: int
    revoked: int
    reason: str = ""


@dataclass(frozen=True)
class Contradiction:
    new_value_id: int
    old_value_id: int
    old_record_id: int
    old_handle: Handle
    old_reliability: float
    context_similarity: float
    overlapping_from: int
    overlapping_until: int


class Consolidator:
    """Sleep / graduation / contradiction engine over a KVMemory arena."""

    def __init__(
        self,
        memory: KVMemory,
        *,
        grad_min_episodes: Optional[int] = None,
        grad_max_ctx_sim: Optional[float] = None,
        grad_min_support_share: Optional[float] = None,
        contradiction_ctx_sim: float = 0.5,
    ) -> None:
        cfg = memory.cfg
        self.memory = memory
        self.grad_min_episodes = int(
            cfg.grad_min_episodes if grad_min_episodes is None else grad_min_episodes
        )
        self.grad_max_ctx_sim = float(
            cfg.grad_max_ctx_sim if grad_max_ctx_sim is None else grad_max_ctx_sim
        )
        self.grad_min_support_share = float(
            cfg.grad_min_support_share if grad_min_support_share is None else grad_min_support_share
        )
        self.contradiction_ctx_sim = float(contradiction_ctx_sim)
        self.last_consolidated_episode_id: int = -1
        self.last_decay_epoch: int = -1
        self.facts: Dict[FactKey, SemanticFact] = {}
        self._revoked_record_ids: Set[int] = set()

    # ------------------------------------------------------------------
    # Iteration helpers
    # ------------------------------------------------------------------
    def _active_records(
        self,
        max_episode: Optional[int] = None,
        *,
        include_superseded: bool = False,
    ):
        for handle in self.memory.handles(only_active=True):
            rec = self.memory.read(handle)
            if rec is None:
                continue
            if max_episode is not None and rec.episode_id > max_episode:
                continue
            # State transitions mark the old record valid_until=step.  Such a
            # record is historical, not a candidate for a current semantic fact.
            if not include_superseded and rec.valid_until != INT64_MAX:
                continue
            if int(rec.record_id) in self._revoked_record_ids:
                continue
            yield handle, rec

    def _pairwise_max_ctx_similarity(self, records: Sequence[SlotRecord]) -> float:
        """Max cross-context similarity after collapsing near-identical contexts.

        Repetitions of the same situation (e.g. one exception seen three times)
        must not count as context diversity, otherwise no group can graduate.
        """
        if len(records) < 2:
            return 1.0
        representatives: List[SlotRecord] = []
        for rec in records:
            if any(
                float(hamming_similarity(rec.c_slow, rep.c_slow, self.memory.cfg.hdc_dim)) >= 0.70
                for rep in representatives
            ):
                continue
            representatives.append(rec)
        if len(representatives) < 2:
            return 1.0
        max_sim = -1.0
        for i in range(len(representatives)):
            for j in range(i + 1, len(representatives)):
                sim = float(
                    hamming_similarity(
                        representatives[i].c_slow,
                        representatives[j].c_slow,
                        self.memory.cfg.hdc_dim,
                    )
                )
                max_sim = max(max_sim, sim)
        return max_sim

    # ------------------------------------------------------------------
    # Epoch-watermarked decay
    # ------------------------------------------------------------------
    def sleep(self, epoch: int, *, up_to_episode: Optional[int] = None) -> SleepReport:
        """Apply one decay step for a *new* epoch; same/older epoch is a no-op."""
        if int(epoch) <= self.last_decay_epoch:
            return SleepReport(
                applied=False,
                epoch=int(epoch),
                decayed=0,
                pruned=0,
                graduated=0,
                revoked=0,
                reason="retry-idempotent",
            )
        decayed = 0
        pruned = 0
        cfg = self.memory.cfg
        for handle in self.memory.handles(only_active=True):
            rec = self.memory.read(handle)
            if rec is None:
                continue
            part = self.memory.backend.partition(handle.rel_id)
            importance = rec.reliability * (1.0 + abs(rec.salience))
            if (not rec.flagged) and importance > cfg.tau_prot:
                continue  # protected rare/salient record
            factor = cfg.lambda_base + (cfg.lambda_max - cfg.lambda_base) * float(
                np.clip(rec.reliability, 0.0, 1.0)
            )
            if rec.flagged:
                # Flagged records lose tau_prot immunity and decay faster.
                factor *= float(cfg.flag_decay_multiplier)
            new_r = float(rec.reliability * factor)
            part.reliability[handle.slot] = new_r
            decayed += 1
            if new_r < cfg.tau_prune:
                part.invalidate(handle, at_time=INT64_MAX)
                pruned += 1
        self.last_decay_epoch = int(epoch)
        graduated = revoked = 0
        target = self.last_consolidated_episode_id if up_to_episode is None else int(up_to_episode)
        if target >= 0:
            # Refresh/graduate with the already-known episode watermark; this
            # keeps facts consistent with the post-decay arena and honors the
            # "advancing epoch graduates qualifying groups" contract.
            rep = self.consolidate(target, epoch=int(epoch))
            graduated = rep.graduated
            revoked = rep.revoked
        return SleepReport(
            applied=True,
            epoch=int(epoch),
            decayed=decayed,
            pruned=pruned,
            graduated=graduated,
            revoked=revoked,
        )

    # ------------------------------------------------------------------
    # Semantic graduation
    # ------------------------------------------------------------------
    def consolidate(self, episode_id: int, *, epoch: Optional[int] = None) -> SleepReport:
        """Graduate qualifying groups up to episode_id; idempotent for repeats."""
        target = int(episode_id)
        if target < self.last_consolidated_episode_id:
            return SleepReport(
                applied=False,
                epoch=self.last_decay_epoch if epoch is None else int(epoch),
                decayed=0,
                pruned=0,
                graduated=0,
                revoked=0,
                reason="already-consolidated",
            )
        eff_epoch = self.last_decay_epoch if epoch is None else int(epoch)
        groups: Dict[FactKey, List[Tuple[Handle, SlotRecord]]] = {}
        subject_totals: Dict[Tuple[int, int], int] = {}
        for handle, rec in self._active_records(max_episode=target):
            key = (int(handle.rel_id), int(rec.subject_id), int(rec.value_id))
            groups.setdefault(key, []).append((handle, rec))
            subject_totals[(int(handle.rel_id), int(rec.subject_id))] = (
                subject_totals.get((int(handle.rel_id), int(rec.subject_id)), 0) + 1
            )

        new_facts: Dict[FactKey, SemanticFact] = {}
        for key, rows in groups.items():
            rel_id, subject_id, value_id = key
            records = [r for _, r in rows]
            episodes = {r.episode_id for r in records if r.episode_id >= 0}
            total = max(1, subject_totals[(rel_id, subject_id)])
            share = len(records) / total
            max_ctx = self._pairwise_max_ctx_similarity(records)
            qualifies = (
                len(episodes) >= self.grad_min_episodes
                and max_ctx < self.grad_max_ctx_sim
                and share >= self.grad_min_support_share
            )
            if not qualifies:
                continue
            fact = SemanticFact(
                rel_id=rel_id,
                subject_id=subject_id,
                value_id=value_id,
                record_ids={int(r.record_id) for r in records},
                episodes=episodes,
                reliability=float(np.mean([r.reliability for r in records])),
                support_share=float(share),
                created_epoch=eff_epoch,
                updated_epoch=eff_epoch,
            )
            existing = self.facts.get(key)
            if existing is not None:
                fact.created_epoch = existing.created_epoch
            new_facts[key] = fact

        graduated = len(new_facts)
        revoked = 0
        for key in list(self.facts.keys()):
            if key not in new_facts:
                del self.facts[key]
                revoked += 1
        for key, fact in new_facts.items():
            prev = self.facts.get(key)
            if prev is not None:
                fact.created_epoch = prev.created_epoch
                fact.updated_epoch = eff_epoch
            self.facts[key] = fact
        self.last_consolidated_episode_id = max(self.last_consolidated_episode_id, target)
        return SleepReport(
            applied=True,
            epoch=eff_epoch,
            decayed=0,
            pruned=0,
            graduated=graduated,
            revoked=revoked,
            reason="consolidated",
        )

    def refresh(self, *, epoch: Optional[int] = None) -> SleepReport:
        """Recompute facts without sweeping episodes beyond the watermark."""
        eff_epoch = self.last_decay_epoch if epoch is None else int(epoch)
        if self.last_consolidated_episode_id < 0:
            self.facts.clear()
            return SleepReport(
                applied=False,
                epoch=eff_epoch,
                decayed=0,
                pruned=0,
                graduated=0,
                revoked=0,
                reason="no-consolidation-watermark",
            )
        return self.consolidate(self.last_consolidated_episode_id, epoch=epoch)

    # ------------------------------------------------------------------
    # Revocation by record provenance
    # ------------------------------------------------------------------
    def revoke_record(self, record_id: int) -> int:
        """Retire a record_id from semantic support even while the slot is active.

        The id is kept in an exclusion set so a later refresh cannot silently
        re-add it from the still-active arena slot.
        """
        self._revoked_record_ids.add(int(record_id))
        removed = 0
        for key in list(self.facts.keys()):
            fact = self.facts[key]
            if int(record_id) in fact.record_ids:
                fact.record_ids.discard(int(record_id))
                removed += 1
                if fact.support == 0:
                    del self.facts[key]
        self.refresh()
        return removed

    # ------------------------------------------------------------------
    # Contradictions and state transitions
    # ------------------------------------------------------------------
    def find_contradictions(
        self,
        rel_id: int,
        subject_id: int,
        value_id: int,
        c_slow: np.ndarray,
        valid_from: int,
        valid_until: int,
    ) -> List[Contradiction]:
        if subject_id < 0 or value_id < 0:
            return []
        # Contradiction is defined only for single-valued relations; CO_OCCURS
        # and other multi-valued relations may legitimately hold several values.
        if int(rel_id) in {int(r) for r in MULTI_VALUED_RELATIONS}:
            return []
        out: List[Contradiction] = []
        part = self.memory.backend.partition(int(rel_id))
        for handle in self.memory.handles(int(rel_id), only_active=True):
            rec = self.memory.read(handle)
            if rec is None or rec.subject_id != int(subject_id):
                continue
            if rec.value_id == int(value_id):
                continue
            if rec.value_id < 0:
                continue
            overlap_from = max(int(valid_from), rec.valid_from)
            overlap_until = min(int(valid_until), rec.valid_until)
            if overlap_from >= overlap_until:
                continue  # sequential transition: half-open intervals do not overlap
            ctx_sim = float(
                hamming_similarity(rec.c_slow, c_slow, self.memory.cfg.hdc_dim)
            )
            if ctx_sim < self.contradiction_ctx_sim:
                continue  # compatible-context requirement
            out.append(
                Contradiction(
                    new_value_id=int(value_id),
                    old_value_id=int(rec.value_id),
                    old_record_id=int(rec.record_id),
                    old_handle=handle,
                    old_reliability=float(rec.reliability),
                    context_similarity=ctx_sim,
                    overlapping_from=overlap_from,
                    overlapping_until=overlap_until,
                )
            )
        return out

    def resolve_contradiction(
        self,
        contradictions: Sequence[Contradiction],
        new_reliability: float = 1.0,
    ) -> int:
        """Invalidate contradicting records no more reliable than the new write."""
        invalidated = 0
        for c in contradictions:
            if c.old_reliability > float(new_reliability):
                continue
            if self.memory.invalidate(c.old_handle):
                invalidated += 1
                self.revoke_record(c.old_record_id)
        return invalidated

    def apply_state_transition(
        self,
        rel_id: int,
        subject_id: int,
        step: int,
        *,
        keep_handle: Optional[Handle] = None,
    ) -> int:
        """Supersede prior state records at step without flagging a contradiction."""
        superseded = 0
        for handle in self.memory.handles(int(rel_id), only_active=True):
            if keep_handle is not None and (handle.slot, handle.rel_id) == (
                keep_handle.slot,
                keep_handle.rel_id,
            ):
                continue
            rec = self.memory.read(handle)
            if rec is None or rec.subject_id != int(subject_id):
                continue
            if rec.valid_from >= int(step):
                continue
            part = self.memory.backend.partition(handle.rel_id)
            part.valid_until[handle.slot] = int(step)
            superseded += 1
        return superseded

    # ------------------------------------------------------------------
    # Semantic queries
    # ------------------------------------------------------------------
    def facts_for(self, rel_id: int, subject_id: int) -> List[SemanticFact]:
        return [
            f
            for f in self.facts.values()
            if f.rel_id == int(rel_id) and f.subject_id == int(subject_id)
        ]

    def semantic_answer(self, rel_id: int, subject_id: int) -> Optional[QueryAnswer]:
        facts = self.facts_for(rel_id, subject_id)
        if not facts:
            return None
        facts = sorted(
            facts,
            key=lambda f: (f.support_share, len(f.episodes), f.reliability),
            reverse=True,
        )
        top = facts[0]
        second = facts[1].support_share if len(facts) > 1 else 0.0
        margin = float(top.support_share - second)
        support_episodes = len(top.episodes)
        confidence = float(min(1.0, 1.0 - 0.5**max(1, support_episodes)))
        reliability = float(top.support_share)
        abstained = (
            top.support_share < self.grad_min_support_share
            or confidence < 0.5
            or margin <= 0.0
        )
        return QueryAnswer(
            value_id=int(top.value_id),
            confidence=confidence,
            margin=margin,
            reliability=reliability,
            abstained=bool(abstained),
            source="SEMANTIC",
            hits=[],
            features=np.array(
                [0.0, 0.0, 0.0, margin, reliability, np.log1p(support_episodes)],
                dtype=np.float64,
            ),
            support=support_episodes,
            provenance=sorted(int(r) for r in top.record_ids),
        )
