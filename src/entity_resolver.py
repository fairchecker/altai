"""Stage A.5 D-4: associative entity resolution for masked IDs.

Perceptual similarity proposes candidates; contextual/co-occurrence evidence
from LTM breaks look-alike ties.  The resolver never resolves from similarity
alone and always applies the Invariant-1 safety gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from src.consolidation import Consolidator
from src.context import ContextState
from src.entity_store import EntityStore, UNRESOLVED_ID
from src.hdc_ops import hamming_similarity
from src.index_backend import Handle
from src.kv_memory import KVMemory
from src.relation_proposer import RelationType


@dataclass
class ResolutionResult:
    entity_id: int
    confidence: float
    perceptual_score: float
    associative_score: float
    associative_margin: float
    abstained: bool
    candidates: List[Dict[str, float]] = field(default_factory=list)


class AssociativeEntityResolver:
    """Resolve a masked subject using perceptual proposals + associative evidence."""

    def __init__(
        self,
        entity_store: EntityStore,
        *,
        top_k: int = 4,
        tau_perc: float = 0.70,
        tau_unique: float = 0.90,
        delta_twin: float = 0.12,
        beta_perc: float = 1.0,
        beta_assoc: float = 2.0,
        tau_id: float = 0.70,
        tau_assoc_min: float = 0.20,
        tau_assoc_margin: float = 0.05,
    ) -> None:
        self.entity_store = entity_store
        self.top_k = int(top_k)
        self.tau_perc = float(tau_perc)
        self.tau_unique = float(tau_unique)
        self.delta_twin = float(delta_twin)
        self.beta_perc = float(beta_perc)
        self.beta_assoc = float(beta_assoc)
        self.tau_id = float(tau_id)
        self.tau_assoc_min = float(tau_assoc_min)
        self.tau_assoc_margin = float(tau_assoc_margin)

    @staticmethod
    def _softmax(energies: np.ndarray) -> np.ndarray:
        e = np.asarray(energies, dtype=np.float64)
        e = e - np.max(e)
        exp = np.exp(e)
        return exp / max(float(exp.sum()), 1e-12)

    def _value_match(
        self,
        memory: KVMemory,
        ans,
        evidence_bits: np.ndarray,
        evidence_id: Optional[int],
    ) -> float:
        if ans.abstained or not ans.hits:
            return 0.0
        hit = ans.hits[0]
        if evidence_id is not None and int(ans.value_id) == int(evidence_id):
            return 1.0
        rec = memory.read(Handle(rel_id=hit.rel_id, slot=hit.slot, generation=hit.generation))
        if rec is None:
            return 0.0
        sim = float(hamming_similarity(rec.value, evidence_bits, memory.cfg.hdc_dim))
        if sim < 0.60:
            return 0.0
        return max(0.0, min(1.0, sim)) * max(0.0, min(1.0, float(ans.confidence)))

    def _assoc_score(
        self,
        entity_id: int,
        context: ContextState,
        evidence: Optional[dict],
        memory: KVMemory,
        consolidator: Optional[Consolidator],
    ) -> float:
        if not evidence:
            return 0.0
        ent = self.entity_store.get(int(entity_id))
        if ent is None:
            return 0.0
        scores: List[float] = []
        proj = memory.projection

        loc_vec = evidence.get("location_vec")
        if loc_vec is not None:
            ans = memory.query(
                int(RelationType.LOCATED_IN), int(entity_id), ent.latent_vec, context
            )
            scores.append(
                self._value_match(
                    memory,
                    ans,
                    proj.project(loc_vec),
                    evidence.get("location_id"),
                )
            )
        co_vec = evidence.get("co_entity_vec")
        if co_vec is not None:
            ans = memory.query(
                int(RelationType.CO_OCCURS), int(entity_id), ent.latent_vec, context
            )
            scores.append(
                self._value_match(
                    memory,
                    ans,
                    proj.project(co_vec),
                    evidence.get("co_entity_id"),
                )
            )
        return float(max(scores)) if scores else 0.0

    def resolve(
        self,
        subject_vec: np.ndarray,
        *,
        context: ContextState,
        memory: KVMemory,
        evidence: Optional[dict] = None,
        consolidator: Optional[Consolidator] = None,
    ) -> ResolutionResult:
        raw = self.entity_store.match_candidates(
            np.asarray(subject_vec, dtype=np.float32), top_k=self.top_k
        )
        perceptual = [(int(eid), float(cos)) for eid, cos in raw if float(cos) >= self.tau_perc]
        if not perceptual:
            return ResolutionResult(UNRESOLVED_ID, 0.0, 0.0, 0.0, 0.0, True, [])

        candidates: List[Dict[str, float]] = []
        for eid, perc in perceptual:
            assoc = self._assoc_score(eid, context, evidence, memory, consolidator)
            energy = self.beta_perc * perc + self.beta_assoc * assoc
            candidates.append(
                {
                    "entity_id": float(eid),
                    "perceptual_score": float(perc),
                    "associative_score": float(assoc),
                    "energy": float(energy),
                }
            )
        candidates.sort(key=lambda c: c["energy"], reverse=True)
        probs = self._softmax(np.array([c["energy"] for c in candidates], dtype=np.float64))
        for c, p in zip(candidates, probs):
            c["posterior"] = float(p)

        top = candidates[0]
        second_assoc = candidates[1]["associative_score"] if len(candidates) > 1 else 0.0
        assoc_margin = float(top["associative_score"] - second_assoc)
        # Invariant-1 safety gate: perceptual similarity alone is never enough.
        safe = (
            float(top["posterior"]) > self.tau_id
            and float(top["associative_score"]) > self.tau_assoc_min
            and assoc_margin > self.tau_assoc_margin
        )
        # A unique, very close candidate with no look-alike competitor may be
        # resolved without a close associative tie (still requires some support
        # unless there is only one candidate and it is perceptually unambiguous).
        if not safe and len(candidates) == 1:
            unique = (
                float(top["perceptual_score"]) >= self.tau_unique
                and float(top["associative_score"]) > 0.0
            )
            safe = bool(unique)
        eid = int(top["entity_id"]) if safe else UNRESOLVED_ID
        return ResolutionResult(
            entity_id=eid,
            confidence=float(top["posterior"]) if safe else 0.0,
            perceptual_score=float(top["perceptual_score"]),
            associative_score=float(top["associative_score"]),
            associative_margin=assoc_margin,
            abstained=not safe,
            candidates=candidates,
        )
