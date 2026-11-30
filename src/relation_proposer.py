"""Stage A oracle-assisted RelationProposer mapping WorldSim observations to typed candidates."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import List, Optional
import numpy as np

from src.entity_store import EntityStore, UNRESOLVED_ID


class RelationType(IntEnum):
    NEXT = 0
    LOCATED_IN = 1
    OWNS = 2
    CAUSES = 3
    CO_OCCURS = 4
    ATTR = 5


MULTI_VALUED_RELATIONS = frozenset({RelationType.CO_OCCURS})


@dataclass(frozen=True)
class CandidateRelation:
    """A typed associative candidate emitted by the RelationProposer."""

    step_t: int
    episode_id: int
    event_group_id: int
    rel_id: RelationType
    subject_id: int
    value_id: int
    subject_vec: np.ndarray
    value_vec: np.ndarray
    is_multi_valued: bool
    world_reward: float = 0.0
    is_state_transition: bool = False


class RelationProposer:
    """Stage A oracle-assisted event parser.

    Converts structured WorldSim observations into typed CandidateRelation objects.
    Does NOT claim autonomous relation discovery from raw unstructured pixels/text.
    """

    def propose(
        self,
        obs: "Observation",  # noqa: F821
        prev_obs: Optional["Observation"],  # noqa: F821
        entity_store: EntityStore,
    ) -> List[CandidateRelation]:
        candidates: List[CandidateRelation] = []

        subj_id = entity_store.resolve_identity(obs.subject_vec, explicit_id=obs.subject_id)

        # 1. Explicit relational event (LOCATED_IN, OWNS, CAUSES, CO_OCCURS, ATTR)
        if obs.rel_hint is not None and obs.target_vec is not None:
            rel = RelationType(obs.rel_hint)
            val_id = entity_store.resolve_identity(obs.target_vec, explicit_id=obs.target_id)
            candidates.append(
                CandidateRelation(
                    step_t=obs.step_t,
                    episode_id=obs.episode_id,
                    event_group_id=obs.event_group_id,
                    rel_id=rel,
                    subject_id=subj_id,
                    value_id=val_id,
                    subject_vec=obs.subject_vec,
                    value_vec=obs.target_vec,
                    is_multi_valued=(rel in MULTI_VALUED_RELATIONS),
                    world_reward=obs.world_reward,
                    is_state_transition=(obs.event_type == "MOVE"),
                )
            )

        # 2. Temporal NEXT transition from previous observation in the same episode
        if (
            prev_obs is not None
            and prev_obs.episode_id == obs.episode_id
            and obs.event_type != "QUERY"
            and prev_obs.event_type != "QUERY"
        ):
            prev_subj_id = entity_store.resolve_identity(
                prev_obs.subject_vec, explicit_id=prev_obs.subject_id
            )
            candidates.append(
                CandidateRelation(
                    step_t=obs.step_t,
                    episode_id=obs.episode_id,
                    event_group_id=obs.event_group_id,
                    rel_id=RelationType.NEXT,
                    subject_id=prev_subj_id,
                    value_id=subj_id,
                    subject_vec=prev_obs.subject_vec,
                    value_vec=obs.subject_vec,
                    is_multi_valued=False,
                    world_reward=obs.world_reward,
                    is_state_transition=False,
                )
            )

        return candidates