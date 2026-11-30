"""Milestone 0: Deterministic Stateful WorldSimEnv and 2x2 Similarity-vs-Association Benchmark."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import SimConfig
from src.entity_store import EntityRecord, EntityStore, UNRESOLVED_ID
from src.relation_proposer import RelationType


@dataclass(frozen=True)
class QuerySpec:
    """A decision-dependent delayed query evaluated on the agent's memory."""

    rel_id: RelationType
    subject_id: int
    subject_vec: np.ndarray
    context_vec: Optional[np.ndarray]
    expected_value_id: int  # UNRESOLVED_ID (-1) if NO valid association exists (abstention expected)
    quadrant: str = "GENERAL"  # "A", "B", "C", "D", "EXCEPTION", "DEFAULT", "GENERAL"
    episode_id: int = -1
    at_time: Optional[int] = None


@dataclass(frozen=True)
class Observation:
    """Single step emitted by WorldSimEnv."""

    step_t: int
    episode_id: int
    event_group_id: int
    event_type: str  # "FACT", "MOVE", "HAZARD", "NOISE", "QUERY"
    subject_vec: np.ndarray
    target_vec: Optional[np.ndarray]
    context_vec: np.ndarray
    subject_id: int
    target_id: int
    rel_hint: Optional[RelationType]
    world_reward: float
    query_spec: Optional[QuerySpec] = None


class WorldSimEnv:
    """Deterministic stateful world-simulation environment.

    Generates:
      1. 2x2 Similarity-vs-Association benchmark (Quadrants A, B, C, D).
      2. Multi-context episodic streams with default rules, contextual exceptions,
         noisy distractors, and decision-dependent delayed queries (+1 / 0 / -1).
    """

    def __init__(self, cfg: Optional[SimConfig] = None) -> None:
        self.cfg = cfg or SimConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.store = EntityStore(embed_dim=self.cfg.embed_dim, seed=self.cfg.seed)
        self.actors: List[EntityRecord] = []
        self.locations: List[EntityRecord] = []
        self.items: List[EntityRecord] = []
        self.hazards: List[EntityRecord] = []
        self.contexts: List[EntityRecord] = []
        self.lookalike_pairs: List[Tuple[EntityRecord, EntityRecord]] = []
        self._build_world()

    def _build_world(self) -> None:
        # Look-alike actor pairs (high perceptual similarity, distinct identities)
        for i in range(self.cfg.num_lookalike_pairs):
            cos_val = float(
                self.rng.uniform(self.cfg.lookalike_cos_min, self.cfg.lookalike_cos_max)
            )
            a, b = self.store.create_lookalike_pair(
                f"actor_twin_{i}a", f"actor_twin_{i}b", "actor", target_cos=cos_val
            )
            self.actors.extend([a, b])
            self.lookalike_pairs.append((a, b))

        remaining_actors = max(0, self.cfg.num_actors - len(self.actors))
        for i in range(remaining_actors):
            self.actors.append(self.store.create_entity(f"actor_{i}", "actor"))

        for i in range(self.cfg.num_locations):
            self.locations.append(self.store.create_entity(f"loc_{i}", "location"))

        for i in range(self.cfg.num_items):
            self.items.append(self.store.create_entity(f"item_{i}", "item"))

        for i in range(self.cfg.num_hazards):
            self.hazards.append(self.store.create_entity(f"hazard_{i}", "hazard"))

        for name in ("ctx_normal", "ctx_festival", "ctx_storm", "ctx_night", "ctx_market"):
            self.contexts.append(self.store.create_entity(name, "context"))

    def _noisy_vec(self, vec: np.ndarray, noise_std: float) -> np.ndarray:
        if noise_std <= 0.0:
            return vec.copy()
        noisy = vec + self.rng.normal(0.0, noise_std, size=vec.shape).astype(np.float32)
        norm = float(np.linalg.norm(noisy))
        return (noisy / max(norm, 1e-12)).astype(np.float32)

    def generate_2x2_benchmark(
        self,
        episode_id: int = 0,
        noise_std: Optional[float] = None,
    ) -> Tuple[List[Observation], List[QuerySpec]]:
        """Build the 2x2 Similarity-vs-Association benchmark:
          - Quadrant A: High perceptual similarity + Association present
          - Quadrant B: High perceptual similarity + Association ABSENT (look-alike decoy)
          - Quadrant C: Low perceptual similarity  + Association present (e.g. Actor -> Location)
          - Quadrant D: Low perceptual similarity  + Association ABSENT (unrelated pair)
        """
        n_std = self.cfg.obs_noise_std if noise_std is None else noise_std
        ctx = self.contexts[0].latent_vec
        observations: List[Observation] = []
        queries: List[QuerySpec] = []
        step = 0

        # Use look-alike pairs: twin_a is associated with a target; twin_b is NOT associated.
        for idx, (twin_a, twin_b) in enumerate(self.lookalike_pairs):
            loc = self.locations[idx % len(self.locations)]
            item = self.items[idx % len(self.items)]

            # Quadrant A (High Sim + Present): twin_a -> CO_OCCURS -> twin_b (high sim pair)
            # Also store twin_a -> LOCATED_IN -> loc (Quadrant C: Low Sim + Present)
            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=step,
                    event_type="FACT",
                    subject_vec=self._noisy_vec(twin_a.latent_vec, n_std),
                    target_vec=self._noisy_vec(twin_b.latent_vec, n_std),
                    context_vec=self._noisy_vec(ctx, self.cfg.context_noise_std),
                    subject_id=twin_a.entity_id,
                    target_id=twin_b.entity_id,
                    rel_hint=RelationType.CO_OCCURS,
                    world_reward=0.0,
                )
            )
            step += 1

            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=step,
                    event_type="FACT",
                    subject_vec=self._noisy_vec(twin_a.latent_vec, n_std),
                    target_vec=self._noisy_vec(loc.latent_vec, n_std),
                    context_vec=self._noisy_vec(ctx, self.cfg.context_noise_std),
                    subject_id=twin_a.entity_id,
                    target_id=loc.entity_id,
                    rel_hint=RelationType.LOCATED_IN,
                    world_reward=0.0,
                )
            )
            step += 1

            # Query A: twin_a CO_OCCURS -> expects twin_b
            queries.append(
                QuerySpec(
                    rel_id=RelationType.CO_OCCURS,
                    subject_id=twin_a.entity_id,
                    subject_vec=self._noisy_vec(twin_a.latent_vec, n_std),
                    context_vec=self._noisy_vec(ctx, self.cfg.context_noise_std),
                    expected_value_id=twin_b.entity_id,
                    quadrant="A",
                )
            )
            # Query B (Look-alike decoy): twin_b LOCATED_IN -> NO association stored!
            # PlainKNN will wrongly retrieve twin_a's location because cos(twin_a, twin_b) ~ 0.92.
            queries.append(
                QuerySpec(
                    rel_id=RelationType.LOCATED_IN,
                    subject_id=twin_b.entity_id,
                    subject_vec=self._noisy_vec(twin_b.latent_vec, n_std),
                    context_vec=self._noisy_vec(ctx, self.cfg.context_noise_std),
                    expected_value_id=UNRESOLVED_ID,
                    quadrant="B",
                )
            )
            # Query C (Low Sim + Present): twin_a LOCATED_IN -> expects loc
            queries.append(
                QuerySpec(
                    rel_id=RelationType.LOCATED_IN,
                    subject_id=twin_a.entity_id,
                    subject_vec=self._noisy_vec(twin_a.latent_vec, n_std),
                    context_vec=self._noisy_vec(ctx, self.cfg.context_noise_std),
                    expected_value_id=loc.entity_id,
                    quadrant="C",
                )
            )
            # Query D (Low Sim + Absent): item OWNS -> NO association stored
            queries.append(
                QuerySpec(
                    rel_id=RelationType.OWNS,
                    subject_id=item.entity_id,
                    subject_vec=self._noisy_vec(item.latent_vec, n_std),
                    context_vec=self._noisy_vec(ctx, self.cfg.context_noise_std),
                    expected_value_id=UNRESOLVED_ID,
                    quadrant="D",
                )
            )

        return observations, queries

    def generate_contextual_episode(
        self,
        episode_id: int = 1,
        num_distractors: int = 15,
    ) -> Tuple[List[Observation], List[QuerySpec]]:
        """Generate a multi-context episode with default rules, contextual exceptions,
        noise distractors, and delayed queries.
        """
        observations: List[Observation] = []
        queries: List[QuerySpec] = []
        step = 0

        ctx_normal = self.contexts[0]
        ctx_festival = self.contexts[1]
        default_loc_map: Dict[int, EntityRecord] = {}
        exception_loc_map: Dict[int, EntityRecord] = {}

        # Assign each actor a default location (ctx_normal) and a festival exception (ctx_festival)
        for idx, actor in enumerate(self.actors[:6]):
            loc_default = self.locations[idx % len(self.locations)]
            loc_exc = self.locations[(idx + 3) % len(self.locations)]
            default_loc_map[actor.entity_id] = loc_default
            exception_loc_map[actor.entity_id] = loc_exc

            # Default context observation
            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=step,
                    event_type="FACT",
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    target_vec=self._noisy_vec(loc_default.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_normal.latent_vec, self.cfg.context_noise_std),
                    subject_id=actor.entity_id,
                    target_id=loc_default.entity_id,
                    rel_hint=RelationType.LOCATED_IN,
                    world_reward=0.0,
                )
            )
            step += 1

            # Festival exception observation
            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=step,
                    event_type="MOVE",
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    target_vec=self._noisy_vec(loc_exc.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_festival.latent_vec, self.cfg.context_noise_std),
                    subject_id=actor.entity_id,
                    target_id=loc_exc.entity_id,
                    rel_hint=RelationType.LOCATED_IN,
                    world_reward=0.0,
                )
            )
            step += 1

        # Inject i.i.d. random noise distractors
        for _ in range(num_distractors):
            rand_s = self.rng.standard_normal(self.cfg.embed_dim).astype(np.float32)
            rand_s /= max(float(np.linalg.norm(rand_s)), 1e-12)
            rand_t = self.rng.standard_normal(self.cfg.embed_dim).astype(np.float32)
            rand_t /= max(float(np.linalg.norm(rand_t)), 1e-12)
            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=step,
                    event_type="NOISE",
                    subject_vec=rand_s,
                    target_vec=rand_t,
                    context_vec=self._noisy_vec(ctx_normal.latent_vec, 0.30),
                    subject_id=UNRESOLVED_ID,
                    target_id=UNRESOLVED_ID,
                    rel_hint=RelationType.CO_OCCURS,
                    world_reward=0.0,
                )
            )
            step += 1

        # Delayed queries testing both normal context and festival exception
        for actor in self.actors[:6]:
            queries.append(
                QuerySpec(
                    rel_id=RelationType.LOCATED_IN,
                    subject_id=actor.entity_id,
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_normal.latent_vec, self.cfg.context_noise_std),
                    expected_value_id=default_loc_map[actor.entity_id].entity_id,
                    quadrant="DEFAULT",
                )
            )
            queries.append(
                QuerySpec(
                    rel_id=RelationType.LOCATED_IN,
                    subject_id=actor.entity_id,
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_festival.latent_vec, self.cfg.context_noise_std),
                    expected_value_id=exception_loc_map[actor.entity_id].entity_id,
                    quadrant="EXCEPTION",
                )
            )

        return observations, queries
    def generate_hazard_episode(
        self,
        episode_id: int = 2,
        num_events: Optional[int] = None,
    ) -> Tuple[List[Observation], List[QuerySpec]]:
        """Action -> hazard -> consequence stream with delayed +/-1 queries.

        A hazard event carries world_reward=-1 (signed valence); a safe move
        carries world_reward=0. Delayed queries ask for the causal hazard under
        storm and for the actor's safe location under normal conditions.
        """
        n = len(self.actors) if num_events is None else min(num_events, len(self.actors))
        ctx_storm = self.contexts[2]
        ctx_normal = self.contexts[0]
        observations: List[Observation] = []
        queries: List[QuerySpec] = []
        step = 0
        for i in range(n):
            actor = self.actors[i]
            hazard = self.hazards[i % len(self.hazards)]
            loc = self.locations[i % len(self.locations)]
            safe = self.locations[(i + 2) % len(self.locations)]
            group = step

            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=group,
                    event_type="HAZARD",
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    target_vec=self._noisy_vec(hazard.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_storm.latent_vec, self.cfg.context_noise_std),
                    subject_id=actor.entity_id,
                    target_id=hazard.entity_id,
                    rel_hint=RelationType.CAUSES,
                    world_reward=-1.0,
                )
            )
            step += 1
            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=group,
                    event_type="FACT",
                    subject_vec=self._noisy_vec(hazard.latent_vec, self.cfg.obs_noise_std),
                    target_vec=self._noisy_vec(loc.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_storm.latent_vec, self.cfg.context_noise_std),
                    subject_id=hazard.entity_id,
                    target_id=loc.entity_id,
                    rel_hint=RelationType.LOCATED_IN,
                    world_reward=0.0,
                )
            )
            step += 1
            observations.append(
                Observation(
                    step_t=step,
                    episode_id=episode_id,
                    event_group_id=group + 1000,
                    event_type="MOVE",
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    target_vec=self._noisy_vec(safe.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_normal.latent_vec, self.cfg.context_noise_std),
                    subject_id=actor.entity_id,
                    target_id=safe.entity_id,
                    rel_hint=RelationType.LOCATED_IN,
                    world_reward=0.0,
                )
            )
            step += 1

            queries.append(
                QuerySpec(
                    rel_id=RelationType.CAUSES,
                    subject_id=actor.entity_id,
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_storm.latent_vec, self.cfg.context_noise_std),
                    expected_value_id=hazard.entity_id,
                    quadrant="CAUSAL",
                )
            )
            queries.append(
                QuerySpec(
                    rel_id=RelationType.LOCATED_IN,
                    subject_id=hazard.entity_id,
                    subject_vec=self._noisy_vec(hazard.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_storm.latent_vec, self.cfg.context_noise_std),
                    expected_value_id=loc.entity_id,
                    quadrant="HAZARD_LOC",
                )
            )
            queries.append(
                QuerySpec(
                    rel_id=RelationType.LOCATED_IN,
                    subject_id=actor.entity_id,
                    subject_vec=self._noisy_vec(actor.latent_vec, self.cfg.obs_noise_std),
                    context_vec=self._noisy_vec(ctx_normal.latent_vec, self.cfg.context_noise_std),
                    expected_value_id=safe.entity_id,
                    quadrant="SAFE_MOVE",
                )
            )
        return observations, queries

    def generate_unified_campaign(
        self,
        num_episodes: int = 10,
        *,
        seed: Optional[int] = None,
        distractor_events: int = 8,
    ) -> Tuple[List[Observation], List[QuerySpec]]:
        """Unified multi-episode Stage-A campaign for M5 integration tests.

        Combines default/exception location rules, valid MOVE transitions,
        same-context factual corrections, negative-valence hazards preceded by
        causal cues, neutral background distractors, look-alike decoys and
        held-out unseen-context queries.  The caller processes episodes in
        order and calls ``consolidator.sleep(epoch, up_to_episode=ep)`` between
        them; this method only emits the deterministic stream.

        Sets ``self.campaign_truth`` to the set of true association signatures
        and ``self.campaign_episode_last_step`` to per-episode final steps.
        """
        rng = np.random.default_rng(self.cfg.seed + 9000 if seed is None else seed)
        obs: List[Observation] = []
        queries: List[QuerySpec] = []
        truth: set = set()
        episode_last_step: Dict[int, int] = {}
        step = 0

        def noisy(vec: np.ndarray, sigma: float) -> np.ndarray:
            if sigma <= 0.0:
                return vec.copy()
            x = vec + rng.normal(0.0, sigma, size=vec.shape).astype(np.float32)
            return (x / max(float(np.linalg.norm(x)), 1e-12)).astype(np.float32)

        def emit(
            episode: int,
            event_type: str,
            subject: EntityRecord,
            target: Optional[EntityRecord],
            context: EntityRecord,
            rel: RelationType,
            reward: float,
            group: int,
            subject_id: Optional[int] = None,
            target_id: Optional[int] = None,
        ) -> None:
            nonlocal step
            obs.append(
                Observation(
                    step_t=step,
                    episode_id=episode,
                    event_group_id=group,
                    event_type=event_type,
                    subject_vec=noisy(subject.latent_vec, self.cfg.obs_noise_std),
                    target_vec=None if target is None else noisy(target.latent_vec, self.cfg.obs_noise_std),
                    context_vec=noisy(context.latent_vec, self.cfg.context_noise_std),
                    subject_id=subject.entity_id if subject_id is None else subject_id,
                    target_id=(target.entity_id if target is not None else UNRESOLVED_ID)
                    if target_id is None
                    else target_id,
                    rel_hint=rel,
                    world_reward=float(reward),
                )
            )
            step += 1

        default_actors = self.actors[:6]
        normal = self.contexts[0]
        festival = self.contexts[1]
        storm = self.contexts[2]
        transition_actors = self.actors[6:8]
        contradiction_actor = self.actors[8]
        hazard_actors = self.actors[9:11]
        decoy_actor = self.actors[-1]
        default_locations = {
            a.entity_id: self.locations[i % len(self.locations)]
            for i, a in enumerate(default_actors)
        }
        exception_locations = {
            a.entity_id: self.locations[(i + 3) % len(self.locations)]
            for i, a in enumerate(default_actors)
        }

        for episode in range(int(num_episodes)):
            local = 0

            def group() -> int:
                nonlocal local
                g = episode * 100_000 + local
                local += 1
                return g

            # Default and contextual exception rules.  The default rule is
            # observed under several situations so graduation can prove
            # context-invariance; the exception stays under one situation.
            default_contexts = (normal, self.contexts[3], self.contexts[4])
            for actor in default_actors:
                loc = default_locations[actor.entity_id]
                exc = exception_locations[actor.entity_id]
                for ctx in default_contexts:
                    emit(episode, "FACT", actor, loc, ctx, RelationType.LOCATED_IN, 0.0, group())
                emit(episode, "FACT", actor, exc, festival, RelationType.LOCATED_IN, 0.0, group())
                truth.add((int(RelationType.LOCATED_IN), actor.entity_id, loc.entity_id))
                truth.add((int(RelationType.LOCATED_IN), actor.entity_id, exc.entity_id))

            # Valid MOVE state transitions.
            for actor in transition_actors:
                old = self.locations[(actor.entity_id + 2) % len(self.locations)]
                new = self.locations[(actor.entity_id + 5) % len(self.locations)]
                emit(episode, "FACT", actor, old, normal, RelationType.LOCATED_IN, 0.0, group())
                emit(episode, "MOVE", actor, new, normal, RelationType.LOCATED_IN, 0.0, group())
                truth.add((int(RelationType.LOCATED_IN), actor.entity_id, new.entity_id))

            # Same-context factual correction (online contradiction resolution).
            old_c = self.locations[(contradiction_actor.entity_id + 1) % len(self.locations)]
            new_c = self.locations[(contradiction_actor.entity_id + 6) % len(self.locations)]
            emit(episode, "FACT", contradiction_actor, old_c, normal, RelationType.LOCATED_IN, 0.0, group())
            emit(episode, "FACT", contradiction_actor, new_c, normal, RelationType.LOCATED_IN, 0.0, group())
            truth.add((int(RelationType.LOCATED_IN), contradiction_actor.entity_id, new_c.entity_id))

            # Delayed hazard with a true causal cue and a safe goal.
            for hi, actor in enumerate(hazard_actors):
                hazard = self.hazards[hi % len(self.hazards)]
                cue = self.items[(hi + 2) % len(self.items)]
                safe = self.locations[(hi + 3) % len(self.locations)]
                goal = self.items[(hi + 5) % len(self.items)]
                emit(episode, "FACT", cue, hazard, storm, RelationType.ATTR, 0.0, group())
                # Cue is separated by 1-3 neutral steps from the hazard.
                for _ in range(1 + hi):
                    emit(
                        episode,
                        "NOISE",
                        actor,
                        hazard,
                        storm,
                        RelationType.CO_OCCURS,
                        0.0,
                        group(),
                        subject_id=UNRESOLVED_ID,
                        target_id=UNRESOLVED_ID,
                    )
                emit(episode, "HAZARD", actor, hazard, storm, RelationType.CAUSES, -1.0, group())
                emit(episode, "MOVE", actor, safe, normal, RelationType.LOCATED_IN, 0.0, group())
                emit(episode, "FACT", actor, goal, normal, RelationType.OWNS, 1.0, group())
                truth.add((int(RelationType.CAUSES), actor.entity_id, hazard.entity_id))
                truth.add((int(RelationType.LOCATED_IN), actor.entity_id, safe.entity_id))
                truth.add((int(RelationType.OWNS), actor.entity_id, goal.entity_id))

            # Neutral background distractors (populate b/d cells).
            for _ in range(int(distractor_events)):
                a = self.actors[int(rng.integers(0, len(self.actors)))]
                b = self.items[int(rng.integers(0, len(self.items)))]
                emit(episode, "NOISE", a, b, normal, RelationType.CO_OCCURS, 0.0, group())

            episode_last_step[episode] = step - 1
            last_t = step - 1

            # Delayed episode-end queries.
            q_start = len(queries)
            for actor in default_actors:
                queries.append(
                    QuerySpec(
                        RelationType.LOCATED_IN,
                        actor.entity_id,
                        noisy(actor.latent_vec, self.cfg.obs_noise_std),
                        noisy(normal.latent_vec, self.cfg.context_noise_std),
                        default_locations[actor.entity_id].entity_id,
                        "DEFAULT",
                    )
                )
                queries.append(
                    QuerySpec(
                        RelationType.LOCATED_IN,
                        actor.entity_id,
                        noisy(actor.latent_vec, self.cfg.obs_noise_std),
                        noisy(festival.latent_vec, self.cfg.context_noise_std),
                        exception_locations[actor.entity_id].entity_id,
                        "EXCEPTION",
                    )
                )
            for actor in transition_actors:
                new = self.locations[(actor.entity_id + 5) % len(self.locations)]
                queries.append(
                    QuerySpec(
                        RelationType.LOCATED_IN,
                        actor.entity_id,
                        noisy(actor.latent_vec, self.cfg.obs_noise_std),
                        noisy(normal.latent_vec, self.cfg.context_noise_std),
                        new.entity_id,
                        "TRANSITION",
                    )
                )
            new_c = self.locations[(contradiction_actor.entity_id + 6) % len(self.locations)]
            queries.append(
                QuerySpec(
                    RelationType.LOCATED_IN,
                    contradiction_actor.entity_id,
                    noisy(contradiction_actor.latent_vec, self.cfg.obs_noise_std),
                    noisy(normal.latent_vec, self.cfg.context_noise_std),
                    new_c.entity_id,
                    "CONTRADICTION",
                )
            )
            for hi, actor in enumerate(hazard_actors):
                hazard = self.hazards[hi % len(self.hazards)]
                queries.append(
                    QuerySpec(
                        RelationType.CAUSES,
                        actor.entity_id,
                        noisy(actor.latent_vec, self.cfg.obs_noise_std),
                        noisy(storm.latent_vec, self.cfg.context_noise_std),
                        hazard.entity_id,
                        "HAZARD_CAUSAL",
                    )
                )
            queries.append(
                QuerySpec(
                    RelationType.CAUSES,
                    decoy_actor.entity_id,
                    noisy(decoy_actor.latent_vec, self.cfg.obs_noise_std),
                    noisy(storm.latent_vec, self.cfg.context_noise_std),
                    UNRESOLVED_ID,
                    "DISTRACTOR",
                )
            )
            queries.append(
                QuerySpec(
                    RelationType.LOCATED_IN,
                    decoy_actor.entity_id,
                    noisy(decoy_actor.latent_vec, self.cfg.obs_noise_std),
                    noisy(normal.latent_vec, self.cfg.context_noise_std),
                    UNRESOLVED_ID,
                    "DECOY",
                )
            )

            # Post-sleep unseen-context queries for the default actors.
            unseen_ctx = rng.standard_normal(self.cfg.embed_dim).astype(np.float32)
            unseen_ctx /= max(float(np.linalg.norm(unseen_ctx)), 1e-12)
            for actor in default_actors:
                queries.append(
                    QuerySpec(
                        RelationType.LOCATED_IN,
                        actor.entity_id,
                        noisy(actor.latent_vec, self.cfg.obs_noise_std),
                        unseen_ctx,
                        default_locations[actor.entity_id].entity_id,
                        "UNSEEN",
                    )
                )
            for qi in range(q_start, len(queries)):
                queries[qi] = replace(
                    queries[qi], episode_id=int(episode), at_time=int(last_t)
                )

        self.campaign_truth = truth
        self.campaign_episode_last_step = episode_last_step
        return obs, queries
