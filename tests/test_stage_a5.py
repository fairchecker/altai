"""Stage A.5 integration tests: resolver wiring and surprise-gated agent context."""

import numpy as np

from config import MemoryConfig, SimConfig
from src.agent import Agent
from src.context import direct_context_state
from src.entity_store import EntityStore
from src.hdc_ops import random_unit_vectors
from src.relation_proposer import CandidateRelation, RelationType
from src.world_sim import Observation, WorldSimEnv


def test_masked_observation_resolved_and_written_by_agent():
    store = EntityStore(embed_dim=64, seed=1)
    a, b = store.create_lookalike_pair("a", "b", "actor", target_cos=0.93)
    loc = store.create_entity("loc", "location")
    agent = Agent(MemoryConfig(hdc_dim=512), embed_dim=64, seed=2, enable_associative_resolution=True)
    cvec = random_unit_vectors(1, 64, seed=3)[0]
    ctx = direct_context_state(agent.projection.project_bits(cvec))
    agent.ltm.write(
        CandidateRelation(0, 0, 0, RelationType.LOCATED_IN, a.entity_id, loc.entity_id, a.latent_vec, loc.latent_vec, False, 0.0, False),
        ctx,
    )
    mid = 0.5 * (a.latent_vec + b.latent_vec)
    mid /= np.linalg.norm(mid)
    obs = Observation(
        step_t=0,
        episode_id=0,
        event_group_id=0,
        event_type="FACT",
        subject_vec=mid.astype(np.float32),
        target_vec=loc.latent_vec.copy(),
        context_vec=cvec,
        subject_id=-1,
        target_id=loc.entity_id,
        rel_hint=RelationType.LOCATED_IN,
        world_reward=0.0,
    )
    agent.start_episode(0)
    agent.process_observation(obs, store)
    assert agent.ltm.stats()["active"] >= 2
    subjects = [agent.ltm.read(h).subject_id for h in agent.ltm.handles()]
    assert a.entity_id in subjects


def test_surprise_gated_agent_matches_contextual_episode():
    cfg = SimConfig(seed=42)
    env = WorldSimEnv(cfg)
    obs, queries = env.generate_contextual_episode(1, 15)
    agent = Agent(
        MemoryConfig(hdc_dim=512),
        embed_dim=cfg.embed_dim,
        seed=5,
        use_surprise_gated_context=True,
    )
    agent.start_episode(1, reset_wm=True)
    for o in obs:
        agent.process_observation(o, env.store)
    correct = 0
    for q in queries:
        ans = agent.answer_query(q)
        correct += int((not ans.abstained) and ans.value_id == q.expected_value_id)
    assert correct >= 11


def test_surprise_tracker_resets_on_scene_cut_and_preview_is_pure():
    rng = np.random.default_rng(6)
    dim = 512
    tracker = Agent(
        MemoryConfig(hdc_dim=dim), embed_dim=32, seed=7, use_surprise_gated_context=True
    ).tracker
    tracker.reset(0)
    a = rng.integers(0, 2, dim, dtype=np.int8) * 2 - 1
    b = rng.integers(0, 2, dim, dtype=np.int8) * 2 - 1
    for _ in range(4):
        tracker.observe(rng.integers(0, 2, dim, dtype=np.int8) * 2 - 1, a)
    before = tracker._g.copy()
    tracker.state(query_context=b)
    assert np.array_equal(before, tracker._g)
    assert tracker.scene_cut(b)
