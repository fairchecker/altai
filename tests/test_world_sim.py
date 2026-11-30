"""Milestone 0 acceptance tests: WorldSimEnv determinism, EntityStore invariants, and baselines."""

import numpy as np

from config import SimConfig
from src.baselines import (
    FIFOMemory,
    NoContextMemory,
    PlainKNNMemory,
    TripleBoundMemory,
    evaluate_queries,
)
from src.entity_store import EntityStore, UNRESOLVED_ID
from src.relation_proposer import RelationProposer
from src.world_sim import WorldSimEnv


def test_world_sim_determinism() -> None:
    cfg = SimConfig(seed=123)
    env1 = WorldSimEnv(cfg)
    env2 = WorldSimEnv(cfg)

    obs1, q1 = env1.generate_2x2_benchmark(episode_id=0)
    obs2, q2 = env2.generate_2x2_benchmark(episode_id=0)

    assert len(obs1) == len(obs2) and len(obs1) > 0
    assert len(q1) == len(q2) and len(q1) > 0
    for a, b in zip(obs1, obs2):
        assert a.step_t == b.step_t
        assert a.subject_id == b.subject_id
        assert a.target_id == b.target_id
        assert np.allclose(a.subject_vec, b.subject_vec)


def test_entity_store_never_resolves_by_similarity_alone() -> None:
    store = EntityStore(embed_dim=64, seed=7)
    twin_a, twin_b = store.create_lookalike_pair("cat_a", "cat_b", "actor", target_cos=0.95)

    # Perceptual candidate lookup finds both twins as high-similarity candidates
    cands = store.match_candidates(twin_b.latent_vec, top_k=2)
    assert cands[0][0] == twin_b.entity_id
    assert cands[1][0] == twin_a.entity_id
    assert cands[1][1] > 0.90

    # Strict identity resolution returns UNRESOLVED_ID when no explicit/confirmed ID is given
    assert store.resolve_identity(twin_b.latent_vec) == UNRESOLVED_ID
    assert store.resolve_identity(twin_b.latent_vec, explicit_id=twin_b.entity_id) == twin_b.entity_id


def test_relation_proposer_emits_typed_and_next_candidates() -> None:
    env = WorldSimEnv(SimConfig(seed=42))
    obs, _ = env.generate_2x2_benchmark(episode_id=0)
    proposer = RelationProposer()

    cands_0 = proposer.propose(obs[0], None, env.store)
    assert len(cands_0) == 1  # Only explicit relation on step 0

    cands_1 = proposer.propose(obs[1], obs[0], env.store)
    assert len(cands_1) == 2  # Explicit relation + temporal NEXT


def test_plain_knn_fails_quadrant_b_lookalikes() -> None:
    """Verify that PlainKNN suffers false positives on Quadrant B (high sim, no association)."""
    cfg = SimConfig(seed=42, obs_noise_std=0.08)
    env = WorldSimEnv(cfg)
    obs, queries = env.generate_2x2_benchmark(episode_id=0)

    knn = PlainKNNMemory()
    for o in obs:
        knn.ingest(o)

    metrics = evaluate_queries(knn, queries, cfg)
    # Quadrant B expects abstention; PlainKNN falsely fires on look-alike twin_a's location
    assert metrics["quad_B_pass_rate"] < 0.25
    assert metrics["quad_A_pass_rate"] > 0.80


def test_hazard_episode_has_signed_consequences_and_delayed_queries() -> None:
    cfg = SimConfig(seed=7)
    env = WorldSimEnv(cfg)
    obs, queries = env.generate_hazard_episode(episode_id=2, num_events=8)
    assert len(obs) == 24
    assert any(o.event_type == "HAZARD" and o.world_reward < 0.0 for o in obs)
    assert any(o.event_type == "MOVE" for o in obs)
    assert len(queries) == 24
    assert {q.quadrant for q in queries} == {"CAUSAL", "HAZARD_LOC", "SAFE_MOVE"}

    knn = PlainKNNMemory()
    for o in obs:
        knn.ingest(o)
    metrics = evaluate_queries(knn, queries, cfg)
    assert metrics["quad_CAUSAL_pass_rate"] > 0.8
    assert metrics["quad_SAFE_MOVE_pass_rate"] > 0.8


def test_all_four_baselines_run_on_contextual_episode() -> None:
    cfg = SimConfig(seed=42)
    env = WorldSimEnv(cfg)
    obs, queries = env.generate_contextual_episode(episode_id=1, num_distractors=15)

    baselines = {
        "PlainKNN": PlainKNNMemory(),
        "NoContext": NoContextMemory(),
        "TripleBound": TripleBoundMemory(embed_dim=cfg.embed_dim, hdc_dim=cfg.hdc_dim, seed=99),
        "FIFO": FIFOMemory(capacity=12),
    }

    results = {}
    for name, mem in baselines.items():
        for o in obs:
            mem.ingest(o)
        results[name] = evaluate_queries(mem, queries, cfg)

    # NoContext overwrites default with exception, so it cannot pass both DEFAULT and EXCEPTION
    assert results["NoContext"]["quad_DEFAULT_pass_rate"] < 0.50
    # TripleBound should outperform NoContext on contextual queries
    assert results["TripleBound"]["mean_reward"] > results["NoContext"]["mean_reward"]