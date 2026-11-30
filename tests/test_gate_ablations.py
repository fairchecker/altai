"""Milestone 4 acceptance tests for plasticity gates and statistics."""

import numpy as np

from config import MemoryConfig
from src.agent import Agent
from src.entity_store import EntityStore
from src.plasticity_gate import (
    FEATURE_NAMES,
    HeuristicGate,
    RateMatchedRandom,
    ReinforceGate,
    ShadowBuffer,
    ShadowMLPGate,
    bootstrap_ci,
    heuristic_score,
    macro_f1,
)
from src.relation_proposer import RelationType
from src.world_sim import Observation


def _features(**overrides) -> np.ndarray:
    f = {
        "confidence": 0.8,
        "margin": 0.4,
        "reliability": 0.8,
        "existing": 0.0,
        "abs_reward": 0.0,
        "signed_reward": 0.0,
        "delta_p": 0.0,
        "state_transition": 0.0,
        "multi_valued": 0.0,
    }
    f.update(overrides)
    return np.array([f[name] for name in FEATURE_NAMES], dtype=np.float64)


def test_heuristic_prefers_salient_and_contingent_writes() -> None:
    gate = HeuristicGate(threshold=0.55)
    assert gate(_features(abs_reward=1.0))
    assert gate(_features(delta_p=1.0))
    assert not gate(_features())


def test_rate_matched_random_respects_rate() -> None:
    gate = RateMatchedRandom(0.25, seed=0)
    hits = sum(gate(_features()) for _ in range(10000))
    assert abs(hits / 10000.0 - 0.25) < 0.02


def test_mlp_learns_separable_shadow_buffer_and_is_deterministic() -> None:
    rng = np.random.default_rng(0)
    n = 900
    X = rng.normal(size=(n, len(FEATURE_NAMES)))
    X[:, 6] = rng.uniform(0, 1, n)
    y = (X[:, 6] > 0.5).astype(int)
    noise = rng.random(n) < 0.03
    y[noise] = 1 - y[noise]
    buffer = ShadowBuffer()
    for row, label in zip(X, y):
        buffer.add(row, int(label))
    g1 = ShadowMLPGate(seed=1).fit(buffer, epochs=250)
    g2 = ShadowMLPGate(seed=1).fit(buffer, epochs=250)
    preds1 = np.array([g1.predict_proba(row) > 0.5 for row in X])
    preds2 = np.array([g2.predict_proba(row) > 0.5 for row in X])
    assert np.array_equal(preds1, preds2)
    assert float(np.mean(preds1 == y)) > 0.92
    top = g1.select_top_k(X, 50)
    assert len(top) == 50 and len(set(top.tolist())) == 50


def test_bootstrap_ci_and_macro_f1() -> None:
    mean, lo, hi = bootstrap_ci([0.3, 0.32, 0.28, 0.31, 0.29], n_boot=1000)
    assert 0.28 <= mean <= 0.32 and lo > 0.0 and hi < 0.4
    mean0, lo0, hi0 = bootstrap_ci([0.0] * 10)
    assert lo0 == 0.0 and hi0 == 0.0
    assert macro_f1([0, 1, 1], [0, 1, 1], [0, 1]) == 1.0
    assert macro_f1([0, 1], [1, 0], [0, 1]) == 0.0


def test_reinforce_gate_updates() -> None:
    gate = ReinforceGate(seed=3)
    f = _features(delta_p=1.0)
    before = gate.proba(f)
    for _ in range(20):
        gate.update(f, 1, reward=1.0, baseline=0.0)
    after = gate.proba(f)
    assert after >= before


def test_shadow_logger_captures_m_minus_t_features() -> None:
    cfg = MemoryConfig(hdc_dim=256)
    store = EntityStore(embed_dim=16, seed=0)
    items = [store.create_entity(f"i{i}", "item") for i in range(2)]
    ctx = np.ones(16, dtype=np.float32)
    logged = []
    agent = Agent(cfg, embed_dim=16, seed=1, wm_capacity=4, shadow_logger=logged.append)
    agent.start_episode(0)
    o = Observation(
        step_t=0,
        episode_id=0,
        event_group_id=0,
        event_type="FACT",
        subject_vec=items[0].latent_vec.copy(),
        target_vec=items[1].latent_vec.copy(),
        context_vec=ctx,
        subject_id=items[0].entity_id,
        target_id=items[1].entity_id,
        rel_hint=RelationType.NEXT,
        world_reward=1.0,
    )
    agent.process_observation(o, store)
    assert len(logged) == 1
    # existing (feature 3) must reflect M_-t, not the write just performed.
    assert logged[0]["features"][3] == 0.0
    assert logged[0]["features"][0] == 0.0


def test_agent_respects_write_gate() -> None:
    cfg = MemoryConfig(hdc_dim=256, enable_delayed_capture=False)
    store = EntityStore(embed_dim=16, seed=0)
    items = [store.create_entity(f"i{i}", "item") for i in range(4)]
    ctx = np.ones(16, dtype=np.float32)

    def obs(t, cur, nxt, reward):
        return Observation(
            step_t=t,
            episode_id=0,
            event_group_id=t,
            event_type="FACT",
            subject_vec=cur.latent_vec.copy(),
            target_vec=nxt.latent_vec.copy(),
            context_vec=ctx,
            subject_id=cur.entity_id,
            target_id=nxt.entity_id,
            rel_hint=RelationType.NEXT,
            world_reward=reward,
        )

    agent = Agent(cfg, embed_dim=16, seed=1, wm_capacity=8)
    agent.gate = lambda f: f[4] > 0.5  # only reward-salient writes
    agent.start_episode(0)
    agent.process_observation(obs(0, items[0], items[1], 1.0), store)
    agent.process_observation(obs(1, items[1], items[2], 0.0), store)
    assert agent.ltm.stats()["active"] >= 1
    active_after_positive = agent.ltm.stats()["active"]

    agent.gate = lambda f: False
    agent.process_observation(obs(2, items[2], items[3], 1.0), store)
    assert agent.ltm.stats()["active"] == active_after_positive
