"""Milestone 5 regression and integration tests for the v6 repairs."""

import numpy as np

from config import AbstentionConfig, MemoryConfig, SimConfig
from src.agent import Agent
from src.consolidation import Consolidator
from src.context import ContextTracker, ContextState, direct_context_state
from src.eligibility import EligibilityTracker
from src.entity_store import EntityStore, UNRESOLVED_ID
from src.hdc_ops import hamming_similarity, permute_bits, random_unit_vectors
from src.index_backend import INT64_MAX
from src.kv_memory import CalibrationSample, DecisionPolicy, KVMemory
from src.relation_proposer import CandidateRelation, RelationType
from src.world_sim import Observation, QuerySpec, WorldSimEnv


def _candidate(rel, sid, vid, svec, vvec, *, step=0, episode=0, reward=0.0):
    return CandidateRelation(
        step_t=step,
        episode_id=episode,
        event_group_id=step,
        rel_id=rel,
        subject_id=sid,
        value_id=vid,
        subject_vec=np.asarray(svec, dtype=np.float32),
        value_vec=np.asarray(vvec, dtype=np.float32),
        is_multi_valued=(rel == RelationType.CO_OCCURS),
        world_reward=reward,
    )


def _ctx(mem: KVMemory, cvec):
    return direct_context_state(mem.projection.project_bits(cvec))


def test_bug1_flag_penalty_and_effective_reliability():
    mem = KVMemory(MemoryConfig(hdc_dim=256), embed_dim=32, seed=1, max_slots_per_rel=100)
    mem.policy = DecisionPolicy(AbstentionConfig(min_similarity=0.0, min_margin=-1.0, min_reliability=0.0))
    s, v1, v2 = random_unit_vectors(3, 32, seed=2)
    c = random_unit_vectors(1, 32, seed=3)[0]
    c_other = c + 0.10 * np.random.default_rng(4).standard_normal(c.shape).astype(np.float32)
    c_other /= np.linalg.norm(c_other)
    h1 = mem.write(_candidate(RelationType.LOCATED_IN, 1, 2, s, v1, reward=1.0), _ctx(mem, c))
    h2 = mem.write(_candidate(RelationType.LOCATED_IN, 1, 3, s, v2, reward=1.0), _ctx(mem, c_other))
    assert h1 is not None and h2 is not None
    before = mem.query(RelationType.LOCATED_IN, 1, s, _ctx(mem, c))
    assert before.value_id == 2
    mem.flag([h1])
    after = mem.query(RelationType.LOCATED_IN, 1, s, _ctx(mem, c))
    assert after.value_id == 3
    assert mem.read(h1).flagged
    cons = Consolidator(mem)
    cons.sleep(1)
    r1 = mem.read(h1).reliability
    r2 = mem.read(h2).reliability
    assert r1 < r2  # flagged high-salience record lost tau_prot immunity


def test_bug4_expected_reward_thresholds_not_degenerate():
    rng = np.random.default_rng(0)
    n = 400
    X = np.zeros((n, 6), dtype=np.float64)
    X[:, 0] = rng.uniform(0.5, 1.0, n)
    X[:, 1] = rng.uniform(0.5, 1.0, n)
    X[:, 2] = rng.uniform(0.5, 1.0, n)
    X[:, 3] = rng.uniform(0.0, 0.6, n)
    X[:, 4] = rng.uniform(0.4, 1.0, n)
    X[:, 5] = rng.uniform(0.0, 2.0, n)
    y = (rng.random(n) < 0.8).astype(int)
    samples = [
        CalibrationSample(X[i], int(y[i]), 1.0 if y[i] else -1.0, 1 if y[i] else 0)
        for i in range(n)
    ]
    policy = DecisionPolicy()
    rep = policy.fit(samples)
    assert policy.tau_p < 0.95
    assert rep.mean_reward >= -0.25
    probs = policy.calibrator.predict_proba(X)
    answered = (probs > policy.tau_p) & (X[:, 3] > policy.tau_m) & (X[:, 4] > policy.tau_r)
    expected = float(np.sum(np.where(answered, np.where(y == 1, 1.0, -1.0), 0.0)) / n)
    assert abs(expected - rep.mean_reward) < 1e-9


def test_bug5_refresh_without_watermark_does_not_graduate_future_episodes():
    mem = KVMemory(MemoryConfig(hdc_dim=256), embed_dim=32, seed=4, max_slots_per_rel=50)
    s, v = random_unit_vectors(2, 32, seed=5)
    c = random_unit_vectors(1, 32, seed=6)[0]
    assert mem.write(_candidate(RelationType.LOCATED_IN, 1, 2, s, v, episode=5), _ctx(mem, c))
    cons = Consolidator(mem)
    rep = cons.refresh()
    assert not rep.applied and cons.facts == {}
    assert cons.last_consolidated_episode_id == -1


def test_bug6_query_context_is_fresher_and_multihop_cycle_abstains():
    rng = np.random.default_rng(7)
    tracker = ContextTracker(256, alpha_slow=0.5)
    tracker.reset(0)
    e = (rng.integers(0, 2, 256).astype(np.int8) * 2 - 1)
    c1 = (rng.integers(0, 2, 256).astype(np.int8) * 2 - 1)
    c2 = (rng.integers(0, 2, 256).astype(np.int8) * 2 - 1)
    tracker.observe(e, c1)
    state = tracker.state(query_context=c2)
    assert hamming_similarity(state.slow_packed(), direct_context_state(c2).slow_packed()) > hamming_similarity(
        state.slow_packed(), direct_context_state(c1).slow_packed()
    )

    mem = KVMemory(MemoryConfig(hdc_dim=256), embed_dim=32, seed=8, max_slots_per_rel=20)
    s1, s2 = random_unit_vectors(2, 32, seed=9)
    ctx = _ctx(mem, random_unit_vectors(1, 32, seed=10)[0])
    mem.write(_candidate(RelationType.LOCATED_IN, 1, 2, s1, s2), ctx)
    mem.write(_candidate(RelationType.OWNS, 2, 1, s2, s1), ctx)
    ans = mem.query_multihop([int(RelationType.LOCATED_IN), int(RelationType.OWNS)], 1, s1, ctx)
    assert ans.abstained and ans.cycle


def test_d1_relation_weights_and_ablation():
    mem = KVMemory(MemoryConfig(hdc_dim=256), embed_dim=16, seed=11, max_slots_per_rel=10)
    assert abs(mem.backend.partition(int(RelationType.NEXT)).lambda_fast - 0.80) < 1e-9
    assert abs(mem.backend.partition(int(RelationType.LOCATED_IN)).lambda_fast - 0.15) < 1e-9
    mem2 = KVMemory(
        MemoryConfig(hdc_dim=256, use_relation_weights=False),
        embed_dim=16,
        seed=12,
        max_slots_per_rel=10,
    )
    assert abs(mem2.backend.partition(int(RelationType.NEXT)).lambda_fast - 0.35) < 1e-9


def _agent_obs(store, actor, target, ctx, rel=RelationType.LOCATED_IN, reward=0.0, step=0, ep=0):
    return Observation(
        step_t=step,
        episode_id=ep,
        event_group_id=ep * 1000 + step,
        event_type="FACT",
        subject_vec=actor.latent_vec.copy(),
        target_vec=target.latent_vec.copy(),
        context_vec=ctx,
        subject_id=actor.entity_id,
        target_id=target.entity_id,
        rel_hint=rel,
        world_reward=reward,
    )


def test_bug3_working_memory_shadow_log_on_rejected_gate():
    store = EntityStore(embed_dim=16, seed=13)
    actor, target = store.create_entity("a", "actor"), store.create_entity("b", "item")
    ctx = np.ones(16, dtype=np.float32)
    logged = []
    agent = Agent(
        MemoryConfig(hdc_dim=256, enable_delayed_capture=False),
        embed_dim=16,
        seed=14,
        wm_capacity=8,
        gate=lambda feat: False,
        shadow_logger=logged.append,
    )
    agent.start_episode(0)
    agent.process_observation(_agent_obs(store, actor, target, ctx, reward=1.0), store)
    assert agent.ltm.stats()["active"] == 0
    assert len(agent.wm._records) == 1
    assert len(logged) == 1 and logged[0]["admitted"] is False


def test_bug3_eligibility_records_neutral_and_negative_salience():
    tracker = EligibilityTracker(min_trials=1)
    sig = (1, 1, 1)
    tracker.observe_group(0, [sig], salient=False)
    tracker.observe_group(1, [sig], salient=True)
    tracker.observe_group(2, [], salient=False)
    tracker.observe_group(3, [sig], success=True)  # legacy alias
    c = tracker.contingency(sig)
    assert (c.a, c.b, c.c, c.d) == (2, 1, 0, 1)


def test_bug3_online_contradiction_resolution():
    store = EntityStore(embed_dim=16, seed=15)
    actor = store.create_entity("actor", "actor")
    loc1, loc2 = store.create_entity("l1", "location"), store.create_entity("l2", "location")
    ctx = np.ones(16, dtype=np.float32)
    agent = Agent(MemoryConfig(hdc_dim=256), embed_dim=16, seed=16, wm_capacity=8)
    cons = Consolidator(agent.ltm)
    agent.attach_consolidator(cons)
    agent.start_episode(0)
    agent.process_observation(_agent_obs(store, actor, loc1, ctx, step=0), store)
    old_handles = agent.ltm.handles(int(RelationType.LOCATED_IN))
    assert old_handles
    agent.process_observation(_agent_obs(store, actor, loc2, ctx, step=1), store)
    assert any(agent.ltm.read(h) is None for h in old_handles)
    ans = agent.ltm.query(int(RelationType.LOCATED_IN), actor.entity_id, actor.latent_vec, _ctx(agent.ltm, ctx))
    assert not ans.abstained and ans.value_id == loc2.entity_id


def test_bug3_semantic_fallback_when_wm_disabled():
    agent = Agent(MemoryConfig(hdc_dim=256), embed_dim=32, seed=17, wm_capacity=4)
    cons = Consolidator(agent.ltm, grad_min_episodes=1, grad_max_ctx_sim=0.35, grad_min_support_share=0.5)
    agent.attach_consolidator(cons)
    s, v = random_unit_vectors(2, 32, seed=18)
    v_other = random_unit_vectors(1, 32, seed=29)[0]
    for i in range(3):
        c = random_unit_vectors(1, 32, seed=19 + i)[0]
        agent.ltm.write(_candidate(RelationType.LOCATED_IN, 1, 2, s, v, episode=0), _ctx(agent.ltm, c))
    for i in range(2):
        c = random_unit_vectors(1, 32, seed=25 + i)[0]
        agent.ltm.write(_candidate(RelationType.LOCATED_IN, 1, 3, s, v_other, episode=0), _ctx(agent.ltm, c))
    cons.consolidate(0)
    assert cons.facts
    agent.use_wm = False
    unseen = random_unit_vectors(1, 32, seed=30)[0]
    q = QuerySpec(RelationType.LOCATED_IN, 1, s, unseen, 2)
    ans = agent.answer_query(q)
    assert not ans.abstained and ans.source == "SEMANTIC" and ans.value_id == 2


def test_d2_delayed_wm_to_ltm_capture_on_salient_bridge():
    store = EntityStore(embed_dim=16, seed=31)
    actor = store.create_entity("a", "actor")
    v1, v2 = store.create_entity("v1", "item"), store.create_entity("v2", "item")
    ctx = np.ones(16, dtype=np.float32)
    agent = Agent(
        MemoryConfig(hdc_dim=256),
        embed_dim=16,
        seed=32,
        wm_capacity=8,
        gate=lambda feat: False,
    )
    agent.start_episode(0)
    agent.process_observation(_agent_obs(store, actor, v1, ctx, rel=RelationType.OWNS, step=0), store)
    assert agent.ltm.stats()["active"] == 0
    d = agent.process_observation(
        _agent_obs(store, actor, v2, ctx, rel=RelationType.OWNS, reward=1.0, step=1), store
    )
    assert d.delayed_captured >= 1
    assert agent.ltm.stats()["active"] >= 1
    assert agent.stats()["delayed_captures"] >= 1


def test_campaign_generator_contract():
    env = WorldSimEnv(SimConfig(seed=33))
    obs, queries = env.generate_unified_campaign(num_episodes=3)
    assert obs and queries
    assert env.campaign_truth
    assert any(o.event_type == "HAZARD" and o.world_reward < 0 for o in obs)
    assert any(q.quadrant == "HAZARD_CAUSAL" for q in queries)
    assert any(q.quadrant == "DISTRACTOR" for q in queries)
    assert all(q.episode_id >= 0 for q in queries)
    assert all(q.at_time is not None for q in queries)


def test_bug2_written_fast_context_is_pre_observation():
    store = EntityStore(embed_dim=16, seed=40)
    actor, target = store.create_entity("a", "actor"), store.create_entity("b", "item")
    ctx = np.ones(16, dtype=np.float32)
    agent = Agent(MemoryConfig(hdc_dim=256, enable_delayed_capture=False), embed_dim=16, seed=41)
    agent.start_episode(0)
    agent.process_observation(
        _agent_obs(store, actor, target, ctx, rel=RelationType.LOCATED_IN, step=0), store
    )
    handles = agent.ltm.handles(int(RelationType.LOCATED_IN))
    assert handles
    rec = agent.ltm.read(handles[0])
    h_ctx = agent.projection.project_bits(ctx)
    expected_pre = permute_bits(h_ctx, agent.tracker.rho)
    assert np.array_equal(rec.c_fast, ContextState(fast=expected_pre, slow=h_ctx).fast_packed())
    # The tracker has advanced, so the post-observation state must differ.
    assert not np.array_equal(rec.c_fast, agent.tracker.state().fast_packed())
