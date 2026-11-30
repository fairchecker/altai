"""Milestone 1 acceptance tests for the KV arena and calibrated abstention."""

import numpy as np

from config import MemoryConfig, SimConfig
from src.context import ContextState, direct_context_state
from src.entity_store import EntityStore, UNRESOLVED_ID
from src.hdc_ops import random_unit_vectors
from src.index_backend import Handle
from src.kv_memory import (
    CalibrationSample,
    DecisionPolicy,
    KVMemory,
    risk_coverage_curve,
)
from src.relation_proposer import CandidateRelation, RelationProposer, RelationType
from src.world_sim import QuerySpec, WorldSimEnv


def _candidate(
    rel: RelationType,
    sid: int,
    vid: int,
    svec: np.ndarray,
    vvec: np.ndarray,
    *,
    step: int = 0,
    reward: float = 0.0,
) -> CandidateRelation:
    return CandidateRelation(
        step_t=step,
        episode_id=0,
        event_group_id=step,
        rel_id=rel,
        subject_id=sid,
        value_id=vid,
        subject_vec=np.asarray(svec, dtype=np.float32),
        value_vec=np.asarray(vvec, dtype=np.float32),
        is_multi_valued=(rel == RelationType.CO_OCCURS),
        world_reward=reward,
    )


def test_handle_generation_and_stale_reads() -> None:
    cfg = MemoryConfig(hdc_dim=256)
    mem = KVMemory(cfg, embed_dim=32, seed=0, max_slots_per_rel=2)
    rng = np.random.default_rng(0)
    s = random_unit_vectors(1, 32, 1)[0]
    v1, v2, v3 = random_unit_vectors(3, 32, 2)
    ctx = direct_context_state(np.where(rng.random(256) > 0.5, 1, -1).astype(np.int8))
    h1 = mem.write(_candidate(RelationType.OWNS, 1, 1, s, v1), ctx)
    h2 = mem.write(_candidate(RelationType.OWNS, 2, 2, s, v2), ctx)
    assert h1 is not None and h2 is not None
    assert mem.read(h1) is not None
    assert mem.invalidate(h1)
    assert mem.read(h1) is None
    h3 = mem.write(_candidate(RelationType.OWNS, 3, 3, s, v3), ctx)
    assert h3 is not None and h3.slot == h1.slot and h3.generation > h1.generation
    assert mem.read(h1) is None
    assert mem.read(h3) is not None


def test_arena_budget_matches_spec() -> None:
    cfg = MemoryConfig(hdc_dim=4096)
    mem = KVMemory(cfg, embed_dim=16, seed=0, max_slots_per_rel=100)
    rng = np.random.default_rng(0)
    s = random_unit_vectors(1, 16, 1)[0]
    v = random_unit_vectors(1, 16, 2)[0]
    ctx = direct_context_state(np.where(rng.random(4096) > 0.5, 1, -1).astype(np.int8))
    assert mem.write(_candidate(RelationType.OWNS, 1, 1, s, v), ctx) is not None
    per_slot = mem.stats()["bytes_per_slot"]
    # Spec: 4 packed vectors = 2048 B + <=160 B metadata = 2208 B/slot.
    assert 2048.0 <= per_slot <= 2208.0


def test_identity_gate_never_merges_lookalikes() -> None:
    cfg = MemoryConfig(hdc_dim=1024)
    mem = KVMemory(cfg, embed_dim=64, seed=3, max_slots_per_rel=100)
    store = EntityStore(embed_dim=64, seed=4)
    twin_a, twin_b = store.create_lookalike_pair("a", "b", "actor", target_cos=0.95)
    loc = store.create_entity("loc", "location")
    ctx = direct_context_state(mem.projection.project_bits(np.ones(64, dtype=np.float32)))
    mem.write(
        _candidate(
            RelationType.LOCATED_IN,
            twin_a.entity_id,
            loc.entity_id,
            twin_a.latent_vec,
            loc.latent_vec,
        ),
        ctx,
    )
    # Perceptually the twins are nearly identical, but twin_b has no record:
    # the answer must abstain rather than borrow twin_a's association.
    ans_b = mem.query(RelationType.LOCATED_IN, twin_b.entity_id, twin_b.latent_vec, ctx)
    assert ans_b.abstained and ans_b.value_id == UNRESOLVED_ID
    ans_a = mem.query(RelationType.LOCATED_IN, twin_a.entity_id, twin_a.latent_vec, ctx)
    assert not ans_a.abstained and ans_a.value_id == loc.entity_id


def test_2x2_benchmark_via_kv_memory() -> None:
    sim_cfg = SimConfig(seed=42)
    env = WorldSimEnv(sim_cfg)
    obs, queries = env.generate_2x2_benchmark(episode_id=0)
    mem = KVMemory(MemoryConfig(hdc_dim=1024), embed_dim=sim_cfg.embed_dim, seed=5)
    proposer = RelationProposer()
    prev = None
    for o in obs:
        ctx = direct_context_state(mem.projection.project_bits(o.context_vec))
        for cand in proposer.propose(o, prev, env.store):
            mem.write(cand, ctx)
        prev = o

    passed = {"A": 0, "B": 0, "C": 0, "D": 0}
    total = {"A": 0, "B": 0, "C": 0, "D": 0}
    for q in queries:
        ctx = direct_context_state(mem.projection.project_bits(q.context_vec))
        ans = mem.query(q.rel_id, q.subject_id, q.subject_vec, ctx)
        total[q.quadrant] += 1
        ok = (
            ans.abstained
            if q.expected_value_id == UNRESOLVED_ID
            else (not ans.abstained and ans.value_id == q.expected_value_id)
        )
        passed[q.quadrant] += int(ok)
    for q in ("A", "B", "C", "D"):
        assert passed[q] / total[q] >= 0.9, (q, passed[q], total[q])


def test_200_contexts_per_key() -> None:
    hdc_dim = 1024
    n_keys, n_contexts = 10, 200
    mem = KVMemory(MemoryConfig(hdc_dim=hdc_dim), embed_dim=32, seed=9, max_slots_per_rel=5000)
    svecs = random_unit_vectors(n_keys, 32, seed=10)
    vvecs = random_unit_vectors(n_contexts, 32, seed=11)
    cvecs = random_unit_vectors(n_contexts, 32, seed=12)
    contexts = [direct_context_state(mem.projection.project_bits(c)) for c in cvecs]
    handles = []
    for k in range(n_keys):
        for j in range(n_contexts):
            handles.append(
                mem.write(
                    _candidate(RelationType.LOCATED_IN, k + 1, j + 100, svecs[k], vvecs[j]),
                    contexts[j],
                )
            )
    assert all(h is not None for h in handles)
    correct = 0
    abstained = 0
    for k in range(n_keys):
        for j in range(n_contexts):
            ans = mem.query(RelationType.LOCATED_IN, k + 1, svecs[k], contexts[j])
            abstained += int(ans.abstained)
            correct += int((not ans.abstained) and ans.value_id == j + 100)
    assert correct / (n_keys * n_contexts) > 0.95
    assert abstained == 0


def test_exact_search_has_no_stage1_truncation() -> None:
    mem = KVMemory(MemoryConfig(hdc_dim=512), embed_dim=16, seed=0, max_slots_per_rel=600)
    svecs = random_unit_vectors(500, 16, seed=1)
    v = random_unit_vectors(1, 16, seed=2)[0]
    ctx = direct_context_state(mem.projection.project_bits(np.ones(16, dtype=np.float32)))
    for i, s in enumerate(svecs):
        mem.write(_candidate(RelationType.ATTR, i + 1, 1, s, v), ctx)
    part = mem.backend.partition(int(RelationType.ATTR))
    key = mem.projection.project(svecs[0])
    assert len(part.search(key, ctx.fast_packed(), ctx.slow_packed(), top_k=None)) == 500
    assert len(part.search(key, ctx.fast_packed(), ctx.slow_packed(), top_k=5)) == 5


def test_calibrated_policy_and_risk_coverage() -> None:
    rng = np.random.default_rng(21)
    n = 800
    X = np.zeros((n, 6), dtype=np.float64)
    X[:, 0] = rng.uniform(-0.2, 1.0, n)       # content
    X[:, 1] = rng.uniform(-0.2, 1.0, n)       # fast
    X[:, 2] = rng.uniform(-0.2, 1.0, n)       # slow
    X[:, 3] = rng.uniform(-0.2, 1.0, n)       # margin
    X[:, 4] = rng.uniform(0.0, 1.0, n)        # reliability
    X[:, 5] = rng.uniform(0.0, 3.0, n)        # log1p support
    logits = 1.2 * X[:, 0] + 0.8 * X[:, 2] + 1.0 * X[:, 3] - 2.4
    y = (rng.random(n) < 1.0 / (1.0 + np.exp(-logits))).astype(int)
    samples = [
        CalibrationSample(
            features=X[i],
            correct=int(y[i]),
            reward_if_answered=1.0 if y[i] else -1.0,
            true_value_id=1 if y[i] else 0,
        )
        for i in range(n)
    ]
    policy = DecisionPolicy()
    policy.fit(samples)
    probs = policy.calibrator.predict_proba(X)
    # Calibrator separates classes and is calibrated in the aggregate.
    assert probs[y == 1].mean() > probs[y == 0].mean()
    from src.kv_memory import _expected_calibration_error
    assert _expected_calibration_error(probs, y) < 0.10
    assert abs(probs.mean() - y.mean()) < 0.05
    assert 0.0 <= policy.tau_p <= 1.0
    curve = risk_coverage_curve(probs, y)
    assert curve[-1][0] == 1.0
    assert curve[-1][1] > curve[0][1]  # risk rises as coverage rises


def test_search_top_k_zero_returns_no_hits() -> None:
    mem = KVMemory(MemoryConfig(hdc_dim=512), embed_dim=16, seed=0, max_slots_per_rel=50)
    svec = random_unit_vectors(1, 16, seed=1)[0]
    vvec = random_unit_vectors(1, 16, seed=2)[0]
    ctx = direct_context_state(mem.projection.project_bits(np.ones(16, dtype=np.float32)))
    mem.write(_candidate(RelationType.ATTR, 1, 1, svec, vvec), ctx)
    part = mem.backend.partition(int(RelationType.ATTR))
    key = mem.projection.project(svec)
    assert part.search(key, ctx.fast_packed(), ctx.slow_packed(), top_k=0) == []


def test_calibration_samples_use_query_context() -> None:
    mem = KVMemory(MemoryConfig(hdc_dim=256), embed_dim=32, seed=40, max_slots_per_rel=100)
    svec = random_unit_vectors(1, 32, seed=41)[0]
    vvec = random_unit_vectors(1, 32, seed=42)[0]
    cvec = random_unit_vectors(1, 32, seed=43)[0]
    ctx = direct_context_state(mem.projection.project_bits(cvec))
    mem.write(_candidate(RelationType.LOCATED_IN, 1, 2, svec, vvec), ctx)
    q = QuerySpec(
        rel_id=RelationType.LOCATED_IN,
        subject_id=1,
        subject_vec=svec,
        context_vec=cvec,
        expected_value_id=2,
    )
    samples = mem.calibration_samples_for_queries([q])
    assert samples[0].features[0] > 0.5
    assert samples[0].correct == 1


def test_calibrated_multihop() -> None:
    mem = KVMemory(MemoryConfig(hdc_dim=1024), embed_dim=32, seed=30, max_slots_per_rel=100)
    svecs = random_unit_vectors(3, 32, seed=31)
    ctx = direct_context_state(mem.projection.project_bits(np.ones(32)))
    mem.write(_candidate(RelationType.LOCATED_IN, 1, 2, svecs[0], svecs[1]), ctx)
    mem.write(_candidate(RelationType.OWNS, 2, 3, svecs[1], svecs[2]), ctx)
    ans = mem.query_multihop(
        [(int(RelationType.LOCATED_IN), None), (int(RelationType.OWNS), None)],
        subject_id=1,
        subject_vec=svecs[0],
        context=ctx,
    )
    assert not ans.abstained
    assert ans.value_id == 3
    assert ans.path == [2, 3]
    assert 0.0 < ans.confidence <= 1.0
