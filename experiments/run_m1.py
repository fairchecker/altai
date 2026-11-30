"""Milestone 1 experiments: SimHash calibration, 2x2, 200 contexts/key, drift,
generational safety, calibrated abstention / risk-coverage, arena budget.

Run: python -m experiments.run_m1
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence, Tuple

import numpy as np

from config import AbstentionConfig, MemoryConfig, SimConfig
from src.baselines import (
    FIFOMemory,
    NoContextMemory,
    PlainKNNMemory,
    TripleBoundMemory,
    evaluate_queries,
)
from src.context import ContextState, direct_context_state
from src.hdc_ops import SimHashProjection, random_unit_vectors
from src.index_backend import Handle
from src.kv_memory import (
    CalibrationSample,
    DecisionPolicy,
    KVMemory,
    _expected_calibration_error,
    risk_coverage_curve,
)
from src.relation_proposer import CandidateRelation, RelationProposer, RelationType
from src.world_sim import WorldSimEnv

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _bipolar(rng: np.random.Generator, dim: int) -> np.ndarray:
    return rng.integers(0, 2, size=dim, dtype=np.int8) * 2 - 1


def _candidate(
    rel: RelationType,
    sid: int,
    vid: int,
    svec: np.ndarray,
    vvec: np.ndarray,
    step: int = 0,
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
        world_reward=0.0,
    )


# ---------------------------------------------------------------------------
# 1. SimHash calibration
# ---------------------------------------------------------------------------
def simhash_report() -> Dict[str, float]:
    vecs = random_unit_vectors(4096, 128, seed=123)
    proj = SimHashProjection(embed_dim=128, hdc_dim=4096, seed=456)
    report = proj.calibrate(vecs, n_pairs=8192, seed=789)
    return {
        "bit_balance_rms": report.bit_balance_rms,
        "bit_balance_max_dev": report.bit_balance_max_dev,
        "mean_abs_cross_bit_corr": report.mean_abs_cross_bit_corr,
        "angular_mae": report.angular_mae,
        "n_pairs": report.n_pairs,
    }


# ---------------------------------------------------------------------------
# 2. 2x2 benchmark: KV memory vs baselines
# ---------------------------------------------------------------------------
def _kv_2x2(seed: int, hdc_dim: int) -> Dict[str, float]:
    sim_cfg = SimConfig(seed=seed)
    env = WorldSimEnv(sim_cfg)
    obs, queries = env.generate_2x2_benchmark(episode_id=0)
    mem = KVMemory(
        MemoryConfig(hdc_dim=hdc_dim),
        embed_dim=sim_cfg.embed_dim,
        seed=seed + 1000,
    )
    proposer = RelationProposer()
    prev = None
    for o in obs:
        ctx = direct_context_state(mem.projection.project_bits(o.context_vec))
        for cand in proposer.propose(o, prev, env.store):
            mem.write(cand, ctx)
        prev = o
    hits = 0
    quad_total: Dict[str, int] = {}
    quad_hits: Dict[str, int] = {}
    for q in queries:
        ctx = direct_context_state(mem.projection.project_bits(q.context_vec))
        ans = mem.query(q.rel_id, q.subject_id, q.subject_vec, ctx)
        ok = (
            ans.abstained
            if q.expected_value_id == -1
            else (not ans.abstained and ans.value_id == q.expected_value_id)
        )
        hits += int(ok)
        quad_total[q.quadrant] = quad_total.get(q.quadrant, 0) + 1
        quad_hits[q.quadrant] = quad_hits.get(q.quadrant, 0) + int(ok)
    out = {"pass_rate": hits / len(queries)}
    for qd in quad_total:
        out[f"quad_{qd}"] = quad_hits[qd] / quad_total[qd]
    return out


def bench_2x2(seeds: Sequence[int]) -> Dict[str, Dict[str, float]]:
    kv_rows = [_kv_2x2(s, 1024) for s in seeds]
    base_rows: Dict[str, List[Dict[str, float]]] = {}
    for seed in seeds:
        cfg = SimConfig(seed=seed)
        env = WorldSimEnv(cfg)
        obs, queries = env.generate_2x2_benchmark(0)
        mems = {
            "PlainKNN": PlainKNNMemory(),
            "NoContext": NoContextMemory(),
            "TripleBound": TripleBoundMemory(cfg.embed_dim, 1024, seed=99),
            "FIFO": FIFOMemory(capacity=12),
        }
        for name, mem in mems.items():
            for o in obs:
                mem.ingest(o)
            base_rows.setdefault(name, []).append(evaluate_queries(mem, queries, cfg))
    out: Dict[str, Dict[str, float]] = {
        "KVMemory": {k: mean(r.get(k, 0.0) for r in kv_rows) for k in kv_rows[0]}
    }
    for name, rows in base_rows.items():
        keys = ["mean_reward", "accuracy", "wrong_rate", "abstention_rate"]
        out[name] = {k: mean(r.get(k, 0.0) for r in rows) for k in keys}
        for qd in ("A", "B", "C", "D"):
            out[name][f"quad_{qd}"] = mean(r.get(f"quad_{qd}_pass_rate", 0.0) for r in rows)
    return out


# ---------------------------------------------------------------------------
# 3. 200 contexts per key: KV vs TripleBound
# ---------------------------------------------------------------------------
def _synthetic_contexts(
    n_keys: int,
    n_contexts: int,
    embed_dim: int,
    seed: int,
    n_seen_contexts: int | None = None,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    svecs = random_unit_vectors(n_keys, embed_dim, seed=seed + 1)
    vvecs = random_unit_vectors(n_contexts, embed_dim, seed=seed + 2)
    cvecs = random_unit_vectors(n_contexts, embed_dim, seed=seed + 3)
    seen = n_contexts if n_seen_contexts is None else n_seen_contexts
    return {
        "subjects": svecs,
        "values": vvecs,
        "contexts": cvecs,
        "seen_contexts": np.array([seen]),
    }


def _kv_context_bench(
    data: Dict[str, np.ndarray],
    hdc_dim: int,
    seed: int,
    n_seen_contexts: int,
) -> Tuple[KVMemory, List[ContextState]]:
    n_keys = data["subjects"].shape[0]
    mem = KVMemory(
        MemoryConfig(hdc_dim=hdc_dim),
        embed_dim=data["subjects"].shape[1],
        seed=seed,
        max_slots_per_rel=max(2048, n_keys * n_seen_contexts + 16),
    )
    states = [direct_context_state(mem.projection.project_bits(c)) for c in data["contexts"]]
    for k in range(n_keys):
        for j in range(n_seen_contexts):
            mem.write(
                _candidate(
                    RelationType.LOCATED_IN,
                    k + 1,
                    j + 100,
                    data["subjects"][k],
                    data["values"][j],
                ),
                states[j],
            )
    return mem, states


def _kv_eval_contexts(mem: KVMemory, states: List[ContextState], subjects, expected):
    correct = wrong = abstained = 0
    for k, j, exp in expected:
        ans = mem.query(RelationType.LOCATED_IN, k + 1, subjects[k], states[j])
        if ans.abstained:
            abstained += 1
        elif ans.value_id == exp:
            correct += 1
        else:
            wrong += 1
    n = max(1, len(expected))
    return {
        "accuracy": correct / n,
        "wrong_rate": wrong / n,
        "abstention_rate": abstained / n,
        "pass_rate": (correct + abstained) / n,
    }


def _triple_bound_context_bench(
    data: Dict[str, np.ndarray],
    hdc_dim: int,
    seed: int,
    n_seen_contexts: int,
):
    mem = TripleBoundMemory(
        embed_dim=data["subjects"].shape[1], hdc_dim=hdc_dim, seed=seed
    )
    n_keys = data["subjects"].shape[0]
    from src.world_sim import Observation, QuerySpec

    for k in range(n_keys):
        for j in range(n_seen_contexts):
            obs = Observation(
                step_t=0,
                episode_id=0,
                event_group_id=0,
                event_type="FACT",
                subject_vec=data["subjects"][k].astype(np.float32),
                target_vec=data["values"][j].astype(np.float32),
                context_vec=data["contexts"][j].astype(np.float32),
                subject_id=k + 1,
                target_id=j + 100,
                rel_hint=RelationType.LOCATED_IN,
                world_reward=0.0,
            )
            mem.ingest(obs)
    return mem


def _tb_eval(mem, data, n_seen_contexts, expected):
    from src.world_sim import QuerySpec

    correct = wrong = abstained = 0
    for k, j, exp in expected:
        q = QuerySpec(
            rel_id=RelationType.LOCATED_IN,
            subject_id=k + 1,
            subject_vec=data["subjects"][k].astype(np.float32),
            context_vec=data["contexts"][j].astype(np.float32),
            expected_value_id=exp,
        )
        ans = mem.query(q)
        if ans.abstained:
            abstained += 1
        elif ans.predicted_id == exp:
            correct += 1
        else:
            wrong += 1
    n = max(1, len(expected))
    return {
        "accuracy": correct / n,
        "wrong_rate": wrong / n,
        "abstention_rate": abstained / n,
        "pass_rate": (correct + abstained) / n,
    }


def bench_200_contexts(hdc_dim: int = 1024, n_keys: int = 5, n_contexts: int = 200):
    data = _synthetic_contexts(n_keys, n_contexts, 128, seed=200)
    expected = [
        (k, j, j + 100) for k in range(n_keys) for j in range(n_contexts)
    ]
    kv, states = _kv_context_bench(data, hdc_dim, seed=201, n_seen_contexts=n_contexts)
    kv_metrics = _kv_eval_contexts(kv, states, data["subjects"], expected)
    tb = _triple_bound_context_bench(data, hdc_dim, seed=202, n_seen_contexts=n_contexts)
    tb_metrics = _tb_eval(tb, data, n_contexts, expected)
    return {"KVMemory": kv_metrics, "TripleBound": tb_metrics}


# ---------------------------------------------------------------------------
# 4. Context-flip drift sweep + calibrated abstention
# ---------------------------------------------------------------------------
def _flip_queries(
    n_keys: int,
    seen_contexts: int,
    unseen_context_ids: Sequence[int],
    flip_rate: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(n_keys):
        for j in range(seen_contexts):
            if rng.random() < flip_rate:
                jj = int(rng.choice(unseen_context_ids))
                rows.append((k, jj, -1))
            else:
                rows.append((k, j, j + 100))
    return rows


def _build_train_policy(
    hdc_dim: int,
    flip_rate: float,
    seed: int,
) -> Tuple[DecisionPolicy, Dict[str, float]]:
    data = _synthetic_contexts(5, 20, 128, seed=seed, n_seen_contexts=15)
    mem, states = _kv_context_bench(data, hdc_dim, seed=seed + 1, n_seen_contexts=15)
    rows = _flip_queries(5, 15, [15, 16, 17, 18, 19], flip_rate, seed + 2)
    samples: List[CalibrationSample] = []
    for k, j, exp in rows:
        ans = mem.query(RelationType.LOCATED_IN, k + 1, data["subjects"][k], states[j])
        feats = ans.features if ans.features is not None else np.zeros(6)
        correct = int(not ans.abstained and ans.value_id == exp)
        samples.append(
            CalibrationSample(
                features=feats,
                correct=correct,
                reward_if_answered=1.0 if correct else -1.0,
                true_value_id=exp,
            )
        )
    policy = DecisionPolicy()
    report = policy.fit(samples)
    return policy, {
        "coverage": report.coverage,
        "risk": report.risk,
        "mean_reward": report.mean_reward,
        "ece": report.ece,
        "tau_p": report.tau_p,
        "tau_m": report.tau_m,
        "tau_r": report.tau_r,
    }


def bench_drift(hdc_dim: int = 1024) -> Dict[str, Dict[str, Dict[str, float]]]:
    policy, policy_report = _build_train_policy(hdc_dim, 0.45, seed=300)
    out: Dict[str, Dict[str, Dict[str, float]]] = {"policy": policy_report}
    for flip_rate in (0.0, 0.15, 0.30, 0.45, 0.60, 0.90):
        data = _synthetic_contexts(5, 20, 128, seed=310, n_seen_contexts=15)
        mem, states = _kv_context_bench(data, hdc_dim, seed=311, n_seen_contexts=15)
        rows = _flip_queries(5, 15, [15, 16, 17, 18, 19], flip_rate, 312)
        default_policy = DecisionPolicy(AbstentionConfig())
        mem.policy = default_policy
        default_m = _kv_eval_contexts(mem, states, data["subjects"], rows)
        mem.policy = policy
        calibrated_m = _kv_eval_contexts(mem, states, data["subjects"], rows)
        tb = _triple_bound_context_bench(data, hdc_dim, seed=313, n_seen_contexts=15)
        tb_m = _tb_eval(tb, data, 15, rows)
        out[f"flip_{flip_rate:.2f}"] = {
            "KV_default": default_m,
            "KV_calibrated": calibrated_m,
            "TripleBound": tb_m,
        }
    return out


# ---------------------------------------------------------------------------
# 5. Calibrated abstention on a held-out mixed episode
# ---------------------------------------------------------------------------
def bench_calibrated_abstention(hdc_dim: int = 1024) -> Dict[str, object]:
    policy, policy_report = _build_train_policy(hdc_dim, 0.30, seed=400)
    data = _synthetic_contexts(5, 20, 128, seed=410, n_seen_contexts=15)
    mem, states = _kv_context_bench(data, hdc_dim, seed=411, n_seen_contexts=15)
    rows = _flip_queries(5, 15, [15, 16, 17, 18, 19], 0.30, 412)
    probs: List[float] = []
    correct: List[int] = []
    rewards: List[float] = []
    for k, j, exp in rows:
        ans = mem.query(RelationType.LOCATED_IN, k + 1, data["subjects"][k], states[j])
        if ans.features is not None:
            probs.append(ans.confidence)
            correct.append(int(not ans.abstained and ans.value_id == exp))
            rewards.append(0.0 if ans.abstained else (1.0 if ans.value_id == exp else -1.0))
    default_m = _kv_eval_contexts(mem, states, data["subjects"], rows)
    mem.policy = policy
    calibrated_m = _kv_eval_contexts(mem, states, data["subjects"], rows)
    cal_probs = []
    cal_y = []
    for k, j, exp in rows:
        ans = mem.query(RelationType.LOCATED_IN, k + 1, data["subjects"][k], states[j])
        if ans.features is not None:
            cal_probs.append(ans.confidence)
            cal_y.append(int(not ans.abstained and ans.value_id == exp))
    return {
        "train_policy": policy_report,
        "default": default_m,
        "calibrated": calibrated_m,
        "ece": _expected_calibration_error(np.array(cal_probs), np.array(cal_y)),
        "risk_coverage": risk_coverage_curve(np.array(cal_probs), np.array(cal_y), n_points=10),
    }


# ---------------------------------------------------------------------------
# 6. Generational safety + arena budget
# ---------------------------------------------------------------------------
def bench_generational_safety() -> Dict[str, bool]:
    mem = KVMemory(
        MemoryConfig(hdc_dim=256), embed_dim=32, seed=500, max_slots_per_rel=2
    )
    rng = np.random.default_rng(500)
    s = random_unit_vectors(1, 32, 501)[0]
    v = random_unit_vectors(3, 32, 502)
    ctx = direct_context_state(_bipolar(rng, 256))
    h1 = mem.write(_candidate(RelationType.OWNS, 1, 1, s, v[0]), ctx)
    h2 = mem.write(_candidate(RelationType.OWNS, 2, 2, s, v[1]), ctx)
    assert h1 is not None and h2 is not None
    ok_initial = mem.read(h1) is not None and mem.read(h2) is not None
    ok_invalidate = mem.invalidate(h1) and mem.read(h1) is None
    h3 = mem.write(_candidate(RelationType.OWNS, 3, 3, s, v[2]), ctx)
    ok_reuse = (
        h3 is not None
        and h3.slot == h1.slot
        and h3.generation == h1.generation + 1
        and mem.read(h1) is None
        and mem.read(h3) is not None
    )
    return {
        "initial_reads": ok_initial,
        "invalidate_blocks_read": ok_invalidate,
        "slot_reuse_stales_old_handle": ok_reuse,
    }


def bench_arena() -> Dict[str, float]:
    cfg = MemoryConfig(hdc_dim=4096)
    mem = KVMemory(cfg, embed_dim=16, seed=600, max_slots_per_rel=1000)
    rng = np.random.default_rng(600)
    s = random_unit_vectors(1, 16, 601)[0]
    v = random_unit_vectors(1, 16, 602)[0]
    ctx = direct_context_state(_bipolar(rng, 4096))
    mem.write(_candidate(RelationType.OWNS, 1, 1, s, v), ctx)
    per_slot = mem.stats()["bytes_per_slot"]
    return {
        "bytes_per_slot": per_slot,
        "meets_2208_budget": float(per_slot <= 2208.0),
        "bytes_100k_slots": per_slot * 100_000,
        "bytes_120k_slots": per_slot * 120_000,
    }



# ---------------------------------------------------------------------------
# 7. Noisy 200-context sweep (falsification-table check)
# ---------------------------------------------------------------------------
def _noisy(v: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    if sigma <= 0.0:
        return np.asarray(v, dtype=np.float32)
    x = v + rng.normal(0.0, sigma, size=v.shape)
    return (x / np.linalg.norm(x)).astype(np.float32)


def bench_200_contexts_noisy(
    hdc_dim: int = 512, n_keys: int = 5, n_contexts: int = 200
) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    embed = 128
    for sigma in (0.0, 0.05, 0.08):
        rng = np.random.default_rng(900)
        subjects = random_unit_vectors(n_keys, embed, seed=901)
        values = random_unit_vectors(n_contexts, embed, seed=902)
        contexts = random_unit_vectors(n_contexts, embed, seed=903)
        mem = KVMemory(
            MemoryConfig(hdc_dim=hdc_dim),
            embed_dim=embed,
            seed=904,
            max_slots_per_rel=n_keys * n_contexts + 32,
        )
        tb = TripleBoundMemory(embed_dim=embed, hdc_dim=hdc_dim, seed=905)
        from src.world_sim import Observation, QuerySpec

        for k in range(n_keys):
            for j in range(n_contexts):
                sv = _noisy(subjects[k], sigma, rng)
                vv = _noisy(values[j], sigma, rng)
                cv = _noisy(contexts[j], sigma, rng)
                mem.write(
                    _candidate(RelationType.LOCATED_IN, k + 1, j + 100, sv, vv),
                    direct_context_state(mem.projection.project_bits(cv)),
                )
                tb.ingest(
                    Observation(
                        0, 0, 0, "FACT", sv, vv, cv, k + 1, j + 100,
                        RelationType.LOCATED_IN, 0.0,
                    )
                )
        kv_c = kv_w = kv_a = 0
        tb_c = tb_w = tb_a = 0
        for k in range(n_keys):
            for j in range(n_contexts):
                sv = _noisy(subjects[k], sigma, rng)
                cv = _noisy(contexts[j], sigma, rng)
                ans = mem.query(
                    RelationType.LOCATED_IN,
                    k + 1,
                    sv,
                    direct_context_state(mem.projection.project_bits(cv)),
                )
                if ans.abstained:
                    kv_a += 1
                elif ans.value_id == j + 100:
                    kv_c += 1
                else:
                    kv_w += 1
                tans = tb.query(
                    QuerySpec(
                        RelationType.LOCATED_IN,
                        k + 1,
                        sv,
                        cv,
                        j + 100,
                    )
                )
                if tans.abstained:
                    tb_a += 1
                elif tans.predicted_id == j + 100:
                    tb_c += 1
                else:
                    tb_w += 1
        n = max(1, n_keys * n_contexts)
        out[f"sigma_{sigma:.2f}"] = {
            "KV_accuracy": kv_c / n,
            "KV_wrong": kv_w / n,
            "KV_abstain": kv_a / n,
            "TB_accuracy": tb_c / n,
            "TB_wrong": tb_w / n,
            "TB_abstain": tb_a / n,
        }
    return out


# ---------------------------------------------------------------------------
# 8. Calibrated abstention on ambiguous context pairs
# ---------------------------------------------------------------------------
def _ambiguous_case(seed: int, hdc_dim: int = 256, sigma: float = 0.06):
    rng = np.random.default_rng(seed)
    nk, nctx = 10, 10
    subjects = random_unit_vectors(nk, 64, seed=seed + 1)
    values = random_unit_vectors(nk * 4, 64, seed=seed + 2)
    contexts = random_unit_vectors(nctx, 64, seed=seed + 3)
    mem = KVMemory(
        MemoryConfig(hdc_dim=hdc_dim),
        embed_dim=64,
        seed=seed + 4,
        max_slots_per_rel=2000,
    )
    queries = []
    for k in range(nk):
        for j in range(nctx):
            ambiguous = rng.random() < 0.5
            c1 = _noisy(contexts[j], sigma, rng)
            mem.write(
                _candidate(RelationType.LOCATED_IN, k + 1, k * 4, subjects[k], values[k * 4]),
                direct_context_state(mem.projection.project_bits(c1)),
            )
            expected = k * 4
            if ambiguous:
                c2 = _noisy(contexts[j], sigma, rng)
                mem.write(
                    _candidate(
                        RelationType.LOCATED_IN,
                        k + 1,
                        k * 4 + 1,
                        subjects[k],
                        values[k * 4 + 1],
                    ),
                    direct_context_state(mem.projection.project_bits(c2)),
                )
                expected = k * 4 if rng.random() < 0.5 else k * 4 + 1
            queries.append((k, expected, _noisy(contexts[j], sigma, rng)))
    return subjects, mem, queries


def _ambiguous_eval(subjects, mem, queries, policy):
    old = mem.policy
    mem.policy = policy
    correct = wrong = abstained = 0
    for k, expected, qc in queries:
        ans = mem.query(
            RelationType.LOCATED_IN,
            k + 1,
            subjects[k],
            direct_context_state(mem.projection.project_bits(qc)),
        )
        if ans.abstained:
            abstained += 1
        elif ans.value_id == expected:
            correct += 1
        else:
            wrong += 1
    mem.policy = old
    return correct, wrong, abstained


def bench_ambiguous_abstention(seeds: Sequence[int], hdc_dim: int = 256) -> Dict[str, float]:
    default_tot = [0, 0, 0]
    calibrated_tot = [0, 0, 0]
    ece_vals = []
    curve = None
    for seed in seeds:
        subjects, mem, queries = _ambiguous_case(seed, hdc_dim)
        samples = []
        for k, expected, qc in queries:
            ans = mem.query(
                RelationType.LOCATED_IN,
                k + 1,
                subjects[k],
                direct_context_state(mem.projection.project_bits(qc)),
            )
            feats = ans.features if ans.features is not None else np.zeros(6)
            correct = int(not ans.abstained and ans.value_id == expected)
            samples.append(
                CalibrationSample(
                    features=feats,
                    correct=correct,
                    reward_if_answered=1.0 if correct else -1.0,
                    true_value_id=expected,
                )
            )
        policy = DecisionPolicy()
        policy.fit(samples)
        test_subjects2, test_mem, test_queries = _ambiguous_case(seed + 100, hdc_dim)
        d = _ambiguous_eval(test_subjects2, test_mem, test_queries, DecisionPolicy(AbstentionConfig()))
        c = _ambiguous_eval(test_subjects2, test_mem, test_queries, policy)
        for i in range(3):
            default_tot[i] += d[i]
            calibrated_tot[i] += c[i]
        probs = []
        ys = []
        for k, expected, qc in test_queries:
            ans = test_mem.query(
                RelationType.LOCATED_IN,
                k + 1,
                test_subjects2[k],
                direct_context_state(test_mem.projection.project_bits(qc)),
            )
            if ans.features is not None:
                probs.append(policy.confidence(ans.features, ans.confidence))
                ys.append(int(not ans.abstained and ans.value_id == expected))
        ece_vals.append(_expected_calibration_error(np.array(probs), np.array(ys)))
        if curve is None:
            curve = risk_coverage_curve(np.array(probs), np.array(ys), n_points=10)
    n = max(1, sum(default_tot))
    return {
        "n": float(n),
        "default_correct": float(default_tot[0]),
        "default_wrong": float(default_tot[1]),
        "default_abstain": float(default_tot[2]),
        "calibrated_correct": float(calibrated_tot[0]),
        "calibrated_wrong": float(calibrated_tot[1]),
        "calibrated_abstain": float(calibrated_tot[2]),
        "wrong_reduction": float(
            (default_tot[1] - calibrated_tot[1]) / max(1, default_tot[1])
        ),
        "ece_mean": float(mean(ece_vals)),
        "risk_coverage_first": curve or [],
    }



# ---------------------------------------------------------------------------
# 9. c_fast ablation: order-sensitive queries with and without the fast channel
# ---------------------------------------------------------------------------
def bench_c_fast(seeds: Sequence[int]) -> Dict[str, float]:
    from src.agent import Agent
    from src.entity_store import EntityStore
    from src.context import ContextState
    from src.relation_proposer import RelationType as RT
    from src.world_sim import Observation as Obs

    full_correct = slow_correct = total = 0
    for seed in seeds:
        store = EntityStore(embed_dim=32, seed=seed)
        items = [store.create_entity(f"i{i}", "item") for i in range(6)]
        ctx = np.random.default_rng(seed + 1).standard_normal(32).astype(np.float32)
        ctx /= np.linalg.norm(ctx)

        def obs(ep, t, s_idx, tgt_idx):
            return Obs(
                t,
                ep,
                t,
                "FACT",
                items[s_idx].latent_vec.copy(),
                items[tgt_idx].latent_vec.copy(),
                ctx,
                items[s_idx].entity_id,
                items[tgt_idx].entity_id,
                RT.NEXT,
                1.0,
            )

        agent = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=seed + 2, wm_capacity=16)
        pairs = [((2, 3, 4), 1), ((5, 4, 2), 3), ((1, 2, 5), 4)]
        for ep, (prefix, val) in enumerate(pairs):
            agent.start_episode(ep)
            seq = list(prefix) + [0]
            for t in range(len(seq) - 1):
                agent.process_observation(obs(ep, t, seq[t], seq[t + 1]), store, learn=True)
            agent.process_observation(obs(ep, len(seq) - 1, 0, val), store, learn=True)

        for ep, (prefix, val) in enumerate(pairs):
            agent.start_episode(100 + ep)
            seq = list(prefix) + [0]
            for t in range(len(seq) - 1):
                agent.process_observation(obs(100 + ep, t, seq[t], seq[t + 1]), store, learn=False)
            agent.process_observation(obs(100 + ep, len(seq) - 1, 0, val), store, learn=False)
            state = agent._fast_state(agent.projection.project_bits(ctx))
            a = agent.ltm.query(RT.NEXT, items[0].entity_id, items[0].latent_vec, state)
            full_correct += int((not a.abstained) and a.value_id == items[val].entity_id)
            slow_state = ContextState(fast=np.zeros_like(state.fast), slow=state.slow)
            b = agent.ltm.query(RT.NEXT, items[0].entity_id, items[0].latent_vec, slow_state)
            slow_correct += int((not b.abstained) and b.value_id == items[val].entity_id)
            total += 1
    return {
        "full_fast_accuracy": full_correct / max(1, total),
        "slow_only_accuracy": slow_correct / max(1, total),
        "delta_pts": 100.0 * (full_correct - slow_correct) / max(1, total),
        "n_queries": float(total),
        "extra_bytes_per_slot": 512.0,
    }


def main() -> None:
    out = {
        "simhash": simhash_report(),
        "2x2": bench_2x2([42, 43, 44, 45, 46]),
        "200_contexts": bench_200_contexts(),
        "drift": bench_drift(),
        "calibrated_abstention": bench_calibrated_abstention(),
        "generational_safety": bench_generational_safety(),
        "arena": bench_arena(),
        "200_contexts_noise": bench_200_contexts_noisy(),
        "ambiguous_abstention": bench_ambiguous_abstention(seeds=[42, 43, 44, 45, 46]),
        "c_fast_ablation": bench_c_fast(seeds=list(range(10))),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m1_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
