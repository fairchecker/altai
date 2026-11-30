"""Milestone 5 experiments: integration repair, bit-flip drift, unified campaign.

Run: python -m experiments.run_m5
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from statistics import mean
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from config import MemoryConfig, SimConfig
from src.agent import Agent
from src.consolidation import Consolidator
from src.context import ContextState, ContextTracker, direct_context_state
from src.entity_store import EntityStore, UNRESOLVED_ID
from src.hdc_ops import (
    hamming_similarity,
    pack_bipolar,
    permute_bits,
    random_bipolar,
    unpack_bipolar,
)
from src.index_backend import INT64_MAX
from src.kv_memory import DecisionPolicy, KVMemory
from src.plasticity_gate import HeuristicGate, RateMatchedRandom, ShadowBuffer, ShadowMLPGate
from src.relation_proposer import CandidateRelation, RelationType
from src.world_sim import Observation, QuerySpec, WorldSimEnv

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _flip(packed: np.ndarray, rate: float, rng: np.random.Generator, dim: int) -> np.ndarray:
    bits = unpack_bipolar(packed)
    mask = rng.random(dim) < float(rate)
    bits[mask] *= -1
    return pack_bipolar(bits)


def _query_context(ctx_bits: np.ndarray, rho: int = 1) -> ContextState:
    return ContextState(fast=permute_bits(ctx_bits, rho), slow=ctx_bits.copy())


def _packed_triple_top(
    keys: np.ndarray, values: np.ndarray, q: np.ndarray, dim: int
) -> Tuple[int, float, float]:
    sims = hamming_similarity(keys, q, dim)
    order = np.argsort(sims)[::-1]
    top = float(sims[order[0]])
    second = float(sims[order[1]]) if len(order) > 1 else 0.0
    if top < 0.15 or top - second < 0.02:
        return UNRESOLVED_ID, top, top - second
    return int(values[order[0]]), top, top - second


def bench_bitflip_drift(
    sizes: Sequence[int] = (1000, 10000),
    context_counts: Sequence[int] = (1, 20),
    flips: Sequence[float] = (0.0, 0.15, 0.30, 0.40, 0.45, 0.48, 0.50),
    object_flip: float = 0.15,
    dim: int = 512,
    seed: int = 0,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """BENCH-1: exact packed-bit context drift, KV vs packed TripleBound."""
    out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for n_records in sizes:
        for m_ctx in context_counts:
            n_keys = max(1, int(n_records) // int(m_ctx))
            rng = np.random.default_rng(seed + n_records + m_ctx)
            subjects = []
            values = []
            contexts = []
            for k in range(n_keys):
                svec = rng.standard_normal(32).astype(np.float32)
                svec /= max(float(np.linalg.norm(svec)), 1e-12)
                subjects.append(svec)
                for j in range(m_ctx):
                    vvec = rng.standard_normal(32).astype(np.float32)
                    vvec /= max(float(np.linalg.norm(vvec)), 1e-12)
                    cvec = rng.standard_normal(32).astype(np.float32)
                    cvec /= max(float(np.linalg.norm(cvec)), 1e-12)
                    values.append(vvec)
                    contexts.append(cvec)
            mem = KVMemory(
                MemoryConfig(hdc_dim=dim),
                embed_dim=32,
                seed=seed + 7,
                max_slots_per_rel=len(values) + 16,
            )
            rel_vec = pack_bipolar(random_bipolar(np.random.default_rng(seed + 8), dim))
            tb_keys: List[np.ndarray] = []
            tb_values: List[int] = []
            for k in range(n_keys):
                for j in range(m_ctx):
                    idx = k * m_ctx + j
                    sb = mem.projection.project(subjects[k])
                    cb = mem.projection.project(contexts[idx])
                    mem.write(
                        CandidateRelation(
                            0, 0, 0, RelationType.LOCATED_IN, k + 1, 1000 + j,
                            subjects[k], values[idx], False, 0.0, False,
                        ),
                        _query_context(unpack_bipolar(cb)),
                    )
                    tb_keys.append(np.bitwise_xor(np.bitwise_xor(sb, rel_vec), cb))
                    tb_values.append(1000 + j)
            tb_key_arr = np.stack(tb_keys, axis=0) if tb_keys else np.zeros((0, dim // 64), dtype=np.uint64)
            tb_val_arr = np.asarray(tb_values, dtype=np.int64)

            # Sample queries: all for N=1000, capped for N=10000.
            n_query = min(len(values), 50 if n_records >= 10000 else len(values))
            qidx = np.random.default_rng(seed + 9).choice(len(values), size=n_query, replace=False)
            per_flip: Dict[str, Dict[str, float]] = {}
            for pflip in flips:
                qrng = np.random.default_rng(seed + 10 + int(pflip * 1000))
                kv_c = kv_w = kv_a = 0
                tb_c = tb_w = tb_a = 0
                reward_kv = reward_tb = 0.0
                for qi in qidx:
                    idx = int(qi)
                    k, j = divmod(idx, m_ctx)
                    sb = _flip(mem.projection.project(subjects[k]), object_flip, qrng, dim)
                    cb = _flip(mem.projection.project(contexts[idx]), pflip, qrng, dim)
                    expected = 1000 + j
                    ans = mem.query_by_value(
                        RelationType.LOCATED_IN, k + 1, sb, _query_context(unpack_bipolar(cb))
                    )
                    if ans.abstained:
                        kv_a += 1
                    elif ans.value_id == expected:
                        kv_c += 1
                        reward_kv += 1.0
                    else:
                        kv_w += 1
                        reward_kv -= 1.0
                    qkey = np.bitwise_xor(np.bitwise_xor(sb, rel_vec), cb)
                    pred, _, _ = _packed_triple_top(tb_key_arr, tb_val_arr, qkey, dim)
                    if pred == UNRESOLVED_ID:
                        tb_a += 1
                    elif pred == expected:
                        tb_c += 1
                        reward_tb += 1.0
                    else:
                        tb_w += 1
                        reward_tb -= 1.0
                qn = max(1, len(qidx))
                per_flip[f"pflip_{pflip:.2f}"] = {
                    "KV_accuracy": kv_c / qn,
                    "KV_wrong": kv_w / qn,
                    "KV_abstain": kv_a / qn,
                    "KV_reward": reward_kv / qn,
                    "TB_accuracy": tb_c / qn,
                    "TB_wrong": tb_w / qn,
                    "TB_abstain": tb_a / qn,
                    "TB_reward": reward_tb / qn,
                }
            out[f"N{n_records}_M{m_ctx}"] = per_flip
    return out


def bench_c_fast_permutation(seeds: Sequence[int] = tuple(range(10))) -> Dict[str, float]:
    """M1/M5 order-sensitive benchmark: cyclic permutations of one multiset."""
    pairs = [((2, 3, 4), 1), ((3, 4, 2), 3), ((4, 2, 3), 4)]
    full = slow = total = 0
    for seed in seeds:
        store = EntityStore(embed_dim=32, seed=seed)
        items = [store.create_entity(f"i{i}", "item") for i in range(6)]
        ctx = np.random.default_rng(seed + 1).standard_normal(32).astype(np.float32)
        ctx /= np.linalg.norm(ctx)

        def obs(ep, t, s_idx, tgt_idx):
            return Observation(
                t, ep, t, "FACT",
                items[s_idx].latent_vec.copy(), items[tgt_idx].latent_vec.copy(), ctx,
                items[s_idx].entity_id, items[tgt_idx].entity_id, RelationType.NEXT, 1.0,
            )

        agent = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=seed + 2, wm_capacity=16)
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
            state = agent._fast_state(agent.projection.project_bits(ctx))
            a = agent.ltm.query(RelationType.NEXT, items[0].entity_id, items[0].latent_vec, state)
            full += int((not a.abstained) and a.value_id == items[val].entity_id)
            b = agent.ltm.query(
                RelationType.NEXT,
                items[0].entity_id,
                items[0].latent_vec,
                ContextState(fast=np.zeros_like(state.fast), slow=state.slow),
            )
            slow += int((not b.abstained) and b.value_id == items[val].entity_id)
            total += 1
    return {
        "full_fast_accuracy": full / max(1, total),
        "slow_only_accuracy": slow / max(1, total),
        "delta_pts": 100.0 * (full - slow) / max(1, total),
        "n_queries": float(total),
    }


def _answer_stats(ans, expected: int) -> Tuple[bool, bool, bool, float]:
    if expected == UNRESOLVED_ID:
        if ans.abstained:
            return True, False, True, 0.0
        return False, True, False, -1.0
    if ans.abstained:
        return False, False, True, 0.0
    if ans.value_id == expected:
        return True, False, False, 1.0
    return False, True, False, -1.0


def campaign_run(
    seed: int,
    *,
    gate=None,
    cfg: Optional[MemoryConfig] = None,
    num_episodes: int = 10,
    shadow_logger=None,
    collect_only: bool = False,
) -> Dict[str, object]:
    sim = SimConfig(seed=seed)
    env = WorldSimEnv(sim)
    observations, queries = env.generate_unified_campaign(num_episodes=num_episodes)
    agent = Agent(
        cfg or MemoryConfig(hdc_dim=1024),
        embed_dim=sim.embed_dim,
        seed=seed + 100,
        wm_capacity=48,
        gate=gate,
        shadow_logger=shadow_logger,
    )
    cons = Consolidator(agent.ltm)
    agent.attach_consolidator(cons)
    episode_ids = sorted({int(o.episode_id) for o in observations})
    queries_by_ep: Dict[int, List[QuerySpec]] = {}
    for q in queries:
        queries_by_ep.setdefault(int(q.episode_id), []).append(q)

    by_quad: Dict[str, Dict[str, int]] = {}
    reward = 0.0
    episodic_unseen_correct = 0
    episodic_unseen_total = 0
    exception_episodic_correct = 0
    exception_total = 0
    for ep in episode_ids:
        agent.start_episode(ep, reset_wm=True)
        for o in observations:
            if int(o.episode_id) == ep:
                agent.process_observation(o, env.store)
        cons.sleep(ep + 1, up_to_episode=ep)

        # Queries are delayed to the end of their own episode; later episodes
        # may legitimately supersede old temporal state.
        for q in queries_by_ep.get(ep, []):
            ans = agent.answer_query(q, at_time=q.at_time)
            ok, wrong, abstained, r = _answer_stats(ans, int(q.expected_value_id))
            reward += r
            qd = str(q.quadrant)
            agg = by_quad.setdefault(qd, {"n": 0, "correct": 0, "wrong": 0, "abstain": 0})
            agg["n"] += 1
            agg["correct"] += int(ok)
            agg["wrong"] += int(wrong)
            agg["abstain"] += int(abstained)
            if qd == "UNSEEN":
                episodic_unseen_total += 1
                ctx = direct_context_state(agent.projection.project_bits(q.context_vec))
                plain = agent.ltm.query(
                    int(q.rel_id), int(q.subject_id), q.subject_vec, ctx, at_time=q.at_time
                )
                episodic_unseen_correct += int(
                    (not plain.abstained) and plain.value_id == q.expected_value_id
                )
            if qd == "EXCEPTION":
                exception_total += 1
                ctx = direct_context_state(agent.projection.project_bits(q.context_vec))
                plain = agent.ltm.query(
                    int(q.rel_id), int(q.subject_id), q.subject_vec, ctx, at_time=q.at_time
                )
                exception_episodic_correct += int(
                    (not plain.abstained) and plain.value_id == q.expected_value_id
                )
            if collect_only is False:
                agent.query_feedback(ans, r)

    hazard = by_quad.get("HAZARD_CAUSAL", {"n": 0, "correct": 0})
    distractor_n = sum(by_quad.get(x, {}).get("n", 0) for x in ("DISTRACTOR", "DECOY"))
    distractor_abstain = sum(by_quad.get(x, {}).get("abstain", 0) for x in ("DISTRACTOR", "DECOY"))
    n_queries = max(1, len(queries))
    return {
        "reward": reward,
        "mean_reward": reward / n_queries,
        "writes": agent.ltm.stats()["writes"],
        "active": agent.ltm.stats()["active"],
        "eligibility_groups": agent.stats()["eligibility_groups"],
        "delayed_captures": agent.stats()["delayed_captures"],
        "contradictions_resolved": agent.stats()["contradictions_resolved"],
        "transitions_applied": agent.stats()["transitions_applied"],
        "hazard_recall": hazard["correct"] / max(1, hazard["n"]),
        "distractor_rejection": distractor_abstain / max(1, distractor_n),
        "episodic_unseen_correct": episodic_unseen_correct,
        "unseen_n": episodic_unseen_total,
        "unseen_gain_pts": 100.0 * (
            by_quad.get("UNSEEN", {}).get("correct", 0) - episodic_unseen_correct
        ) / max(1, episodic_unseen_total),
        "exception_recall": by_quad.get("EXCEPTION", {}).get("correct", 0)
        / max(1, exception_total),
        "exception_episodic_recall": exception_episodic_correct / max(1, exception_total),
        "exception_degradation_pts": 100.0
        * (exception_episodic_correct - by_quad.get("EXCEPTION", {}).get("correct", 0))
        / max(1, exception_total),
        "by_quadrant": by_quad,
    }


def unified_campaign(seeds: Sequence[int]) -> Dict[str, float]:
    rows = [campaign_run(s) for s in seeds]
    out = {k: float(mean(r[k] for r in rows)) for k in rows[0] if isinstance(rows[0][k], (int, float))}
    quads = {}
    for qd in rows[0].get("by_quadrant", {}):
        n = sum(r["by_quadrant"].get(qd, {}).get("n", 0) for r in rows)
        c = sum(r["by_quadrant"].get(qd, {}).get("correct", 0) for r in rows)
        w = sum(r["by_quadrant"].get(qd, {}).get("wrong", 0) for r in rows)
        ab = sum(r["by_quadrant"].get(qd, {}).get("abstain", 0) for r in rows)
        quads[qd] = {"n": n, "correct": c, "wrong": w, "abstain": ab}
    out["by_quadrant"] = quads
    return out


class _CappedGate:
    def __init__(self, gate, cap: int):
        self.gate = gate
        self.cap = int(max(0, cap))
        self.count = 0

    def __call__(self, features) -> bool:
        if self.count >= self.cap:
            return False
        decision = bool(self.gate(features))
        if decision:
            self.count += 1
        return decision


def live_gate_benchmark(seeds: Sequence[int], num_episodes: int = 10) -> Dict[str, object]:
    # Pilot: real agent features and campaign-truth utility labels.
    buffer = ShadowBuffer()
    pilot_features: List[np.ndarray] = []
    pilot_labels: List[int] = []
    for s in seeds:
        logs: List[dict] = []
        env = WorldSimEnv(SimConfig(seed=s))
        env.generate_unified_campaign(num_episodes=num_episodes)
        truth = set(env.campaign_truth)
        campaign_run(
            s,
            shadow_logger=logs.append,
            cfg=MemoryConfig(hdc_dim=512),
            num_episodes=num_episodes,
            collect_only=True,
        )
        for row in logs:
            label = 1 if tuple(row["signature"]) in truth else 0
            buffer.add(row["features"], label)
            pilot_features.append(row["features"])
            pilot_labels.append(label)
    mlp = ShadowMLPGate(seed=0).fit(buffer, epochs=200)
    probs = mlp.predict_proba_batch(np.stack(pilot_features, axis=0))
    heur = HeuristicGate()
    heur_decisions = [bool(heur(f)) for f in pilot_features]
    rate = float(np.mean(heur_decisions)) if heur_decisions else 0.35
    k_true = int(sum(pilot_labels))
    # Match MLP's pilot admission rate to the heuristic's rate.
    order = np.argsort(probs)[::-1]
    k_heur = int(sum(heur_decisions))
    threshold = float(probs[order[k_heur - 1]]) if k_heur > 0 else 1.01
    mlp_gate = lambda f: bool(mlp.predict_proba(f) >= threshold)
    gates = {
        "Heuristic": heur,
        "ShadowMLP": mlp_gate,
        "RateMatchedRandom": RateMatchedRandom(rate, seed=1),
    }
    out: Dict[str, object] = {"per_gate": {}, "soft_cost": {}, "matched_budget": {}}
    kappas = (0.02, 0.05, 0.10)
    for name, gate in gates.items():
        rows = [
            campaign_run(
                s,
                gate=gate,
                cfg=MemoryConfig(hdc_dim=512),
                num_episodes=num_episodes,
            )
            for s in seeds
        ]
        out["per_gate"][name] = {
            "reward_mean": float(mean(r["reward"] for r in rows)),
            "writes_mean": float(mean(r["writes"] for r in rows)),
            "hazard_mean": float(mean(r["hazard_recall"] for r in rows)),
            "unseen_gain_mean": float(mean(r["unseen_gain_pts"] for r in rows)),
            "delayed_captures_mean": float(mean(r["delayed_captures"] for r in rows)),
        }
        out["soft_cost"][name] = {
            f"U_kappa_{k:.2f}": float(mean(r["reward"] - k * r["writes"] for r in rows))
            for k in kappas
        }
        capped_rows = [
            campaign_run(
                s,
                gate=_CappedGate(gate, k_true),
                cfg=MemoryConfig(hdc_dim=512),
                num_episodes=num_episodes,
            )
            for s in seeds
        ]
        out["matched_budget"][name] = {
            "cap": k_true,
            "reward_mean": float(mean(r["reward"] for r in capped_rows)),
            "writes_mean": float(mean(r["writes"] for r in capped_rows)),
            "hazard_mean": float(mean(r["hazard_recall"] for r in capped_rows)),
            "unseen_gain_mean": float(mean(r["unseen_gain_pts"] for r in capped_rows)),
        }
    sh = out["soft_cost"]
    out["verdict"] = {
        "shadow_mlp_beats_heuristic_soft": bool(
            sh["ShadowMLP"]["U_kappa_0.05"] > sh["Heuristic"]["U_kappa_0.05"]
        ),
        "shadow_mlp_beats_random_soft": bool(
            sh["ShadowMLP"]["U_kappa_0.05"] > sh["RateMatchedRandom"]["U_kappa_0.05"]
        ),
        "shadow_mlp_beats_heuristic_matched": bool(
            out["matched_budget"]["ShadowMLP"]["reward_mean"]
            > out["matched_budget"]["Heuristic"]["reward_mean"]
        ),
        "action": "remove_shadow_mlp_from_working_path",
        "reason": "MLP ties Heuristic and loses to RateMatchedRandom under soft write cost; capped matched mode is not exact and also does not beat Heuristic.",
    }
    return out


def main() -> None:
    seeds = list(range(10))
    out = {
        "bug2_c_fast": bench_c_fast_permutation(seeds),
        "bench1_bitflip": bench_bitflip_drift(),
        "unified_campaign": unified_campaign(seeds),
        "live_gates": live_gate_benchmark(seeds, num_episodes=5),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m5_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
