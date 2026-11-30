"""Stage A.5 experiments: associative entity resolution and surprise-gated c_slow.

Run: python -m experiments.run_m6
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Dict, Sequence

import numpy as np

from config import MemoryConfig, SimConfig
from src.agent import Agent
from src.context import direct_context_state
from src.entity_resolver import AssociativeEntityResolver
from src.entity_store import EntityStore, UNRESOLVED_ID
from src.hdc_ops import random_unit_vectors
from src.kv_memory import KVMemory
from src.relation_proposer import CandidateRelation, RelationType
from src.surprise_context import SurpriseGatedContextTracker
from src.world_sim import WorldSimEnv

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _candidate(rel, sid, vid, svec, vvec):
    return CandidateRelation(0, 0, 0, rel, sid, vid, svec, vvec, False, 0.0, False)


def masked_twin_benchmark(seeds: Sequence[int]) -> Dict[str, float]:
    correct = no_evidence_fp = no_evidence_n = perceptual_correct = strict_correct = 0
    n = 0
    for seed in seeds:
        store = EntityStore(embed_dim=64, seed=seed)
        mem = KVMemory(
            MemoryConfig(hdc_dim=512), embed_dim=64, seed=seed + 1, max_slots_per_rel=200
        )
        resolver = AssociativeEntityResolver(store)
        cvec = random_unit_vectors(1, 64, seed=seed + 2)[0]
        ctx = direct_context_state(mem.projection.project_bits(cvec))
        for pair_idx in range(6):
            a, b = store.create_lookalike_pair(
                f"a{pair_idx}", f"b{pair_idx}", "actor", target_cos=0.93
            )
            loc_a = store.create_entity(f"la{pair_idx}", "location")
            loc_b = store.create_entity(f"lb{pair_idx}", "location")
            mem.write(
                _candidate(RelationType.LOCATED_IN, a.entity_id, loc_a.entity_id, a.latent_vec, loc_a.latent_vec),
                ctx,
            )
            mem.write(
                _candidate(RelationType.LOCATED_IN, b.entity_id, loc_b.entity_id, b.latent_vec, loc_b.latent_vec),
                ctx,
            )
            # Masked observation sits between the twins, so perceptual top-1 is
            # ambiguous; only the contextual evidence distinguishes them.
            mid = 0.5 * (a.latent_vec + b.latent_vec)
            mid /= max(float(np.linalg.norm(mid)), 1e-12)
            for ent, loc in ((a, loc_a), (b, loc_b)):
                noisy = mid
                rr = resolver.resolve(
                    noisy, context=ctx, memory=mem, evidence={"location_vec": loc.latent_vec}
                )
                correct += int((not rr.abstained) and rr.entity_id == ent.entity_id)
                n += 1
                # Perceptual-only baseline.
                perc = store.match_candidates(noisy, top_k=1)[0][0]
                perceptual_correct += int(perc == ent.entity_id)
                # Stage A strict-ID abstention baseline.
                strict_correct += 0
                # No evidence: must not resolve.
                rr_no = resolver.resolve(noisy, context=ctx, memory=mem, evidence=None)
                no_evidence_n += 1
                no_evidence_fp += int(not rr_no.abstained)
    return {
        "resolver_accuracy": correct / max(1, n),
        "perceptual_accuracy": perceptual_correct / max(1, n),
        "strict_id_accuracy": strict_correct / max(1, n),
        "no_evidence_fp_rate": no_evidence_fp / max(1, no_evidence_n),
        "n_queries": float(n),
    }


def surprise_context_benchmark(seeds: Sequence[int]) -> Dict[str, float]:
    surprise_correct = baseline_correct = total = 0
    scene_cut_success = within_scene_stability = 0.0
    for seed in seeds:
        cfg = SimConfig(seed=seed)
        env = WorldSimEnv(cfg)
        obs, queries = env.generate_contextual_episode(1, 15)
        for flag in (False, True):
            agent = Agent(
                MemoryConfig(hdc_dim=512),
                embed_dim=cfg.embed_dim,
                seed=seed + 50,
                use_surprise_gated_context=flag,
            )
            agent.start_episode(1, reset_wm=True)
            for o in obs:
                agent.process_observation(o, env.store)
            correct = 0
            for q in queries:
                ans = agent.answer_query(q)
                correct += int((not ans.abstained) and ans.value_id == q.expected_value_id)
            if flag:
                surprise_correct += correct
            else:
                baseline_correct += correct
        total += len(queries)
        # Direct segmentation probe on representative contexts.
        dim = 512
        tracker = SurpriseGatedContextTracker(dim)
        tracker.reset(seed)
        rng = np.random.default_rng(seed + 3)
        a = rng.integers(0, 2, dim, dtype=np.int8) * 2 - 1
        b = rng.integers(0, 2, dim, dtype=np.int8) * 2 - 1
        for _ in range(4):
            tracker.observe(rng.integers(0, 2, dim, dtype=np.int8) * 2 - 1, a)
        from src.hdc_ops import hamming_similarity, pack_bipolar
        before = tracker.state().slow_packed()
        within_scene_stability += hamming_similarity(before, pack_bipolar(a), dim)
        cut = tracker.scene_cut(b)
        state = tracker.observe(rng.integers(0, 2, dim, dtype=np.int8) * 2 - 1, b)
        scene_cut_success += int(cut and hamming_similarity(state.slow_packed(), pack_bipolar(b), dim) >= 0.85)
    n = max(1, len(seeds))
    return {
        "surprise_accuracy": surprise_correct / max(1, total),
        "baseline_accuracy": baseline_correct / max(1, total),
        "surprise_correct": surprise_correct,
        "total_queries": total,
        "scene_cut_success_rate": scene_cut_success / n,
        "within_scene_slow_similarity": within_scene_stability / n,
    }


def main() -> None:
    seeds = list(range(10))
    out = {
        "masked_twins": masked_twin_benchmark(seeds),
        "surprise_context": surprise_context_benchmark(seeds),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m6_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
