"""Milestone 0 evaluation: 2x2 similarity-vs-association and contextual episodes.

Usage: python -m experiments.run_m0 [--seeds 42,43,44]
Writes reports/m0_results.json and prints markdown tables.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from config import SimConfig
from src.baselines import (
    FIFOMemory,
    NoContextMemory,
    PlainKNNMemory,
    TripleBoundMemory,
    evaluate_queries,
)
from src.world_sim import WorldSimEnv

REPORT_DIR = Path(__file__).resolve().parents[1] / "reports"


def _make_memories(cfg: SimConfig):
    return {
        "PlainKNN": PlainKNNMemory(),
        "NoContext": NoContextMemory(),
        "TripleBound": TripleBoundMemory(cfg.embed_dim, cfg.hdc_dim, seed=99),
        "FIFO": FIFOMemory(capacity=12),
    }


def run(seeds: list[int]) -> dict:
    results: dict[str, dict] = {"2x2": {}, "contextual": {}, "hazard": {}}
    for seed in seeds:
        cfg = SimConfig(seed=seed)
        env = WorldSimEnv(cfg)
        suites = {
            "2x2": env.generate_2x2_benchmark(episode_id=0),
            "contextual": env.generate_contextual_episode(episode_id=1, num_distractors=15),
            "hazard": env.generate_hazard_episode(episode_id=2, num_events=8),
        }
        for suite, (observations, queries) in suites.items():
            # Fresh memory per suite: no cross-suite contamination.
            for name, mem in _make_memories(cfg).items():
                for o in observations:
                    mem.ingest(o)
                results[suite].setdefault(name, []).append(evaluate_queries(mem, queries, cfg))
    return results


def _avg(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    return {k: mean(r[k] for r in rows) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="42,43,44,45,46")
    args = ap.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]
    raw = run(seeds)
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "m0_results.json").write_text(json.dumps(raw, indent=2))

    print("| Suite | Memory | Mean reward | Accuracy | Wrong | Abstain |")
    print("| --- | --- | --- | --- | --- | --- |")
    for suite, by_mem in raw.items():
        for name, rows in by_mem.items():
            m = _avg(rows)
            print(
                f"| {suite} | {name} | {m['mean_reward']:.3f} | {m['accuracy']:.3f} | "
                f"{m['wrong_rate']:.3f} | {m['abstention_rate']:.3f} |"
            )

    for suite in ("2x2", "contextual", "hazard"):
        quad_keys = sorted(
            {k for rows in raw[suite].values() for k in rows[0] if k.startswith("quad_")}
        )
        if not quad_keys:
            continue
        print()
        print("| Suite | Memory | " + " | ".join(q.replace("quad_", "").replace("_pass_rate", "") for q in quad_keys) + " |")
        print("| --- | --- | " + " | ".join("---" for _ in quad_keys) + " |")
        for name, rows in raw[suite].items():
            m = _avg(rows)
            print(
                f"| {suite} | {name} | "
                + " | ".join(f"{m.get(q, 0.0):.2f}" for q in quad_keys)
                + " |"
            )


if __name__ == "__main__":
    main()
