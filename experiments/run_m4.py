"""Milestone 4: matched-budget gate ablations with 10-seed paired bootstrap CIs.

Benchmark: 20 subjects x 10 values x 6 contexts.  Each subject has one true
association and 3 distractor candidates.  Candidate features follow the M4
feature contract; labels come from Stage-A correctness.  HeuristicGate uses a
fixed threshold; ShadowMLPGate and RateMatchedRandom receive exactly the same
number of writes (k_h).  Oracle selects the k_h best labels; NoGate writes all.

Run: python -m experiments.run_m4
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, List, Sequence, Tuple

import numpy as np

from config import MemoryConfig
from src.context import direct_context_state
from src.hdc_ops import random_unit_vectors
from src.kv_memory import KVMemory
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
from src.relation_proposer import CandidateRelation, RelationType

REPORTS = Path(__file__).resolve().parents[1] / "reports"
N_SUBJECTS = 20
N_VALUES = 10
N_CONTEXTS = 6
N_DISTRACTORS = 3


@dataclass
class Candidate:
    features: np.ndarray
    label: int
    subject_idx: int
    value_idx: int
    true_value_idx: int
    context_idx: int
    svec: np.ndarray
    vvec: np.ndarray
    cvec: np.ndarray


@dataclass
class Task:
    candidates: List[Candidate]
    subjects: np.ndarray
    values: np.ndarray
    contexts: np.ndarray
    true_values: List[int]
    seed: int


def make_task(seed: int, embed_dim: int = 64) -> Task:
    rng = np.random.default_rng(seed)
    subjects = random_unit_vectors(N_SUBJECTS, embed_dim, seed=seed + 1)
    values = random_unit_vectors(N_VALUES, embed_dim, seed=seed + 2)
    contexts = random_unit_vectors(N_CONTEXTS, embed_dim, seed=seed + 3)
    true_values = [int((s * 7) % N_VALUES) for s in range(N_SUBJECTS)]
    cands: List[Candidate] = []
    for s in range(N_SUBJECTS):
        tv = true_values[s]
        ctx = s % N_CONTEXTS
        reward = 1.0 if rng.random() < 0.6 else 0.0
        dp = float(rng.uniform(0.70, 0.95))
        features = np.array(
            [
                float(rng.uniform(0.85, 0.98)),
                float(rng.uniform(0.50, 0.90)),
                0.95,
                0.0,
                reward,
                reward,
                dp,
                0.0,
                0.0,
            ],
            dtype=np.float64,
        )
        cands.append(
            Candidate(features, 1, s, tv, tv, ctx, subjects[s], values[tv], contexts[ctx])
        )
        wrong_values = [v for v in range(N_VALUES) if v != tv]
        for wv in rng.choice(wrong_values, size=N_DISTRACTORS, replace=False):
            reward_d = 1.0 if rng.random() < 0.3 else 0.0
            features_d = np.array(
                [
                    float(rng.uniform(0.80, 0.97)),
                    float(rng.uniform(0.20, 0.60)),
                    0.85,
                    0.0,
                    reward_d,
                    reward_d,
                    float(rng.uniform(0.0, 0.20)),
                    0.0,
                    0.0,
                ],
                dtype=np.float64,
            )
            cands.append(
                Candidate(
                    features_d,
                    0,
                    s,
                    int(wv),
                    tv,
                    ctx,
                    subjects[s],
                    values[int(wv)],
                    contexts[ctx],
                )
            )
    rng.shuffle(cands)
    # Existing-record indicator reflects earlier candidates for the same subject.
    seen_subjects = set()
    for c in cands:
        c.features[3] = 1.0 if c.subject_idx in seen_subjects else 0.0
        seen_subjects.add(c.subject_idx)
    return Task(cands, subjects, values, contexts, true_values, seed)


def evaluate_selection(task: Task, selected: Sequence[int], seed: int) -> Dict[str, float]:
    mem = KVMemory(
        MemoryConfig(hdc_dim=512),
        embed_dim=64,
        seed=seed + 10000,
        max_slots_per_rel=400,
    )
    for idx in selected:
        c = task.candidates[int(idx)]
        cand = CandidateRelation(
            step_t=0,
            episode_id=0,
            event_group_id=0,
            rel_id=RelationType.LOCATED_IN,
            subject_id=1000 + c.subject_idx,
            value_id=2000 + c.value_idx,
            subject_vec=c.svec.astype(np.float32),
            value_vec=c.vvec.astype(np.float32),
            is_multi_valued=False,
            world_reward=0.0,
        )
        mem.write(cand, direct_context_state(mem.projection.project_bits(c.cvec)))
    y_true: List[int] = []
    y_pred: List[int] = []
    abstained = 0
    for s in range(N_SUBJECTS):
        ctx_vec = task.contexts[s % N_CONTEXTS]
        ctx = direct_context_state(mem.projection.project_bits(ctx_vec))
        ans = mem.query(
            RelationType.LOCATED_IN, 1000 + s, task.subjects[s], ctx
        )
        y_true.append(2000 + task.true_values[s])
        if ans.abstained:
            y_pred.append(-1)
            abstained += 1
        else:
            y_pred.append(int(ans.value_id))
    correct = sum(int(a == b) for a, b in zip(y_true, y_pred))
    labels = [2000 + v for v in range(N_VALUES)]
    return {
        "accuracy": correct / N_SUBJECTS,
        "f1": macro_f1(y_true, y_pred, labels),
        "abstention_rate": abstained / N_SUBJECTS,
    }


def run_gates(test_seeds: Sequence[int], pilot_seeds: Sequence[int]) -> Dict[str, object]:
    buffer = ShadowBuffer()
    pilot_tasks = [make_task(s) for s in pilot_seeds]
    for task in pilot_tasks:
        for c in task.candidates:
            buffer.add(c.features, c.label)
    X, y = buffer.arrays()
    print(f"shadow buffer: {X.shape}, positives={int(y.sum())}")

    heuristic = HeuristicGate(threshold=0.55)
    rows: Dict[str, Dict[str, List[float]]] = {
        "Heuristic": {"accuracy": [], "f1": [], "abstention_rate": [], "writes": []},
        "ShadowMLP": {"accuracy": [], "f1": [], "abstention_rate": [], "writes": []},
        "RateMatchedRandom": {"accuracy": [], "f1": [], "abstention_rate": [], "writes": []},
        "Oracle": {"accuracy": [], "f1": [], "abstention_rate": [], "writes": []},
        "NoGate": {"accuracy": [], "f1": [], "abstention_rate": [], "writes": []},
        "REINFORCE": {"accuracy": [], "f1": [], "abstention_rate": [], "writes": []},
    }

    t0 = time.perf_counter()
    # One REINFORCE policy trained on the pilot stream via bandit feedback.
    policy = ReinforceGate(seed=7)
    for epoch in range(20):
        for task in pilot_tasks:
            order = np.random.default_rng(7000 + epoch).permutation(len(task.candidates))
            for i in order:
                c = task.candidates[int(i)]
                action, _ = policy.act(c.features)
                reward = 0.0
                if action:
                    reward = 1.0 if c.label == 1 else -1.0
                policy.update(c.features, action, reward, baseline=0.0)
    print(f"reinforce train {time.perf_counter()-t0:.1f}s", flush=True)

    for test_seed in test_seeds:
        ts = time.perf_counter()
        task = make_task(test_seed)
        feats = np.stack([c.features for c in task.candidates], axis=0)

        heur_selected = [i for i, c in enumerate(task.candidates) if heuristic(c.features)]
        k = len(heur_selected)
        random_gate = RateMatchedRandom(k / len(task.candidates), seed=test_seed)
        random_selected = [i for i, c in enumerate(task.candidates) if random_gate(c.features)]
        # Enforce the exact matched budget deterministically.
        if len(random_selected) > k:
            random_selected = random_selected[:k]
        if len(random_selected) < k:
            missing = [i for i in range(len(task.candidates)) if i not in set(random_selected)]
            fill_rng = np.random.default_rng(test_seed + 50)
            extra = fill_rng.choice(missing, size=k - len(random_selected), replace=False)
            random_selected.extend(int(i) for i in extra)

        tm = time.perf_counter()
        mlp = ShadowMLPGate(seed=test_seed).fit(buffer, epochs=200)
        print(f"  seed {test_seed}: mlp fit {time.perf_counter()-tm:.1f}s", flush=True)
        mlp_selected = list(mlp.select_top_k(feats, k).tolist())
        labels = np.array([c.label for c in task.candidates])
        oracle_order = np.argsort(labels + np.random.default_rng(test_seed + 99).random(len(labels)))[::-1]
        oracle_selected = list(oracle_order[:k].tolist())

        probs = np.array([policy.proba(c.features) for c in task.candidates])
        reinforce_selected = list(np.argsort(probs)[::-1][:k].tolist())

        selections = {
            "Heuristic": heur_selected,
            "ShadowMLP": mlp_selected,
            "RateMatchedRandom": random_selected,
            "Oracle": oracle_selected,
            "NoGate": list(range(len(task.candidates))),
            "REINFORCE": reinforce_selected,
        }
        for name, selected in selections.items():
            te = time.perf_counter()
            m = evaluate_selection(task, selected, seed=test_seed)
            print(f"  seed {test_seed}: eval {name} {time.perf_counter()-te:.2f}s", flush=True)
            rows[name]["accuracy"].append(m["accuracy"])
            rows[name]["f1"].append(m["f1"])
            rows[name]["abstention_rate"].append(m["abstention_rate"])
            rows[name]["writes"].append(float(len(selected)))
        print(f"  seed {test_seed}: total {time.perf_counter()-ts:.1f}s", flush=True)

    summary: Dict[str, object] = {"per_gate": {}, "paired": {}, "k_heuristic_mean": float(mean(rows["Heuristic"]["writes"]))}
    for name, cols in rows.items():
        summary["per_gate"][name] = {
            "accuracy_mean": float(mean(cols["accuracy"])),
            "f1_mean": float(mean(cols["f1"])),
            "f1_std": float(pstdev(cols["f1"])),
            "abstention_mean": float(mean(cols["abstention_rate"])),
            "writes_mean": float(mean(cols["writes"])),
        }
    pairs = [
        ("ShadowMLP", "Heuristic"),
        ("RateMatchedRandom", "Heuristic"),
        ("Oracle", "Heuristic"),
        ("ShadowMLP", "RateMatchedRandom"),
        ("REINFORCE", "ShadowMLP"),
    ]
    for a, b in pairs:
        diffs_acc = [x - y for x, y in zip(rows[a]["accuracy"], rows[b]["accuracy"])]
        diffs_f1 = [x - y for x, y in zip(rows[a]["f1"], rows[b]["f1"])]
        ma, la, ha = bootstrap_ci(diffs_f1, n_boot=5000, seed=1)
        summary["paired"][f"{a}-{b}"] = {
            "f1_diff_mean": ma,
            "f1_diff_ci_low": la,
            "f1_diff_ci_high": ha,
            "accuracy_diff_mean": float(mean(diffs_acc)),
            "significant_positive_f1": bool(la > 0.0),
        }
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    test_seeds = list(range(10))
    pilot_seeds = list(range(1000, 1010))
    out = run_gates(test_seeds, pilot_seeds)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m4_results.json").write_text(json.dumps(out, indent=2, default=float))
    print("wrote", REPORTS / "m4_results.json")


if __name__ == "__main__":
    main()
