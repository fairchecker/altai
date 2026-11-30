"""Milestone 2 experiments: 4-regime epistemic matrix, WM trap, trial-scoped
Delta-P distractors, shuffled replay, and end-to-end WorldSim queries.

Run: python -m experiments.run_m2
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence, Tuple

import numpy as np

from config import MemoryConfig, SimConfig
from src.agent import Agent
from src.eligibility import EligibilityTracker
from src.entity_store import EntityStore
from src.index_backend import Handle
from src.relation_proposer import RelationType
from src.world_sim import Observation, WorldSimEnv

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _items(store: EntityStore, n: int) -> List:
    return [store.create_entity(f"item_{i}", "item") for i in range(n)]


def _observations(store, items, order, context_vec, episode_id, reward=1.0):
    obs = []
    for t in range(len(order) - 1):
        cur = items[order[t]]
        nxt = items[order[t + 1]]
        obs.append(
            Observation(
                step_t=t,
                episode_id=episode_id,
                event_group_id=episode_id * 1000 + t,
                event_type="FACT",
                subject_vec=cur.latent_vec.copy(),
                target_vec=nxt.latent_vec.copy(),
                context_vec=context_vec,
                subject_id=cur.entity_id,
                target_id=nxt.entity_id,
                rel_hint=RelationType.NEXT,
                world_reward=reward,
            )
        )
    return obs


def _train(agent, store, observations, learn=True):
    for o in observations:
        agent.process_observation(o, store, learn=learn)


def _probe(agent, store, observations, episode_id: int) -> Dict[str, float]:
    agent.start_episode(episode_id)
    agent.processor.reset()
    for o in observations:
        agent.process_observation(o, store, learn=False)
    snap = agent.processor.snapshot()
    return {
        "ltm_error": snap.heldout["ltm"].ema_error,
        "wm_error": snap.heldout["wm"].ema_error,
        "joint_error": snap.heldout["joint"].ema_error,
        "delta_ltm": snap.heldout["ltm"].delta,
        "delta_wm": snap.heldout["wm"].delta,
        "delta_joint": snap.heldout["joint"].delta,
    }


def four_regime(seeds: Sequence[int]) -> Dict[str, Dict[str, float]]:
    rows: Dict[str, List[Dict[str, float]]] = {
        "stable_seen": [],
        "stable_unseen": [],
        "random_seen": [],
        "random_unseen": [],
    }
    for seed in seeds:
        store = EntityStore(embed_dim=32, seed=seed)
        items = _items(store, 8)
        ctx = np.random.default_rng(seed + 1).standard_normal(32).astype(np.float32)
        ctx /= np.linalg.norm(ctx)

        stable_agent = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=seed + 10, wm_capacity=15)
        cycle = list(range(8)) + [0]
        for ep in range(4):
            stable_agent.start_episode(ep)
            _train(stable_agent, store, _observations(store, items, cycle, ctx, ep))
        rows["stable_seen"].append(
            _probe(stable_agent, store, _observations(store, items, cycle, ctx, 100), 100)
        )
        new_ctx = np.random.default_rng(seed + 2).standard_normal(32).astype(np.float32)
        new_ctx /= np.linalg.norm(new_ctx)
        unseen_cycle = [3, 4, 5, 6, 7, 0, 1, 2, 3]
        rows["stable_unseen"].append(
            _probe(
                stable_agent,
                store,
                _observations(store, items, unseen_cycle, new_ctx, 101),
                101,
            )
        )

        random_agent = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=seed + 20, wm_capacity=15)
        rng = np.random.default_rng(seed + 3)
        random_orders = [list(rng.permutation(8)) for _ in range(3)]
        for ep, order in enumerate(random_orders):
            random_agent.start_episode(ep + 10)
            _train(random_agent, store, _observations(store, items, order, ctx, ep + 10))
        random_order = random_orders[-1]
        rows["random_seen"].append(
            _probe(random_agent, store, _observations(store, items, random_order, ctx, 200), 200)
        )
        # Unseen continuation: new random transitions not in training.
        unseen_random = list(rng.permutation(8))
        rows["random_unseen"].append(
            _probe(
                random_agent,
                store,
                _observations(store, items, unseen_random, ctx, 201),
                201,
            )
        )
    return {name: {k: float(mean(r[k] for r in rs)) for k in rs[0]} for name, rs in rows.items()}


def eligibility_experiment(seeds: Sequence[int]) -> Dict[str, object]:
    out: Dict[str, object] = {"runs": []}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        tracker = EligibilityTracker(min_trials=2, smoothing=0.01)
        true_sig = (1, 1, 1)
        distractor = (1, 2, 2)
        for g in range(400):
            cause = rng.random() < 0.5
            success = rng.random() < (0.9 if cause else 0.1)
            sigs = [true_sig] if cause else []
            if rng.random() < 0.5:
                sigs.append(distractor)
            tracker.observe_group(g, sigs, success)
        true_c = tracker.contingency(true_sig)
        dist_c = tracker.contingency(distractor)

        # Duplicate traces of the same event group must not inflate a/b/c/d.
        dup = EligibilityTracker(min_trials=2, smoothing=0.01)
        for _ in range(50):
            dup.observe_group(0, [true_sig], success=True)
        dup_c = dup.contingency(true_sig)

        # Shuffled replay.
        events = []
        for g in range(200):
            sigs = [true_sig] if rng.random() < 0.5 else []
            if rng.random() < 0.3:
                sigs.append(distractor)
            events.append((g, sigs, bool(rng.random() < 0.5)))
        t1 = EligibilityTracker(min_trials=2, smoothing=0.01)
        t2 = EligibilityTracker(min_trials=2, smoothing=0.01)
        for e in events:
            t1.observe_group(e[0], e[1], e[2])
        for e in events[::-1]:
            t2.observe_group(e[0], e[1], e[2])
        same = all(
            (t1.contingency(s).a, t1.contingency(s).b, t1.contingency(s).c, t1.contingency(s).d)
            == (t2.contingency(s).a, t2.contingency(s).b, t2.contingency(s).c, t2.contingency(s).d)
            for s in (true_sig, distractor)
        )
        out["runs"].append(
            {
                "true_delta_p": true_c.delta_p,
                "true_relevant": tracker.relevant(true_sig, theta=0.5),
                "distractor_delta_p": dist_c.delta_p,
                "distractor_relevant": tracker.relevant(distractor, theta=0.2),
                "duplicate_group_counts": (dup_c.a, dup_c.b, dup_c.c, dup_c.d),
                "shuffled_replay_identical": same,
            }
        )
    runs = out["runs"]
    out["true_delta_p_mean"] = float(mean(r["true_delta_p"] for r in runs))
    out["distractor_delta_p_mean"] = float(mean(r["distractor_delta_p"] for r in runs))
    out["true_relevant_rate"] = float(mean(r["true_relevant"] for r in runs))
    out["distractor_relevant_rate"] = float(mean(r["distractor_relevant"] for r in runs))
    out["shuffled_replay_identical_rate"] = float(mean(r["shuffled_replay_identical"] for r in runs))
    return out


def worldsim_queries(seeds: Sequence[int]) -> Dict[str, float]:
    rows = []
    feedback_ok = True
    for seed in seeds:
        cfg = SimConfig(seed=seed)
        env = WorldSimEnv(cfg)
        obs, queries = env.generate_contextual_episode(1, 15)
        agent = Agent(MemoryConfig(hdc_dim=1024), embed_dim=cfg.embed_dim, seed=seed + 50)
        agent.start_episode(1, reset_wm=True)
        for o in obs:
            agent.process_observation(o, env.store, learn=True)
        correct = wrong = abstained = 0
        sources: Dict[str, int] = {}
        for q in queries:
            ans = agent.answer_query(q)
            sources[ans.source] = sources.get(ans.source, 0) + 1
            if ans.abstained:
                abstained += 1
            elif ans.value_id == q.expected_value_id:
                correct += 1
            else:
                wrong += 1
        # Query feedback must flag records without changing salience/valence.
        q = queries[0]
        ans = agent.answer_query(q)
        if ans.hits:
            hit = ans.hits[0]
            handle = Handle(rel_id=hit.rel_id, slot=hit.slot, generation=hit.generation)
            rec_before = agent.ltm.read(handle)
            agent.query_feedback(ans, -1.0)
            rec_after = agent.ltm.read(handle)
            if rec_before is None or rec_after is None:
                feedback_ok = False
            else:
                feedback_ok = feedback_ok and (
                    rec_after.flagged
                    and rec_before.salience == rec_after.salience
                    and rec_before.valence == rec_after.valence
                )
        rows.append(
            {
                "correct": correct / len(queries),
                "wrong": wrong / len(queries),
                "abstained": abstained / len(queries),
                "ltm_source": sources.get("LTM", 0) / len(queries),
                "wm_source": sources.get("WM", 0) / len(queries),
            }
        )
    summ = {k: float(mean(r[k] for r in rows)) for k in rows[0]}
    summ["query_feedback_flags_without_salience_change"] = bool(feedback_ok)
    return summ


def main() -> None:
    seeds = [42, 43, 44, 45, 46]
    out = {
        "four_regime": four_regime(seeds),
        "eligibility": eligibility_experiment(seeds),
        "worldsim_queries": worldsim_queries(seeds),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m2_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
