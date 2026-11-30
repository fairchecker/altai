"""Milestone 3 experiments: epoch idempotency, rare survival, contradiction
invalidation, semantic graduation vs episodic-only, exception override.

Run: python -m experiments.run_m3
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Dict, List, Sequence, Tuple

import numpy as np

from config import MemoryConfig
from src.agent import Agent
from src.consolidation import Consolidator
from src.context import direct_context_state
from src.hdc_ops import random_unit_vectors
from src.relation_proposer import CandidateRelation, RelationType
from src.world_sim import QuerySpec

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def _write(mem, sid, vid, svec, vvec, cvec, *, episode=0, step=0, reward=0.0, reliability=1.0):
    ctx = direct_context_state(mem.projection.project_bits(cvec))
    cand = CandidateRelation(
        step_t=step,
        episode_id=episode,
        event_group_id=step,
        rel_id=RelationType.LOCATED_IN,
        subject_id=sid,
        value_id=vid,
        subject_vec=np.asarray(svec, dtype=np.float32),
        value_vec=np.asarray(vvec, dtype=np.float32),
        is_multi_valued=False,
        world_reward=reward,
        is_state_transition=False,
    )
    return mem.write(cand, ctx, reliability=reliability)


def epoch_idempotency() -> Dict[str, float]:
    mem = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=700, wm_capacity=4).ltm
    s, v = random_unit_vectors(2, 32, seed=701)
    c = random_unit_vectors(1, 32, seed=702)[0]
    h = _write(mem, 1, 2, s, v, c, episode=0, reliability=0.8)
    cons = Consolidator(mem)
    first = cons.sleep(1, up_to_episode=0)
    r1 = mem.read(h).reliability
    second = cons.sleep(1, up_to_episode=0)
    r2 = mem.read(h).reliability
    third = cons.sleep(2)
    r3 = mem.read(h).reliability
    return {
        "first_applied": float(first.applied),
        "retry_applied": float(second.applied),
        "retry_identical": float(r1 == r2),
        "epoch_advance_changes": float(r3 < r2),
        "last_epoch": float(cons.last_decay_epoch),
    }


def rare_survival() -> Dict[str, float]:
    mem = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=710, wm_capacity=4).ltm
    s, v1, v2 = random_unit_vectors(3, 32, seed=711)
    c = random_unit_vectors(1, 32, seed=712)[0]
    rare = _write(mem, 1, 2, s, v1, c, episode=0, reward=1.0, reliability=0.9)
    common = _write(mem, 2, 3, s, v2, c, episode=0, reward=0.0, reliability=0.2)
    cons = Consolidator(mem)
    for epoch in range(1, 21):
        cons.sleep(epoch)
    return {
        "rare_alive": float(mem.read(rare) is not None),
        "rare_reliability": float(mem.read(rare).reliability if mem.read(rare) else 0.0),
        "common_alive": float(mem.read(common) is not None),
        "epochs": 20.0,
    }


def contradiction_and_transition() -> Dict[str, float]:
    mem = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=720, wm_capacity=4).ltm
    s, v1, v2 = random_unit_vectors(3, 32, seed=721)
    c = random_unit_vectors(1, 32, seed=722)[0]
    old = _write(mem, 1, 2, s, v1, c, episode=0, step=0)
    cons = Consolidator(mem)
    ctx = direct_context_state(mem.projection.project_bits(c))
    found = cons.find_contradictions(RelationType.LOCATED_IN, 1, 3, ctx.slow_packed(), 1, 10)
    invalidated = cons.resolve_contradiction(found)
    old_gone = mem.read(old) is None

    mem2 = Agent(MemoryConfig(hdc_dim=512), embed_dim=32, seed=723, wm_capacity=4).ltm
    old2 = _write(mem2, 1, 2, s, v1, c, episode=0, step=0)
    new2 = _write(mem2, 1, 3, s, v2, c, episode=0, step=5)
    cons2 = Consolidator(mem2)
    superseded = cons2.apply_state_transition(
        RelationType.LOCATED_IN, 1, 5, keep_handle=new2
    )
    found2 = cons2.find_contradictions(
        RelationType.LOCATED_IN, 1, 3, ctx.slow_packed(), 5, 10
    )
    q_at_4 = mem2.query(RelationType.LOCATED_IN, 1, s, ctx, at_time=4)
    q_at_5 = mem2.query(RelationType.LOCATED_IN, 1, s, ctx, at_time=5)
    return {
        "same_context_contradictions": float(len(found)),
        "old_invalidated": float(old_gone),
        "transition_superseded": float(superseded),
        "transition_false_contradictions": float(len(found2)),
        "q_at_4_old": float((not q_at_4.abstained) and q_at_4.value_id == 2),
        "q_at_5_new": float((not q_at_5.abstained) and q_at_5.value_id == 3),
    }


def _graduation_case(seed: int) -> Dict[str, float]:
    cfg = MemoryConfig(hdc_dim=1024)
    agent = Agent(cfg, embed_dim=128, seed=seed, wm_capacity=8)
    cons = Consolidator(
        agent.ltm,
        grad_min_episodes=3,
        grad_max_ctx_sim=0.35,
        grad_min_support_share=0.75,
    )
    agent.attach_consolidator(cons)
    subject = random_unit_vectors(1, 128, seed=seed + 1)[0]
    values = random_unit_vectors(2, 128, seed=seed + 2)
    contexts = random_unit_vectors(31, 128, seed=seed + 3)
    created: List = []
    for episode in range(3):
        for ci in range(10):
            created.append(
                _write(
                    agent.ltm, 1, 100, subject, values[0], contexts[ci],
                    episode=episode, step=episode * 100 + ci,
                )
            )
        created.append(
            _write(
                agent.ltm, 1, 200, subject, values[1], contexts[10],
                episode=episode, step=episode * 100 + 50,
            )
        )
    def exception_recall() -> int:
        correct = 0
        for cvec in [contexts[10]] * 10:
            q = QuerySpec(
                rel_id=RelationType.LOCATED_IN,
                subject_id=1,
                subject_vec=subject,
                context_vec=cvec,
                expected_value_id=200,
            )
            ans = agent.answer_query(q)
            correct += int((not ans.abstained) and ans.value_id == 200)
        return correct

    exception_before = exception_recall()
    rep = cons.consolidate(2)
    fact_exists = (int(RelationType.LOCATED_IN), 1, 100) in cons.facts
    fact_count = len(cons.facts)

    unseen = contexts[11:21]
    ep_correct = ep_wrong = ep_abstain = 0
    sem_correct = sem_wrong = sem_abstain = 0
    sources = {"LTM": 0, "SEMANTIC": 0, "WM": 0}
    for cvec in unseen:
        state = direct_context_state(agent.ltm.projection.project_bits(cvec))
        a = agent.ltm.query(RelationType.LOCATED_IN, 1, subject, state)
        if a.abstained:
            ep_abstain += 1
        elif a.value_id == 100:
            ep_correct += 1
        else:
            ep_wrong += 1
        q = QuerySpec(
            rel_id=RelationType.LOCATED_IN,
            subject_id=1,
            subject_vec=subject,
            context_vec=cvec,
            expected_value_id=100,
        )
        ans = agent.answer_query(q)
        sources[ans.source] = sources.get(ans.source, 0) + 1
        if ans.abstained:
            sem_abstain += 1
        elif ans.value_id == 100:
            sem_correct += 1
        else:
            sem_wrong += 1

    exception_after = exception_recall()

    # Revoke one episode's supporting records; 2 episodes remain < grad_min_episodes.
    for h in created[:10]:
        if h is not None and agent.ltm.read(h) is not None:
            agent.ltm.invalidate(h)
    cons.refresh()
    fact_after_revoke = (int(RelationType.LOCATED_IN), 1, 100) in cons.facts

    n_unseen = len(unseen)
    return {
        "graduated": float(rep.graduated >= 1 and fact_exists),
        "facts": float(fact_count),
        "episodic_unseen_correct": ep_correct / n_unseen,
        "episodic_unseen_wrong": ep_wrong / n_unseen,
        "episodic_unseen_abstain": ep_abstain / n_unseen,
        "semantic_unseen_correct": sem_correct / n_unseen,
        "semantic_unseen_wrong": sem_wrong / n_unseen,
        "semantic_unseen_abstain": sem_abstain / n_unseen,
        "unseen_recall_gain_pts": 100.0 * (sem_correct - ep_correct) / n_unseen,
        "exception_recall_before": exception_before / 10.0,
        "exception_recall_after": exception_after / 10.0,
        "exception_degradation_pts": 100.0 * (exception_before - exception_after) / 10.0,
        "ltm_source_rate": sources.get("LTM", 0) / n_unseen,
        "semantic_source_rate": sources.get("SEMANTIC", 0) / n_unseen,
        "fact_revoked_after_episode_invalidated": float(not fact_after_revoke),
    }


def graduation(seeds: Sequence[int]) -> Dict[str, float]:
    rows = [_graduation_case(s) for s in seeds]
    return {k: float(mean(r[k] for r in rows)) for k in rows[0]}


def main() -> None:
    seeds = [42, 43, 44, 45, 46]
    out = {
        "epoch_idempotency": epoch_idempotency(),
        "rare_survival": rare_survival(),
        "contradiction_and_transition": contradiction_and_transition(),
        "graduation": graduation(seeds),
    }
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "m3_results.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
