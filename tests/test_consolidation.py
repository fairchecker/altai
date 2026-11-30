"""Milestone 3 acceptance tests: epochs, decay, contradictions, graduation."""

import numpy as np

from config import MemoryConfig
from src.agent import Agent
from src.consolidation import Consolidator
from src.context import direct_context_state
from src.hdc_ops import random_unit_vectors
from src.relation_proposer import CandidateRelation, RelationType
from src.world_sim import QuerySpec


def _mem(hdc_dim: int = 512, cap: int = 400) -> "KVMemory":
    from src.kv_memory import KVMemory

    return KVMemory(MemoryConfig(hdc_dim=hdc_dim), embed_dim=32, seed=0, max_slots_per_rel=cap)


def _write(
    mem,
    sid: int,
    vid: int,
    svec,
    vvec,
    cvec,
    *,
    episode: int = 0,
    step: int = 0,
    reward: float = 0.0,
    reliability: float = 1.0,
    rel: RelationType = RelationType.LOCATED_IN,
):
    ctx = direct_context_state(mem.projection.project_bits(cvec))
    cand = CandidateRelation(
        step_t=step,
        episode_id=episode,
        event_group_id=step,
        rel_id=rel,
        subject_id=sid,
        value_id=vid,
        subject_vec=np.asarray(svec, dtype=np.float32),
        value_vec=np.asarray(vvec, dtype=np.float32),
        is_multi_valued=False,
        world_reward=reward,
        is_state_transition=False,
    )
    return mem.write(cand, ctx, reliability=reliability)


def test_epoch_retry_is_strict_noop() -> None:
    mem = _mem()
    s, v = random_unit_vectors(2, 32, seed=1)
    c = random_unit_vectors(1, 32, seed=2)[0]
    h = _write(mem, 1, 2, s, v, c, episode=0, reliability=0.8)
    assert h is not None
    cons = Consolidator(mem)
    first = cons.sleep(1, up_to_episode=0)
    assert first.applied
    state_after_first = [
        (h.slot, mem.read(h).reliability, mem.read(h).valid_until) for h in mem.handles()
    ]
    second = cons.sleep(1, up_to_episode=0)
    assert not second.applied and second.reason == "retry-idempotent"
    state_after_second = [
        (h.slot, mem.read(h).reliability, mem.read(h).valid_until) for h in mem.handles()
    ]
    assert state_after_first == state_after_second

    third = cons.sleep(2)
    assert third.applied and cons.last_decay_epoch == 2
    assert mem.read(h).reliability < state_after_first[0][1]


def test_rare_salient_record_survives_decay() -> None:
    mem = _mem()
    s, v1, v2 = random_unit_vectors(3, 32, seed=3)
    c = random_unit_vectors(1, 32, seed=4)[0]
    rare = _write(mem, 1, 2, s, v1, c, episode=0, reward=1.0, reliability=0.9)
    common = _write(mem, 2, 3, s, v2, c, episode=0, reward=0.0, reliability=0.2)
    cons = Consolidator(mem)
    for epoch in range(1, 21):
        cons.sleep(epoch)
    assert mem.read(rare) is not None
    assert mem.read(common) is None
    assert mem.read(rare).reliability > 0.5


def test_contradiction_requires_context_and_overlap() -> None:
    mem = _mem()
    s, v1, v2 = random_unit_vectors(3, 32, seed=5)
    c = random_unit_vectors(1, 32, seed=6)[0]
    other_c = random_unit_vectors(1, 32, seed=7)[0]
    h_old = _write(mem, 1, 2, s, v1, c, episode=0, step=0)
    cons = Consolidator(mem)

    # Different context: no contradiction.
    ctx_other = direct_context_state(mem.projection.project_bits(other_c))
    c_slow = ctx_other.slow_packed()
    found = cons.find_contradictions(RelationType.LOCATED_IN, 1, 2, c_slow, 0, 10)
    assert found == []

    # Same context, overlapping validity: contradiction.
    ctx_same = direct_context_state(mem.projection.project_bits(c))
    found = cons.find_contradictions(
        RelationType.LOCATED_IN, 1, 3, ctx_same.slow_packed(), 0, 10
    )
    assert len(found) == 1 and found[0].old_handle.slot == h_old.slot
    assert cons.resolve_contradiction(found) == 1
    assert mem.read(h_old) is None


def test_multi_valued_relation_never_flagged_as_contradiction() -> None:
    mem = _mem()
    s, v1, v2 = random_unit_vectors(3, 32, seed=70)
    c = random_unit_vectors(1, 32, seed=71)[0]
    h1 = _write(mem, 1, 2, s, v1, c, episode=0, step=0, rel=RelationType.CO_OCCURS)
    h2 = _write(mem, 1, 3, s, v2, c, episode=0, step=0, rel=RelationType.CO_OCCURS)
    cons = Consolidator(mem)
    ctx = direct_context_state(mem.projection.project_bits(c))
    found = cons.find_contradictions(
        RelationType.CO_OCCURS, 1, 3, ctx.slow_packed(), 0, 10
    )
    assert found == []
    assert mem.read(h1) is not None and mem.read(h2) is not None


def test_agent_temporal_query_respects_validity() -> None:
    cfg = MemoryConfig(hdc_dim=512)
    agent = Agent(cfg, embed_dim=32, seed=80, wm_capacity=4)
    cons = Consolidator(agent.ltm)
    agent.attach_consolidator(cons)
    s, v1, v2 = random_unit_vectors(3, 32, seed=81)
    c = random_unit_vectors(1, 32, seed=82)[0]
    h_old = _write(agent.ltm, 1, 2, s, v1, c, episode=0, step=0)
    h_new = _write(agent.ltm, 1, 3, s, v2, c, episode=0, step=5)
    assert cons.apply_state_transition(
        RelationType.LOCATED_IN, 1, 5, keep_handle=h_new
    ) >= 1
    q = QuerySpec(
        rel_id=RelationType.LOCATED_IN,
        subject_id=1,
        subject_vec=s,
        context_vec=c,
        expected_value_id=2,
    )
    before = agent.answer_query(q, at_time=4)
    after = agent.answer_query(q, at_time=5)
    assert (not before.abstained) and before.value_id == 2
    assert (not after.abstained) and after.value_id == 3


def test_sleep_graduation_refreshes_fact_support() -> None:
    agent, cons, subject, values, contexts, created = _build_graduation_agent()
    cons.consolidate(2)
    key = (int(RelationType.LOCATED_IN), 1, 100)
    assert key in cons.facts
    for h in created[:10]:
        if h is not None and agent.ltm.read(h) is not None:
            agent.ltm.invalidate(h)
    cons.sleep(cons.last_decay_epoch + 1)
    assert key not in cons.facts


def test_semantic_feedback_flags_supporting_records() -> None:
    agent, cons, subject, values, contexts, created = _build_graduation_agent()
    cons.consolidate(2)
    unseen = random_unit_vectors(1, 128, seed=98)[0]
    q = QuerySpec(
        rel_id=RelationType.LOCATED_IN,
        subject_id=1,
        subject_vec=subject,
        context_vec=unseen,
        expected_value_id=100,
    )
    ans = agent.answer_query(q)
    assert ans.source == "SEMANTIC" and ans.provenance
    agent.query_feedback(ans, -1.0)
    flagged_ids = set()
    for h in agent.ltm.handles():
        rec = agent.ltm.read(h)
        if rec is not None and rec.flagged:
            flagged_ids.add(rec.record_id)
    assert set(ans.provenance) <= flagged_ids


def test_contradiction_keeps_more_reliable_old_record() -> None:
    mem = _mem()
    s, v1, v2 = random_unit_vectors(3, 32, seed=90)
    c = random_unit_vectors(1, 32, seed=91)[0]
    old = _write(mem, 1, 2, s, v1, c, episode=0, step=0, reliability=1.0)
    cons = Consolidator(mem)
    ctx = direct_context_state(mem.projection.project_bits(c))
    found = cons.find_contradictions(
        RelationType.LOCATED_IN, 1, 3, ctx.slow_packed(), 1, 10
    )
    assert len(found) == 1
    assert cons.resolve_contradiction(found, new_reliability=0.2) == 0
    assert mem.read(old) is not None
    assert cons.resolve_contradiction(found, new_reliability=1.0) == 1
    assert mem.read(old) is None


def test_revoke_active_record_actually_removes_support() -> None:
    agent, cons, subject, values, contexts, created = _build_graduation_agent()
    cons.consolidate(2)
    key = (int(RelationType.LOCATED_IN), 1, 100)
    fact = cons.facts[key]
    rid = next(iter(fact.record_ids))
    assert cons.revoke_record(rid) == 1
    assert key in cons.facts
    assert rid not in cons.facts[key].record_ids
    assert len(cons.facts[key].record_ids) == 29


def test_state_transition_is_not_contradiction() -> None:
    mem = _mem()
    s, v1, v2 = random_unit_vectors(3, 32, seed=8)
    c = random_unit_vectors(1, 32, seed=9)[0]
    h_old = _write(mem, 1, 2, s, v1, c, episode=0, step=0)
    h_new = _write(mem, 1, 3, s, v2, c, episode=0, step=5)
    cons = Consolidator(mem)
    assert cons.apply_state_transition(RelationType.LOCATED_IN, 1, 5, keep_handle=h_new) >= 1
    ctx = direct_context_state(mem.projection.project_bits(c))
    found = cons.find_contradictions(
        RelationType.LOCATED_IN, 1, 3, ctx.slow_packed(), 5, 10
    )
    assert found == []

    q_old = mem.query(RelationType.LOCATED_IN, 1, s, ctx, at_time=4)
    q_new = mem.query(RelationType.LOCATED_IN, 1, s, ctx, at_time=5)
    assert not q_old.abstained and q_old.value_id == 2
    assert not q_new.abstained and q_new.value_id == 3


def _build_graduation_agent():
    cfg = MemoryConfig(hdc_dim=512)
    agent = Agent(cfg, embed_dim=128, seed=20, wm_capacity=8)
    cons = Consolidator(
        agent.ltm,
        grad_min_episodes=3,
        grad_max_ctx_sim=0.35,
        grad_min_support_share=0.75,
    )
    agent.attach_consolidator(cons)
    svecs = random_unit_vectors(1, 128, seed=21)
    values = random_unit_vectors(2, 128, seed=22)  # 0 default, 1 exception
    contexts = random_unit_vectors(11, 128, seed=23)  # 0..9 default, 10 exception
    subject = svecs[0]
    created = []
    for episode in range(3):
        for ci in range(10):
            created.append(
                _write(
                    agent.ltm,
                    1,
                    100,
                    subject,
                    values[0],
                    contexts[ci],
                    episode=episode,
                    step=episode * 100 + ci,
                )
            )
        created.append(
            _write(
                agent.ltm,
                1,
                200,
                subject,
                values[1],
                contexts[10],
                episode=episode,
                step=episode * 100 + 50,
            )
        )
    return agent, cons, subject, values, contexts, created


def test_graduation_exception_override_and_revocation() -> None:
    agent, cons, subject, values, contexts, created = _build_graduation_agent()
    rep = cons.consolidate(2)
    assert rep.graduated >= 1
    keys = [k for k in cons.facts]
    assert (int(RelationType.LOCATED_IN), 1, 100) in keys
    assert (int(RelationType.LOCATED_IN), 1, 200) not in keys
    fact = cons.facts[(int(RelationType.LOCATED_IN), 1, 100)]
    assert len(fact.record_ids) == 30

    # Idempotent repeat keeps the same fact and provenance.
    before_ids = set(fact.record_ids)
    cons.consolidate(2)
    assert set(cons.facts[(int(RelationType.LOCATED_IN), 1, 100)].record_ids) == before_ids

    # Seen exception context is answered episodically (override), not by semantics.
    q_exc = QuerySpec(
        rel_id=RelationType.LOCATED_IN,
        subject_id=1,
        subject_vec=subject,
        context_vec=contexts[10],
        expected_value_id=200,
    )
    ans_exc = agent.answer_query(q_exc)
    assert not ans_exc.abstained and ans_exc.value_id == 200 and ans_exc.source == "LTM"

    # Unseen context: episodic memory abstains, semantic fallback recovers the default.
    unseen = random_unit_vectors(1, 128, seed=99)[0]
    state = direct_context_state(agent.ltm.projection.project_bits(unseen))
    ltm_only = agent.ltm.query(RelationType.LOCATED_IN, 1, subject, state)
    assert ltm_only.abstained
    q_unseen = QuerySpec(
        rel_id=RelationType.LOCATED_IN,
        subject_id=1,
        subject_vec=subject,
        context_vec=unseen,
        expected_value_id=100,
    )
    ans_sem = agent.answer_query(q_unseen)
    assert not ans_sem.abstained and ans_sem.value_id == 100 and ans_sem.source == "SEMANTIC"

    # Partial invalidation removes the record from provenance but keeps the fact
    # while three episodes remain.
    assert agent.ltm.invalidate(created[0])
    cons.refresh()
    fact2 = cons.facts[(int(RelationType.LOCATED_IN), 1, 100)]
    assert len(fact2.record_ids) == 29
    assert int(agent.ltm.read(created[0]) is None) == 1

    # Revoking the whole episode drops the fact below grad_min_episodes.
    for h in created[:10]:
        if h is not None and agent.ltm.read(h) is not None:
            agent.ltm.invalidate(h)
    cons.refresh()
    assert (int(RelationType.LOCATED_IN), 1, 100) not in cons.facts
    assert cons.semantic_answer(int(RelationType.LOCATED_IN), 1) is None
