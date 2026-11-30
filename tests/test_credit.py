"""Milestone 2 acceptance tests: credit separation, trial-scoped Delta-P, agent loop."""

import numpy as np

from config import MemoryConfig
from src.agent import Agent
from src.eligibility import EligibilityTracker
from src.entity_store import EntityStore
from src.relation_proposer import RelationType
from src.temporal_processor import TemporalProcessor
from src.world_sim import Observation


def test_temporal_processor_separates_sources() -> None:
    tp = TemporalProcessor(beta_error=0.3, beta_delta=0.3)
    for _ in range(20):
        tp.observe(ltm_error=0.9, wm_error=0.9, joint_error=0.9)
    ltm_before = tp.online["ltm"].ema_error
    for _ in range(20):
        tp.observe(ltm_error=0.1, wm_error=0.9, joint_error=0.1)
    snap = tp.snapshot()
    assert snap.ltm.ema_error < ltm_before
    assert snap.ltm.delta > 0.0
    assert snap.wm.delta <= 0.05
    assert snap.joint.delta > snap.wm.delta
    for key, value in snap.as_dict().items():
        if key.startswith("n_"):
            assert value >= 0.0
        else:
            assert -1.0 <= value <= 1.0


def test_wm_echo_is_not_epistemic_progress_on_unseen_probe() -> None:
    tp = TemporalProcessor(beta_error=0.25, beta_delta=0.25)
    for _ in range(15):
        tp.observe(ltm_error=1.0, wm_error=0.0, joint_error=0.0)
    online_wm = tp.online["wm"].delta
    for _ in range(15):
        tp.observe_probe(ltm_error=1.0, wm_error=1.0, joint_error=1.0)
    assert online_wm > 0.0
    assert tp.heldout["wm"].delta < 0.0
    assert tp.epistemic_progress("wm", held_out=True) == 0.0


def test_trial_scoped_delta_p_and_distractor_rejection() -> None:
    rng = np.random.default_rng(0)
    tracker = EligibilityTracker(min_trials=2, smoothing=0.01)
    true_sig = (1, 1, 1)
    distractor = (1, 2, 2)
    for g in range(200):
        cause = rng.random() < 0.5
        success = rng.random() < (0.9 if cause else 0.1)
        sigs = [true_sig] if cause else []
        if rng.random() < 0.5:
            sigs.append(distractor)
        tracker.observe_group(g, sigs, success)
    true_c = tracker.contingency(true_sig)
    dist_c = tracker.contingency(distractor)
    assert true_c.delta_p > 0.6
    assert abs(dist_c.delta_p) < 0.15
    assert tracker.relevant(true_sig, theta=0.5)
    assert not tracker.relevant(distractor, theta=0.2)


def test_duplicate_traces_do_not_inflate_trials() -> None:
    tracker = EligibilityTracker(min_trials=2, smoothing=0.01)
    sig = (1, 1, 1)
    for g in range(50):
        tracker.observe_group(g, [sig], success=(g % 2 == 0))
    before = tracker.contingency(sig)
    for _ in range(10):
        for g in range(50):
            tracker.observe_group(g, [sig, (1, 3, 3)], success=(g % 2 == 0))
    after = tracker.contingency(sig)
    assert (before.a, before.b, before.c, before.d) == (after.a, after.b, after.c, after.d)
    assert tracker.group_count() == 50


def test_unresolved_sentinel_never_matches() -> None:
    tracker = EligibilityTracker(min_trials=1, smoothing=0.01)
    tracker.observe_group(0, [(1, -1, 5), (1, 4, -1)], success=True)
    tracker.observe_group(-1, [(1, 1, 1)], success=True)
    assert tracker.contingency((1, -1, 5)).delta_p == 0.0
    assert tracker.contingency((1, 4, -1)).delta_p == 0.0
    assert not tracker.relevant((1, -1, 5), theta=0.0)
    assert tracker.group_count() == 1


def test_shuffled_replay_is_order_invariant() -> None:
    rng = np.random.default_rng(1)
    events = []
    for g in range(120):
        sigs = [(1, 1, 1)] if rng.random() < 0.5 else []
        if rng.random() < 0.3:
            sigs.append((1, 2, 3))
        events.append((g, sigs, bool(rng.random() < 0.5)))
    t1 = EligibilityTracker(min_trials=2, smoothing=0.01)
    t2 = EligibilityTracker(min_trials=2, smoothing=0.01)
    for g, sigs, s in events:
        t1.observe_group(g, sigs, s)
    for g, sigs, s in events[::-1]:
        t2.observe_group(g, sigs, s)
    for sig in [(1, 1, 1), (1, 2, 3)]:
        c1, c2 = t1.contingency(sig), t2.contingency(sig)
        assert (c1.a, c1.b, c1.c, c1.d) == (c2.a, c2.b, c2.c, c2.d)


def test_query_feedback_flags_without_salience_change() -> None:
    tracker = EligibilityTracker(min_trials=2, smoothing=0.01)
    for g in range(10):
        tracker.observe_group(g, [(1, 1, 1)], success=(g < 5))
    before = tracker.contingency((1, 1, 1))
    tracker.apply_query_feedback([101, 102], reward=-1.0)
    after = tracker.contingency((1, 1, 1))
    assert before == after
    assert tracker.flagged_records == frozenset({101, 102})
    assert tracker.query_penalty(101) == 1
    tracker.apply_query_feedback([103], reward=1.0)
    assert 103 not in tracker.flagged_records


def _sequence_observations(store: EntityStore, items, order, context_vec, episode_id, reward=1.0):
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


def _run_sequence(agent, store, observations, learn):
    errors = []
    for o in observations:
        d = agent.process_observation(o, store, learn=learn)
        if d.ltm_error is not None:
            errors.append((d.ltm_error, d.wm_error, d.joint_error))
    return tuple(float(np.mean([e[i] for e in errors])) for i in range(3))


def test_agent_wm_memorization_trap() -> None:
    cfg = MemoryConfig(hdc_dim=512)
    store = EntityStore(embed_dim=32, seed=1)
    items = [store.create_entity(f"item_{i}", "item") for i in range(8)]
    ctx = np.ones(32, dtype=np.float32)
    agent = Agent(cfg, embed_dim=32, seed=2, wm_capacity=15)

    # Stable rule: cycle 0..7 and repeat.
    stable_order = list(range(8)) + [0]
    rng = np.random.default_rng(3)
    for ep in range(3):
        agent.start_episode(ep)
        obs = _sequence_observations(store, items, stable_order, ctx, ep)
        _run_sequence(agent, store, obs, learn=True)
    agent.start_episode(100)
    stable_seen = _run_sequence(
        agent, store, _sequence_observations(store, items, stable_order, ctx, 100), learn=False
    )

    # Different random permutations each episode: LTM accumulates conflicts,
    # while WM (capacity 32) retains only the last sequence and can echo it.
    rng = np.random.default_rng(3)
    random_orders = [list(rng.permutation(8)) for _ in range(3)]
    for ep, order in enumerate(random_orders):
        agent.start_episode(ep + 10)
        obs = _sequence_observations(store, items, order, ctx, ep + 10)
        _run_sequence(agent, store, obs, learn=True)
    random_order = random_orders[-1]
    agent.start_episode(200)
    random_seen = _run_sequence(
        agent, store, _sequence_observations(store, items, random_order, ctx, 200), learn=False
    )

    # Unseen random continuation: new transitions not in memory.
    unseen_order = list(rng.permutation(8))
    agent.start_episode(300)
    random_unseen = _run_sequence(
        agent, store, _sequence_observations(store, items, unseen_order, ctx, 300), learn=False
    )

    assert stable_seen[0] < 0.3  # LTM learned the stable rule
    assert stable_seen[1] < 0.3  # WM also predicts seen transitions
    assert random_seen[1] < 0.3  # WM echo memorized the last random sequence
    assert random_unseen[1] > 0.4  # WM cannot generalize the unseen random continuation
    assert random_unseen[0] > 0.4
    assert random_seen[1] < random_seen[0]
