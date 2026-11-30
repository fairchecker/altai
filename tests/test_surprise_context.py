"""Stage A.5 D-5 tests for surprise-gated c_slow."""

import numpy as np

from src.context import ContextState
from src.hdc_ops import hamming_similarity, pack_bipolar, random_bipolar
from src.surprise_context import SurpriseGatedContextTracker


def _bits(rng, dim):
    return rng.integers(0, 2, size=dim, dtype=np.int8) * 2 - 1


def test_in_scene_noise_is_smoothed():
    rng = np.random.default_rng(0)
    dim = 512
    base = _bits(rng, dim)
    tracker = SurpriseGatedContextTracker(dim)
    tracker.reset(0)
    event = _bits(rng, dim)
    sims = []
    for _ in range(12):
        noisy = base.copy()
        mask = rng.random(dim) < 0.15
        noisy[mask] *= -1
        state = tracker.observe(event, noisy)
        sims.append(float(hamming_similarity(state.slow_packed(), pack_bipolar(base), dim)))
    assert float(np.mean(sims[-5:])) >= 0.55


def test_scene_cut_resets_within_one_step():
    rng = np.random.default_rng(1)
    dim = 512
    a = _bits(rng, dim)
    b = _bits(rng, dim)
    tracker = SurpriseGatedContextTracker(dim)
    tracker.reset(0)
    for _ in range(5):
        tracker.observe(_bits(rng, dim), a)
    assert not tracker.scene_cut(a)
    assert tracker.scene_cut(b)
    state = tracker.observe(_bits(rng, dim), b)
    assert tracker.last_gate >= 0.5
    sim = float(hamming_similarity(state.slow_packed(), pack_bipolar(b), dim))
    assert sim >= 0.85


def test_query_preview_does_not_mutate_accumulator():
    rng = np.random.default_rng(2)
    dim = 512
    tracker = SurpriseGatedContextTracker(dim)
    tracker.reset(0)
    tracker.observe(_bits(rng, dim), _bits(rng, dim))
    before = tracker._g.copy()
    tracker.state(query_context=_bits(rng, dim))
    assert np.array_equal(before, tracker._g)


def test_reset_and_determinism():
    rng = np.random.default_rng(3)
    dim = 512
    t1 = SurpriseGatedContextTracker(dim)
    t2 = SurpriseGatedContextTracker(dim)
    t1.reset(7)
    t2.reset(7)
    for _ in range(3):
        e = _bits(rng, dim)
        c = _bits(rng, dim)
        s1 = t1.observe(e, c)
        s2 = t2.observe(e, c)
        assert np.array_equal(s1.fast, s2.fast)
        assert np.array_equal(s1.slow, s2.slow)
    t1.reset(8)
    assert np.all(t1._g == 0)


def test_fast_channel_is_order_sensitive():
    rng = np.random.default_rng(4)
    dim = 512
    e1, e2 = _bits(rng, dim), _bits(rng, dim)
    c = _bits(rng, dim)
    t1 = SurpriseGatedContextTracker(dim)
    t2 = SurpriseGatedContextTracker(dim)
    t1.reset(0)
    t2.reset(0)
    t1.observe(e1, c)
    t1.observe(e2, c)
    t2.observe(e2, c)
    t2.observe(e1, c)
    assert float(hamming_similarity(t1.state().fast_packed(), t2.state().fast_packed())) < 0.5


def test_zero_tie_is_deterministic_and_episode_dependent():
    dim = 512
    t1 = SurpriseGatedContextTracker(dim)
    t1.reset(1)
    t2 = SurpriseGatedContextTracker(dim)
    t2.reset(2)
    z = np.zeros(dim, dtype=np.float32)
    t1._g = z
    t2._g = z.copy()
    b1 = t1._sign(t1._g)
    b2 = t1._sign(t1._g)
    b3 = t2._sign(t2._g)
    assert np.array_equal(b1, b2)
    assert not np.array_equal(b1, b3)
