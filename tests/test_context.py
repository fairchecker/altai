"""Milestone 1 acceptance tests for separate fast/slow contexts."""

import numpy as np

from src.context import ContextTracker, direct_context_state
from src.hdc_ops import hamming_similarity, random_bipolar


def test_fast_is_order_sensitive_slow_is_order_tolerant() -> None:
    rng = np.random.default_rng(0)
    dim = 512
    e1 = random_bipolar(rng, dim)
    e2 = random_bipolar(rng, dim)
    c1 = random_bipolar(rng, dim)
    c2 = random_bipolar(rng, dim)

    t = ContextTracker(dim, alpha_fast=0.6, alpha_slow=1.0, rho=3)
    t.reset(0)
    t.observe(e1, c1)
    state_12 = t.observe(e2, c2)

    t.reset(0)
    t.observe(e2, c2)
    state_21 = t.observe(e1, c1)

    fast_sim = float(hamming_similarity(state_12.fast_packed(), state_21.fast_packed()))
    slow_sim = float(hamming_similarity(state_12.slow_packed(), state_21.slow_packed()))
    assert slow_sim == 1.0  # alpha_slow=1 and no permutation -> exact same bundle
    assert fast_sim < 0.5  # permuted order breaks the bundle


def test_query_context_is_freshest_slow_token() -> None:
    rng = np.random.default_rng(1)
    dim = 256
    tracker = ContextTracker(dim, alpha_slow=0.5)
    e = random_bipolar(rng, dim)
    c_old = random_bipolar(rng, dim)
    c_query = random_bipolar(rng, dim)
    tracker.reset(1)
    tracker.observe(e, c_old)
    with_query = tracker.state(query_context=c_query)
    no_query = tracker.state()
    sim_with = float(hamming_similarity(with_query.slow_packed(), direct_context_state(c_query).slow_packed()))
    sim_without = float(hamming_similarity(no_query.slow_packed(), direct_context_state(c_query).slow_packed()))
    assert sim_with > sim_without


def test_reset_clears_history() -> None:
    rng = np.random.default_rng(2)
    t = ContextTracker(256)
    t.reset(0)
    t.observe(random_bipolar(rng, 256), random_bipolar(rng, 256))
    t.reset(1)
    assert not t._events
    state = t.state(query_context=random_bipolar(rng, 256))
    assert state.fast.shape == (256,)
