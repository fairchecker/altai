"""Milestone 1 acceptance tests for HDC primitives."""

import numpy as np

from src.hdc_ops import (
    SimHashProjection,
    bind,
    bundle,
    hamming_similarity,
    pack_bipolar,
    popcount,
    random_bipolar,
    random_unit_vectors,
    unpack_bipolar,
    _POPCOUNT_LUT,
)


def test_pack_unpack_roundtrip_2d() -> None:
    rng = np.random.default_rng(0)
    bits = random_bipolar(rng, 4096)
    words = pack_bipolar(bits)
    assert words.shape == (64,)
    assert np.array_equal(unpack_bipolar(words), bits)

    batch = rng.integers(0, 2, size=(3, 4096), dtype=np.int8) * 2 - 1
    assert np.array_equal(unpack_bipolar(pack_bipolar(batch)), batch)


def test_popcount_matches_lut() -> None:
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2**63, size=1000, dtype=np.uint64)
    got = popcount(x)
    u8 = x.view(np.uint8).reshape(-1, 8)
    expected = _POPCOUNT_LUT[u8].sum(axis=-1)
    assert np.array_equal(got.astype(np.uint64), expected.astype(np.uint64))


def test_hamming_similarity_extremes() -> None:
    rng = np.random.default_rng(2)
    a = random_bipolar(rng, 4096)
    b = random_bipolar(rng, 4096)
    assert abs(float(hamming_similarity(pack_bipolar(a), pack_bipolar(a))) - 1.0) < 1e-12
    assert abs(float(hamming_similarity(pack_bipolar(a), pack_bipolar(-a))) + 1.0) < 1e-12
    assert abs(float(hamming_similarity(pack_bipolar(a), pack_bipolar(b)))) < 0.08


def test_bundle_order_invariance_and_tie_breaker() -> None:
    rng = np.random.default_rng(3)
    vecs = np.stack([random_bipolar(rng, 512) for _ in range(7)])
    weights = rng.uniform(0.1, 1.0, size=7)
    b1 = bundle(vecs, weights)
    perm = rng.permutation(7)
    b2 = bundle(vecs[perm], weights[perm])
    assert np.array_equal(b1, b2)

    # Exact tie between a and -a must be resolved deterministically from inputs.
    a = random_bipolar(rng, 512)
    tie = bundle(np.stack([a, -a]), np.array([1.0, 1.0]))
    tie2 = bundle(np.stack([a, -a]), np.array([1.0, 1.0]))
    assert np.array_equal(tie, tie2)
    assert not np.array_equal(tie, np.ones(512, dtype=np.int8))

    # Slightly favouring one input must recover it, and weights participate
    # in the tie-break hash (different weights -> potentially different ties).
    assert np.array_equal(bundle(np.stack([a, -a]), np.array([1.01, 1.0])), a)
    assert np.array_equal(bundle(np.stack([a, -a]), np.array([1.0, 1.01])), -a)


def test_binding_is_involutive() -> None:
    rng = np.random.default_rng(4)
    a = pack_bipolar(random_bipolar(rng, 256))
    b = pack_bipolar(random_bipolar(rng, 256))
    assert np.array_equal(bind(bind(a, b), b), a)


def test_simhash_calibration_preserves_angles() -> None:
    vecs = random_unit_vectors(4096, 128, seed=5)
    proj = SimHashProjection(embed_dim=128, hdc_dim=4096, seed=6)
    report = proj.calibrate(vecs, n_pairs=4096, seed=7)
    # +-1 bit means have std 1/sqrt(n); with n=4096 the max deviation is ~5 sigma.
    assert report.bit_balance_rms < 0.04
    assert report.bit_balance_max_dev < 0.12
    assert report.mean_abs_cross_bit_corr < 0.08
    assert report.angular_mae < 0.05

    # A near-duplicate pair must map to nearly identical bits.
    q = vecs[0] + 0.02 * vecs[1]
    q /= np.linalg.norm(q)
    sim = float(hamming_similarity(proj.project(vecs[0]), proj.project(q)))
    assert sim > 0.9
