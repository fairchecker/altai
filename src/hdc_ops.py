"""Milestone 1: bipolar HDC primitives, packed uint64 arena, SimHash projection.

Design constraints from spec v5.1:
  * D-bit bipolar vectors are stored as packed uint64 words (D must be a
    multiple of 64).  D=4096 -> 64 words = 512 B/vector.
  * Bundling ties are broken deterministically from a hash of the *sorted*
    packed inputs and their weights; no shared b0 vector exists.
  * SimHash R is frozen, row-L2-normalized, generated once from a seed and
    validated (bit balance, cross-bit correlation, angular-similarity MAE)
    rather than trained online.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:  # numpy >= 2.0
    _HAS_BITWISE_COUNT = hasattr(np, "bitwise_count")
except Exception:  # pragma: no cover - very old numpy
    _HAS_BITWISE_COUNT = False

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _require_dim(hdc_dim: int) -> None:
    if hdc_dim <= 0 or hdc_dim % 64 != 0:
        raise ValueError(f"hdc_dim must be a positive multiple of 64, got {hdc_dim}")


def random_bipolar(rng: np.random.Generator, hdc_dim: int) -> np.ndarray:
    """Return a random +-1 int8 vector of length hdc_dim."""
    _require_dim(hdc_dim)
    return rng.integers(0, 2, size=hdc_dim, dtype=np.int8) * 2 - 1


# ---------------------------------------------------------------------------
# Packing / popcount
# ---------------------------------------------------------------------------

def pack_bipolar(bits: np.ndarray) -> np.ndarray:
    """Pack a +-1 or 0/1 array into uint64 words (LSB-first per byte).

    Accepts shape [..., D] and returns [..., D//64].
    """
    arr = np.asarray(bits)
    if arr.shape[-1] % 64 != 0:
        raise ValueError("last dimension must be a multiple of 64")
    raw = (arr > 0).astype(np.uint8)
    packed_u8 = np.packbits(raw, axis=-1, bitorder="little")
    return np.ascontiguousarray(packed_u8).view(np.uint64)


def unpack_bipolar(words: np.ndarray) -> np.ndarray:
    """Unpack uint64 words into +-1 int8 bits."""
    words = np.ascontiguousarray(words)
    raw = np.unpackbits(words.view(np.uint8), axis=-1, bitorder="little")
    return raw.astype(np.int8) * 2 - 1


def popcount(x: np.ndarray) -> np.ndarray:
    """Population count of uint64 values, with a LUT fallback for < 2.0 numpy."""
    arr = np.ascontiguousarray(x, dtype=np.uint64)
    if _HAS_BITWISE_COUNT:
        return np.bitwise_count(arr)
    u8 = arr.view(np.uint8)
    return _POPCOUNT_LUT[u8].reshape(*arr.shape, 8).sum(axis=-1).astype(np.uint64)


def hamming_similarity(
    a: np.ndarray,
    b: np.ndarray,
    hdc_dim: Optional[int] = None,
) -> np.ndarray:
    """Bipolar similarity in [-1, 1] between packed vectors.

    a: [..., D//64], b: [D//64] or broadcastable.  Result shape is the
    broadcast of the leading dimensions.
    """
    a = np.asarray(a, dtype=np.uint64)
    b = np.asarray(b, dtype=np.uint64)
    if hdc_dim is None:
        hdc_dim = int(a.shape[-1] * 64)
    pc = popcount(np.bitwise_xor(a, b)).sum(axis=-1)
    return 1.0 - 2.0 * pc.astype(np.float64) / float(hdc_dim)


def bit_agreement(a: np.ndarray, b: np.ndarray, hdc_dim: Optional[int] = None) -> np.ndarray:
    """Raw agreement probability in [0, 1] (identical -> 1)."""
    return (hamming_similarity(a, b, hdc_dim) + 1.0) / 2.0


# ---------------------------------------------------------------------------
# Bipolar algebra
# ---------------------------------------------------------------------------

def bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise binding of packed bipolar vectors (XOR)."""
    return np.bitwise_xor(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64))


def bind_bits(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise binding of +-1 vector arrays."""
    return (np.asarray(a, dtype=np.int8) * np.asarray(b, dtype=np.int8)).astype(np.int8)


def permute_bits(bits: np.ndarray, shift: int) -> np.ndarray:
    """Cyclic permutation rho^shift of a +-1 bit vector (left roll)."""
    return np.roll(np.asarray(bits, dtype=np.int8), int(shift), axis=-1)


def permute_packed(words: np.ndarray, shift: int, hdc_dim: Optional[int] = None) -> np.ndarray:
    """Cyclic permutation of packed vectors; returns packed uint64 of same shape."""
    words = np.asarray(words, dtype=np.uint64)
    if hdc_dim is None:
        hdc_dim = int(words.shape[-1] * 64)
    shift = int(shift) % hdc_dim
    if shift == 0:
        return words.copy()
    unpacked = unpack_bipolar(words)
    return pack_bipolar(np.roll(unpacked, shift, axis=-1))


def _tie_seed_from_packed_inputs(
    rows: Sequence[np.ndarray],
    weights: Sequence[float],
) -> int:
    """Deterministic seed from sorted (packed row, weight) pairs."""
    pairs: List[Tuple[bytes, bytes]] = []
    for row, w in zip(rows, weights):
        pairs.append(
            (
                np.ascontiguousarray(row, dtype=np.uint64).tobytes(),
                np.float64(w).tobytes(),
            )
        )
    pairs.sort(key=lambda p: (p[0], p[1]))
    h = hashlib.blake2b(digest_size=32)
    for row_bytes, weight_bytes in pairs:
        h.update(row_bytes)
        h.update(weight_bytes)
    return int.from_bytes(h.digest()[:8], "little", signed=False)


def bundle(
    vectors: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    hdc_dim: Optional[int] = None,
) -> np.ndarray:
    """Weighted majority bundle of +-1 vectors with a hash tie-breaker.

    vectors: [n, D] int8 (+-1). weights: [n] or None (uniform).
    Ties are broken bitwise from a deterministic hash of the sorted packed
    inputs and their weights, so the result is independent of input order and
    carries no shared bias vector.
    """
    vecs = np.asarray(vectors, dtype=np.int8)
    if vecs.ndim != 2:
        raise ValueError("vectors must be 2-D [n, D]")
    if vecs.shape[1] % 64 != 0:
        raise ValueError("D must be a multiple of 64")
    n, dim = vecs.shape
    if hdc_dim is not None and hdc_dim != dim:
        raise ValueError(f"hdc_dim mismatch: {hdc_dim} vs {dim}")
    if n == 0:
        raise ValueError("cannot bundle zero vectors")

    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).reshape(-1)
        if w.shape[0] != n:
            raise ValueError("weights length must equal number of vectors")

    votes = w @ vecs.astype(np.float64)
    out = np.where(votes > 1e-9, 1, -1).astype(np.int8)
    ties = np.abs(votes) <= 1e-9
    if bool(np.any(ties)):
        packed_rows = [pack_bipolar(v) for v in vecs]
        seed = _tie_seed_from_packed_inputs(packed_rows, w)
        tie_bits = random_bipolar(np.random.default_rng(seed), dim)
        out[ties] = tie_bits[ties]
    return out


def bundle_packed(
    packed_rows: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    hdc_dim: Optional[int] = None,
) -> np.ndarray:
    """Convenience wrapper: bundle packed rows and return one packed vector."""
    rows = unpack_bipolar(packed_rows)
    return pack_bipolar(bundle(rows, weights, hdc_dim=hdc_dim))


# ---------------------------------------------------------------------------
# SimHash projection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SimHashCalibration:
    bit_balance_rms: float
    bit_balance_max_dev: float
    mean_abs_cross_bit_corr: float
    angular_mae: float
    n_pairs: int


class SimHashProjection:
    """Frozen L2-normalized SimHash projection z -> sign(R z) -> packed bits."""

    def __init__(self, embed_dim: int, hdc_dim: int, seed: int = 0) -> None:
        _require_dim(hdc_dim)
        self.embed_dim = int(embed_dim)
        self.hdc_dim = int(hdc_dim)
        rng = np.random.default_rng(seed)
        r = rng.standard_normal((hdc_dim, embed_dim), dtype=np.float64)
        # Row-L2-normalize so that each bit has unit variance for ||z||=1.
        r /= np.maximum(np.linalg.norm(r, axis=1, keepdims=True), 1e-12)
        self._R = r.astype(np.float32)
        self._frozen = True

    @property
    def matrix(self) -> np.ndarray:
        return self._R

    def _normalize(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64).reshape(-1)
        if z.shape[0] != self.embed_dim:
            raise ValueError(f"expected embed_dim={self.embed_dim}, got {z.shape[0]}")
        n = float(np.linalg.norm(z))
        if n < 1e-12:
            raise ValueError("cannot hash the zero vector")
        return z / n

    def project_bits(self, z: np.ndarray) -> np.ndarray:
        proj = self._R @ self._normalize(z)
        return np.where(proj >= 0.0, 1, -1).astype(np.int8)

    def project(self, z: np.ndarray) -> np.ndarray:
        return pack_bipolar(self.project_bits(z))

    def project_batch(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=np.float64)
        if z.ndim == 1:
            return self.project(z)
        norms = np.linalg.norm(z, axis=1, keepdims=True)
        if np.any(norms < 1e-12):
            raise ValueError("cannot hash zero vectors")
        proj = (z / norms) @ self._R.T
        bits = np.where(proj >= 0.0, 1, -1).astype(np.int8)
        return pack_bipolar(bits)

    @staticmethod
    def theoretical_similarity(cos_theta: np.ndarray) -> np.ndarray:
        cos_theta = np.clip(np.asarray(cos_theta, dtype=np.float64), -1.0, 1.0)
        return 1.0 - 2.0 * np.arccos(cos_theta) / np.pi

    def calibrate(
        self,
        calibration_vectors: np.ndarray,
        n_pairs: int = 4096,
        seed: int = 0,
    ) -> SimHashCalibration:
        """Measure bit balance, cross-bit correlation, and angular MAE.

        calibration_vectors: [m, embed_dim] unit- or arbitrary-norm vectors.
        Pairs are random pairs of calibration vectors; measured bit agreement
        is compared with 1 - arccos(cos)/pi.
        """
        vectors = np.asarray(calibration_vectors, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[1] != self.embed_dim:
            raise ValueError("calibration_vectors must be [m, embed_dim]")
        if vectors.shape[0] < 2:
            raise ValueError("need at least two calibration vectors")
        bits = np.where(
            (vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12))
            @ self._R.T
            >= 0.0,
            1,
            -1,
        ).astype(np.int8)

        balance = np.abs(bits.mean(axis=0))
        max_dev = float(balance.max())

        rng = np.random.default_rng(seed)
        idx_a = rng.integers(0, bits.shape[0], size=n_pairs)
        idx_b = rng.integers(0, bits.shape[0], size=n_pairs)
        pair_bits_a = bits[idx_a].astype(np.float64)
        pair_bits_b = bits[idx_b].astype(np.float64)
        measured = (pair_bits_a * pair_bits_b).mean(axis=1)

        unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        cos = np.sum(unit[idx_a] * unit[idx_b], axis=1)
        theoretical = self.theoretical_similarity(cos)
        angular_mae = float(np.mean(np.abs(measured - theoretical)))

        # Cross-bit correlation on a deterministic subset of bit pairs.
        m = min(256, self.hdc_dim)
        sub = bits[:, :m].astype(np.float64)
        corr = np.corrcoef(sub, rowvar=False)
        off = corr[~np.eye(m, dtype=bool)]
        mean_abs_corr = float(np.nanmean(np.abs(off))) if off.size else 0.0

        return SimHashCalibration(
            bit_balance_rms=float(np.sqrt(np.mean(balance**2))),
            bit_balance_max_dev=max_dev,
            mean_abs_cross_bit_corr=mean_abs_corr,
            angular_mae=angular_mae,
            n_pairs=int(n_pairs),
        )


def random_unit_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim), dtype=np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def benefit_direction(vectors: Iterable[np.ndarray]) -> np.ndarray:
    """Utility used by tests/report: return the bundle of the given vectors."""
    return bundle(np.stack([np.asarray(v, dtype=np.int8) for v in vectors], axis=0))
