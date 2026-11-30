"""Persistent EntityStore separating perceptual vector similarity from entity identity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

UNRESOLVED_ID: int = -1


@dataclass(frozen=True)
class EntityRecord:
    """A persistent world entity with an explicit int64 ID and latent perceptual vector."""

    entity_id: int
    name: str
    category: str  # "actor", "location", "item", "hazard", "context"
    latent_vec: np.ndarray  # Unit-norm float32[embed_dim]
    lookalike_of: int = UNRESOLVED_ID


class EntityStore:
    """Manages persistent entity IDs and perceptual candidate lookup.

    Invariant 1: Perceptual similarity retrieves candidates only; it NEVER
    silently merges or resolves identity without explicit non-perceptual evidence.
    """

    def __init__(self, embed_dim: int = 128, seed: int = 42) -> None:
        self.embed_dim = embed_dim
        self._rng = np.random.default_rng(seed)
        self._next_id: int = 1
        self._entities: Dict[int, EntityRecord] = {}
        self._id_order: List[int] = []
        self._matrix_dirty: bool = True
        self._vec_matrix: Optional[np.ndarray] = None

    def _unit(self, vec: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vec))
        if norm < 1e-12:
            raise ValueError("Zero-norm entity vector is not allowed.")
        return (vec / norm).astype(np.float32)

    def create_entity(
        self,
        name: str,
        category: str,
        latent_vec: Optional[np.ndarray] = None,
        lookalike_of: int = UNRESOLVED_ID,
    ) -> EntityRecord:
        if latent_vec is None:
            raw = self._rng.standard_normal(self.embed_dim).astype(np.float32)
            vec = self._unit(raw)
        else:
            vec = self._unit(latent_vec)

        eid = self._next_id
        self._next_id += 1
        rec = EntityRecord(
            entity_id=eid,
            name=name,
            category=category,
            latent_vec=vec,
            lookalike_of=lookalike_of,
        )
        self._entities[eid] = rec
        self._id_order.append(eid)
        self._matrix_dirty = True
        return rec

    def create_lookalike_pair(
        self,
        name_a: str,
        name_b: str,
        category: str,
        target_cos: float = 0.92,
    ) -> Tuple[EntityRecord, EntityRecord]:
        """Create two distinct entities with controlled high cosine similarity."""
        if not (0.0 < target_cos < 0.999):
            raise ValueError("target_cos must lie in (0, 0.999).")
        v_a = self._unit(self._rng.standard_normal(self.embed_dim).astype(np.float32))
        orth = self._rng.standard_normal(self.embed_dim).astype(np.float32)
        orth = orth - float(np.dot(orth, v_a)) * v_a
        orth = self._unit(orth)
        v_b = self._unit(target_cos * v_a + np.sqrt(1.0 - target_cos**2) * orth)

        rec_a = self.create_entity(name=name_a, category=category, latent_vec=v_a)
        rec_b = self.create_entity(
            name=name_b,
            category=category,
            latent_vec=v_b,
            lookalike_of=rec_a.entity_id,
        )
        return rec_a, rec_b

    def get(self, entity_id: int) -> Optional[EntityRecord]:
        return self._entities.get(entity_id)

    def by_category(self, category: str) -> List[EntityRecord]:
        return [self._entities[eid] for eid in self._id_order if self._entities[eid].category == category]

    def __len__(self) -> int:
        return len(self._entities)

    def _ensure_matrix(self) -> np.ndarray:
        if self._matrix_dirty or self._vec_matrix is None:
            if not self._id_order:
                self._vec_matrix = np.zeros((0, self.embed_dim), dtype=np.float32)
            else:
                self._vec_matrix = np.stack(
                    [self._entities[eid].latent_vec for eid in self._id_order], axis=0
                )
            self._matrix_dirty = False
        return self._vec_matrix

    def match_candidates(
        self,
        obs_vec: np.ndarray,
        top_k: int = 3,
        category: Optional[str] = None,
    ) -> List[Tuple[int, float]]:
        """Return top-k perceptually similar entity IDs and cosine similarities."""
        if not self._id_order:
            return []
        q = self._unit(obs_vec)
        mat = self._ensure_matrix()
        sims = mat @ q
        pairs: List[Tuple[int, float]] = []
        for idx, eid in enumerate(self._id_order):
            if category is not None and self._entities[eid].category != category:
                continue
            pairs.append((eid, float(sims[idx])))
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]

    def resolve_identity(
        self,
        obs_vec: np.ndarray,
        explicit_id: int = UNRESOLVED_ID,
        confirmed_id: int = UNRESOLVED_ID,
    ) -> int:
        """Resolve persistent identity strictly from explicit or confirmed evidence.

        Perceptual similarity alone NEVER resolves identity.
        """
        del obs_vec  # Explicitly unused for identity resolution (Invariant 1).
        if explicit_id != UNRESOLVED_ID and explicit_id in self._entities:
            return explicit_id
        if confirmed_id != UNRESOLVED_ID and confirmed_id in self._entities:
            return confirmed_id
        return UNRESOLVED_ID