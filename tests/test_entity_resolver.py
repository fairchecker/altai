"""Stage A.5 D-4 tests for associative entity resolution."""

import numpy as np

from config import MemoryConfig
from src.context import direct_context_state
from src.entity_store import EntityStore, UNRESOLVED_ID
from src.entity_resolver import AssociativeEntityResolver
from src.hdc_ops import random_unit_vectors
from src.kv_memory import KVMemory
from src.relation_proposer import CandidateRelation, RelationType


def _candidate(rel, sid, vid, svec, vvec):
    return CandidateRelation(0, 0, 0, rel, sid, vid, svec, vvec, False, 0.0, False)


def _setup():
    store = EntityStore(embed_dim=64, seed=1)
    a, b = store.create_lookalike_pair("twin_a", "twin_b", "actor", target_cos=0.95)
    loc1 = store.create_entity("loc1", "location")
    loc2 = store.create_entity("loc2", "location")
    mem = KVMemory(MemoryConfig(hdc_dim=512), embed_dim=64, seed=2, max_slots_per_rel=100)
    cvec = random_unit_vectors(1, 64, seed=3)[0]
    ctx = direct_context_state(mem.projection.project_bits(cvec))
    mem.write(_candidate(RelationType.LOCATED_IN, a.entity_id, loc1.entity_id, a.latent_vec, loc1.latent_vec), ctx)
    mem.write(_candidate(RelationType.LOCATED_IN, b.entity_id, loc2.entity_id, b.latent_vec, loc2.latent_vec), ctx)
    resolver = AssociativeEntityResolver(store)
    return store, a, b, loc1, loc2, mem, ctx, resolver


def test_contextual_evidence_resolves_correct_twin():
    _, a, b, loc1, loc2, mem, ctx, resolver = _setup()
    ra = resolver.resolve(a.latent_vec, context=ctx, memory=mem, evidence={"location_vec": loc1.latent_vec})
    rb = resolver.resolve(b.latent_vec, context=ctx, memory=mem, evidence={"location_vec": loc2.latent_vec})
    assert ra.entity_id == a.entity_id and not ra.abstained
    assert rb.entity_id == b.entity_id and not rb.abstained


def test_no_associative_evidence_abstains():
    _, a, b, loc1, loc2, mem, ctx, resolver = _setup()
    r = resolver.resolve(a.latent_vec, context=ctx, memory=mem, evidence=None)
    assert r.entity_id == UNRESOLVED_ID and r.abstained
    assert r.associative_score == 0.0


def test_wrong_context_evidence_does_not_borrow_identity():
    _, a, b, loc1, loc2, mem, ctx, resolver = _setup()
    # Evidence that matches neither twin's stored association must not resolve.
    random_loc = random_unit_vectors(1, 64, seed=99)[0]
    r = resolver.resolve(b.latent_vec, context=ctx, memory=mem, evidence={"location_vec": random_loc})
    assert r.abstained and r.entity_id == UNRESOLVED_ID


def test_candidate_diagnostics_present():
    _, a, b, loc1, loc2, mem, ctx, resolver = _setup()
    r = resolver.resolve(a.latent_vec, context=ctx, memory=mem, evidence={"location_vec": loc1.latent_vec})
    assert len(r.candidates) >= 2
    assert all("perceptual_score" in c and "associative_score" in c for c in r.candidates)
    assert r.candidates[0]["entity_id"] == float(a.entity_id)


def test_deterministic_result():
    _, a, b, loc1, loc2, mem, ctx, resolver = _setup()
    r1 = resolver.resolve(a.latent_vec, context=ctx, memory=mem, evidence={"location_vec": loc1.latent_vec})
    r2 = resolver.resolve(a.latent_vec, context=ctx, memory=mem, evidence={"location_vec": loc1.latent_vec})
    assert r1.entity_id == r2.entity_id
    assert r1.confidence == r2.confidence


def test_empty_candidates_abstains():
    store = EntityStore(embed_dim=64, seed=9)
    mem = KVMemory(MemoryConfig(hdc_dim=512), embed_dim=64, seed=10, max_slots_per_rel=10)
    resolver = AssociativeEntityResolver(store)
    ctx = direct_context_state(np.ones(512, dtype=np.int8))
    r = resolver.resolve(np.ones(64, dtype=np.float32), context=ctx, memory=mem)
    assert r.abstained and r.entity_id == UNRESOLVED_ID


def test_invariant_safety_gate_rejects_perceptual_only_lookalike():
    _, a, b, loc1, loc2, mem, ctx, resolver = _setup()
    # Perceptual-only input with both twins present must abstain, even at cos .95.
    r = resolver.resolve(a.latent_vec, context=ctx, memory=mem, evidence={})
    assert r.abstained
