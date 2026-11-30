# Project Specification (v5.1 — Implementation-Ready): HDC-KV Adaptive Associative Intelligence

## 1. Objective & Architectural Invariants

Build a modular, falsifiable associative intelligence architecture targeting a **stateful world-simulation agent environment** (entities, locations, items, actions, contextual rules, exceptions, and delayed consequences). The architecture separates **frozen calibrated perception**, **persistent entity identity**, **relation-partitioned factored associative memory**, **dual pragmatic/epistemic working-memory gating**, and **idempotent offline sleep consolidation**.

*Research Stage Clarification:* Milestones 0–4 operate in **Stage A (Oracle-Assisted Associative Learning)** where `WorldSimEnv` provides structured events to `RelationProposer` so memory formation, retrieval, credit assignment, and consolidation can be isolated and falsified. Autonomous relation discovery from raw pixels/text is **Stage B** (out of scope for Phase 1).

### Non-Negotiable Invariants

1. **Separation of Similarity, Identity, and Association:** Perceptual vector similarity is used *only* to retrieve candidate entities or candidate memory slots. High vector similarity NEVER implies identical entity identity, NEVER merges null-ID (`-1`) entities, and imposes zero geometric constraint between a Key and its Value.
2. **Strictly Frozen Online Perception:** During online operation, sensory encoders, SimHash projection matrices $R$, and all normalization/dropout layers are strictly frozen. Zero gradients flow into perception online.
3. **Calibrated, Unbiased HDC Geometry:**
   * Continuous embeddings $z_t \in \mathbb{R}^d$ pass through a frozen L2-normalized SimHash projection $R \in \mathbb{R}^{D \times d}$ before binarization, validated on a calibration set for bit balance, cross-bit correlation, and MAE against theoretical angular similarity.
   * Bundling tie-breakers are derived deterministically from a hash of the sorted packed inputs **and their weights** (never a single shared vector $b_0$).
4. **Relation-Partitioned Keys (Option A — Locked):** Because memory is partitioned by `rel_id`, `content_key = h_subject` directly within partition $\mathcal{M}_r$ (no redundant relation binding inside the partition). The Relation Role Codebook is reserved strictly for cross-relation or composite operations.
5. **Separate Fast & Slow Contexts:** Order-sensitive fast context ($c^{\text{fast}}_t$, with permutation $\rho$) and recency-weighted, order-tolerant slow situational context ($c^{\text{slow}}_t$, without $\rho$) are stored and scored separately.
6. **No Stage 1 Truncation in Exact Retrieval:** In `ExactPackedBackend`, joint content-and-context scoring evaluates all active slots in $\mathcal{M}_r$.
7. **Separated LTM, WM, and Joint Diagnostics:** Online prediction tracks $\delta^{\text{LTM}}_t$, $\delta^{\text{WM}}_t$, and $\delta^{\text{LTM+WM}}_t$ separately with explicit source provenance (`LTM` vs `WM`).
8. **Separated Task Utility, Factual Validation, and Outcome Valence:**
   * World-event valence ($R^{\text{world}}_t$, e.g., `Action -> Hazard`) drives salience $|R^{\text{world}}_t|$ and stores signed valence (`pos_ev` / `neg_ev`).
   * Query-answer task feedback ($R^{\text{query}}_t \in \{+1, 0, -1\}$) NEVER feeds into `|R|` pragmatic capture; a `-1` query penalty flags the contributing retrieved record(s) for factual examination/contradiction rather than strengthening them.
9. **Epoch-Watermarked Idempotent Consolidation:** Retry-idempotency (re-running `sleep(epoch)` on the same epoch is a strict no-op) is explicitly separated from temporal decay (advancing to `epoch + 1` applies decay once).
10. **Empirical Falsifiability:** Every mechanism has an explicit baseline comparison and removal criterion (Section 6).

---

## 2. Tech Stack, Target Workload & Memory Budget

* **Phase 1 (Milestones 0–4):** Python 3.11+, NumPy ($\ge 1.26$, using `np.bitwise_count` with LUT fallback), PyTorch, `pytest`.
* **Phase 2 (Optional Track B):** C++20 strict zero-allocation runtime with SIMD/CUDA `XOR + POPCNT` kernels and optional BitNet `b1.58` / INT8 encoder.
* **Arena Budget ($D = 4096$, $512\text{ B}$ per vector):**
  * 4 packed vectors (`content_key`, `c_fast`, `c_slow`, `value`) = $2{,}048\text{ B}$ + $160\text{ B}$ aligned metadata/links = **$2{,}208\text{ B}$/slot**.
  * $100{,}000$ slots = **$220.8\text{ MB}$** ($\approx 210.6\text{ MiB}$); full configured capacity ($6 \times 20{,}000 = 120{,}000$ slots) = **$264.96\text{ MB}$**, excluding auxiliary structures (`EntityStore`, reverse-link maps, graduation provenance, WM buffer, scratch buffers).

---

## 3. Repository Structure

```
hdc_kv_agent/
├── config.py                  # M0: Calibrated hyperparameters, ablation flags, seeds
├── src/
│   ├── entity_store.py        # M0: Persistent EntityStore (int64 IDs, perceptual lookup != merge)
│   ├── relation_proposer.py   # M0: Stage A oracle-assisted WorldEvent -> CandidateRelation parser
│   ├── world_sim.py           # M0: Stateful WorldSimEnv, 2x2 Sim-vs-Assoc, delayed queries (+1/0/-1)
│   ├── baselines.py           # M0: PlainKNN, TripleBound, NoContext, FIFO + Abstention evaluator
│   ├── hdc_ops.py             # M1: Bipolar ops, weighted input-hash tie-breaker, uint64 pack, SimHash
│   ├── context.py             # M1: Separate c_fast (permuted) and c_slow (recency-weighted, no rho)
│   ├── index_backend.py       # M1: RelationPartitionedExactBackend (+ Opt Track A: LSH / HNSW)
│   ├── kv_memory.py           # M1: Factored SoA arena, generational handles, calibrated abstention, hops
│   ├── temporal_processor.py  # M2: Separate delta_LTM / delta_WM / delta_Joint, bounded epistemic EMA
│   ├── eligibility.py         # M2: Trial-scoped Delta-P contingency, separated pragmatic/epistemic write
│   ├── consolidation.py       # M3: Epoch-watermarked decay, identity+validity contradiction, graduation
│   ├── plasticity_gate.py     # M4: HeuristicGate + Shadow-Buffer LOO Supervised MLP (+ opt REINFORCE)
│   └── agent.py               # End-to-end online loop, abstention decision policy, shadow logger
└── tests/
    ├── test_world_sim.py      # M0
    ├── test_hdc_ops.py        # M1
    ├── test_context.py        # M1
    ├── test_kv_memory.py      # M1
    ├── test_credit.py         # M2
    ├── test_consolidation.py  # M3
    └── test_gate_ablations.py # M4
```

---

## 4. v5.1 Critical Contract Locks (Amendments to v5)

1. **Relation-Partitioned Content Key (Option A):** `content_key = h_subject` inside partition $\mathcal{M}_r$. Querying partition $r$ compares $s(h_{\text{subj}}, k^{\text{cont}}_i)$ directly.
2. **Explicit Abstention Policy (`DecisionPolicy`):**
   Query responses return `(answer_id, confidence, abstained: bool)`. The agent answers iff:
   $$\text{sim\_confidence} > \tau_p \;\land\; \text{ambiguity\_margin} > \tau_m \;\land\; \text{reliability} > \tau_r$$
   Otherwise it abstains (`reward = 0.0`). Thresholds $(\tau_p, \tau_m, \tau_r)$ are calibrated on held-out validation episodes and evaluated via **risk-coverage curves**.
3. **Calibrated Multi-Hop Confidence:** Multi-hop propagation multiplies calibrated step correctness probability $P(\text{correct}_m \mid \text{retrieval features}) \cdot \gamma_{\text{hop}}$ rather than raw uncalibrated $S_{(1)}$.
4. **Identity & Temporal-Validity Contradictions:** For single-valued relations, a contradiction requires matching non-null `(subject_id, rel_id)`, different non-null `value_id`, compatible `c_slow`, and **overlapping temporal validity** (`valid_from <= t <= valid_until`). Sequential world state transitions (`Home -> Festival`) set `valid_until = step_t` (superseded) rather than flagging a factual contradiction.
5. **Separated LTM vs WM Epistemic Progress:** Track $\delta^{\text{LTM}}_t$, $\delta^{\text{WM}}_t$, and $\delta^{\text{LTM+WM}}_t$ separately. Epistemic learning progress requires error reduction on subsequent/held-out occurrences rather than immediate WM echo, explicitly tested against a "temporary random-sequence memorization + unseen continuation" benchmark.
6. **Independent-Trial $\Delta P$ Contingency:** Each independent episode or non-overlapping event window counts as **at most one** statistical trial $(A, B, C, D)$ per signature $g$, preventing multiple traces from the same event from inflating $\widehat{\Delta P}_g = \hat{P}(S \mid g) - \hat{P}(S \mid \neg g)$. Unresolved sentinel `event_group_id = -1` never matches for relevance.
7. **Consolidation Epoch Watermarks:** `Consolidator` tracks `last_consolidated_episode_id` and `last_decay_epoch`. Calling `sleep(epoch)` with `epoch <= last_decay_epoch` is a strict no-op (retry-idempotent). Advancing `epoch` applies reliability-modulated decay once and idempotently graduates qualifying `(rel_id, subject_id, value_id)` groups while retaining contributing `record_id` provenance so invalidated episodes can revoke semantic support.

---

## 5. Incremental Build Plan

* **Milestone 0 (Current):** `config.py`, `entity_store.py`, `relation_proposer.py`, `world_sim.py`, `baselines.py`, `test_world_sim.py`.
* **Milestone 1:** `hdc_ops.py`, `context.py`, `index_backend.py`, `kv_memory.py` + drift sweep, 200-contexts/key, 2×2 pass, generational safety, calibrated abstention.
* **Milestone 2:** `temporal_processor.py`, `eligibility.py`, `agent.py` + 4-regime epistemic test (including WM-memorization trap), trial-scoped $\Delta P$ distractor test, shuffled replay.
* **Milestone 3:** `consolidation.py` + epoch-watermarked idempotency, rare survival + contradiction invalidation, semantic graduation & exception override.
* **Milestone 4:** `plasticity_gate.py` + shadow-buffer LOO supervised MLP (using common reference $\mathcal{M}_{-t}$), 10-seed paired bootstrap CIs & matched-budget ablations.
* **Optional Tracks A & B:** Bit-sampling LSH / Binary HNSW ($N > 10^5$); frozen BitNet `b1.58` encoder & C++20 zero-allocation port.

---

## 6. Explicit Falsification & Mechanism Removal Criteria

| Mechanism | Baselines Compared Against | Removal / Simplification Trigger |
| :--- | :--- | :--- |
| **Factored Content + Context Keys** | `TripleBoundMemory` | Fails to beat `TripleBoundMemory` by $\ge 15$ pts at $45\%$ context flips or 200-contexts/key |
| **Separate `c_fast` + `c_slow`** | Single-vector `c_slow` only | `c_fast` adds $< 2\%$ accuracy on order-sensitive queries while costing $+512\text{ B/slot}$ |
| **Strength Prior ($\omega_w > 0$)** | $\omega_w = 0$ | Hurts Precision@k on rare or contradictory queries without improving overall F1 |
| **$\Delta P$ Contingency Filter** | Eligibility decay + $\psi_{\text{rel}}$ only | Fails to improve distractor rejection by $\ge 20$ pts on equal-recency adversarial distractors |
| **Epistemic Learning Progress** | Pragmatic-only capture | Fails to reject WM-memorized random continuations or hold $< 5\%$ pollution on random-order noise |
| **Episodic-to-Semantic Graduation** | Episodic memory only | Fails to improve unseen-context query recall by $\ge 20$ pts, or degrades exception recall by $> 5$ pts |
| **LOO Supervised `PlasticityGateMLP`** | `HeuristicGate` & `RateMatchedRandom` | Fails to beat `HeuristicGate` with a statistically significant 95% CI across 10 seeds $\implies$ delete MLP |
| **REINFORCE Gate Training** | `LOOSupervisedMLP` | Lower F1 or higher seed variance than supervised LOO $\implies$ delete REINFORCE |