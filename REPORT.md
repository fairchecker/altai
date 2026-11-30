# HDC-KV Adaptive Associative Intelligence — M0–M4 Report

Repository: `/home/bob/Documents/Code/altai`  
Specification: `hdc_kv_adaptive_associative_intelligence_spec_v5_1.md` (v5.1)  
Status: **M0–M4 implemented; 51 pytest tests pass; all experiments are reproducible with the commands in “Run and artifacts”.**

---

## 1. Summary

| Milestone | Status | Main measured result |
|---|---|---|
| **M0** | Complete | 6/6 tests; 2×2: every baseline passes A/C/D and fails B (pass rate 0.0); TripleBound on the contextual episode: mean reward **1.000** |
| **M1** | Complete | KVMemory 2×2 pass rate **1.00** in every quadrant; SimHash angular MAE **0.0125**; arena **2118 B/slot** ≤ 2208; generational safety all checks true |
| **M2** | Complete | True-cause ΔP **0.810** vs distractor **0.018**; random-seen WM echo error **0.105** vs LTM **0.484**; random-unseen WM **0.659**; WorldSim queries **12/12** |
| **M3** | Complete | Repeated `sleep(1)` is bit-identical; a rare record survives 20 epochs while a common one is pruned; graduation adds **+70 pp** unseen-context recall with exception recall **1.00**; fact revocation works |
| **M4** | Complete | ShadowMLP F1 **0.567** vs Heuristic **0.341**, paired bootstrap 95% CI **[0.153, 0.304]** → MLP stays; REINFORCE F1 **0.021**, Δ vs ShadowMLP CI **[-0.633, -0.455]** → removed from the architecture |

Main negative result: the falsification criterion **“Factored Content + Context Keys beats TripleBound by ≥15 pp at 200 contexts/key or 45% context flips” is not supported** by the implemented benchmarks (see §4.4, §4.8 and §8). The mechanism is retained because of identity gating (quadrant B: 100% vs 0% for every baseline), but there is no evidence for a 200-context advantage.

---

## 2. Environment, structure, git

### 2.1 Environment

| Component | Version |
|---|---|
| Python | 3.13.5 |
| NumPy | 2.5.4 (`np.bitwise_count` available) |
| PyTorch | 2.11.0+cu128 (CPU mode for MLP; CUDA not required) |
| pytest | 9.2.0 |
| scipy | 1.18.1 (installed, but not used by the final code) |

Interpreter used: `/root/.venv-wsp/bin/python` (the system Python did not have NumPy). Clean setup:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

`requirements.txt`: `numpy>=1.26`, `torch>=2.2`, `pytest>=8`.

### 2.2 Repository layout

```text
config.py                  # SimConfig, AbstentionConfig, MemoryConfig
src/
  entity_store.py          # M0: int64 identity, perceptual lookup != merge
  relation_proposer.py     # M0: Stage A WorldEvent -> CandidateRelation
  world_sim.py             # M0: WorldSimEnv, 2x2, contextual and hazard episodes
  baselines.py             # M0: PlainKNN, NoContext, TripleBound, FIFO + evaluator
  hdc_ops.py               # M1: packed bipolar ops, weighted bundle, SimHash
  context.py               # M1: c_fast (permuted) / c_slow (order-tolerant)
  index_backend.py         # M1: relation-partitioned exact packed arena
  kv_memory.py             # M1: SoA KV, handles, calibrated abstention, multi-hop
  temporal_processor.py    # M2: LTM/WM/joint EMAs, online + held-out
  eligibility.py           # M2: trial-scoped Delta-P, pragmatic/epistemic split
  agent.py                 # M2: online loop, WM, query feedback, gate hook
  consolidation.py         # M3: epochs, decay, contradictions, graduation
  plasticity_gate.py       # M4: Heuristic, RateMatchedRandom, ShadowMLP, REINFORCE
tests/                     # 51 tests
experiments/run_m0..m4.py  # reproducible experiments
reports/m0..m4_results.json# raw measured results
pytest.ini
requirements.txt
REPORT.md                  # this file
```

### 2.3 Git

The repository starts with the original artifacts, then each milestone is a separate branch with a tag:

```text
main
├── milestone-0  tag m0
├── milestone-1  tag m1
├── milestone-2  tag m2
├── milestone-3  tag m3
└── milestone-4  tag m4
```

Each milestone was merged into `main` with `--no-ff`; history retains separate M1–M4 commits and a separate commit with the expanded M1 experiments. The final report/audit work is also on `main`, tagged `final`.

---

## 3. Milestone 0 — environment, entities, oracle parser, baselines

### 3.1 What was built

- The original flat files were renamed into the specification layout: `project_configuration.py → config.py`, `persistent_entity_store.py → src/entity_store.py`, `stage_a_oracle_assisted_relation_proposer.py → src/relation_proposer.py`, `stateful_worldsim_environment.py → src/world_sim.py`, `milestone_0_baselines_and_evaluator.py → src/baselines.py`, `milestone_0_pytest_suite.py → tests/test_world_sim.py`.
- `EntityStore`: int64 IDs; `resolve_identity` accepts only `explicit_id`/`confirmed_id`; perceptual similarity never resolves identity; look-alike pairs have controlled cosine.
- `RelationProposer`: Stage A, converts structured events into `CandidateRelation`; supports `NEXT`, `LOCATED_IN`, `OWNS`, `CAUSES`, `CO_OCCURS`, `ATTR`; `MOVE` is marked as a state transition.
- `WorldSimEnv`: deterministic 2×2 benchmark (A/B/C/D); contextual episode with default/exception rules, noise distractors and delayed queries; hazard episode with `CAUSES actor -> hazard` and `world_reward=-1`, `hazard -> location`, and a safe `MOVE`; delayed queries `CAUSAL`, `HAZARD_LOC`, `SAFE_MOVE`.
- Baselines: `PlainKNNMemory`, `NoContextMemory`, `TripleBoundMemory` (element-wise subject·rel·context binding), `FIFOMemory`; evaluator with +1/0/−1 rewards and quadrant breakdown.
- `experiments/run_m0.py`: five seeds, JSON and markdown tables.

### 3.2 Problems found in the original M0 code and fixes

1. **File names did not match imports.** The code imported `config`, `src.entity_store`, `src.relation_proposer`, `src.world_sim`, `src.baselines`, while the files were flat. Fixed by restructuring.
2. **Noise scale was miscalibrated.** `obs_noise_std = 0.12` and `context_noise_std = 0.10` are per-dimension σ. With `embed_dim = 128`, the expected cosine between two independent observations of the same entity is `1/(1 + d·σ²)`. For σ=0.12 this is **0.3518**, so repeated observations of the same entity became nearly orthogonal; every M0 assumption (“high similarity for the same entity”) collapsed. Defaults were recalibrated: σ=0.02 → cosine ≈ **0.9516**, while look-alike twins remain in the 0.88–0.95 range.
3. **PlainKNN's abstention threshold masked the quadrant-B failure.** At σ=0.08, twin_b had similarity ~0.51 to twin_a; the `min_similarity=0.50` threshold made the baseline abstain, so the test “PlainKNN fails B” passed for the wrong reason. The threshold was lowered to **0.30** so the baseline answers honestly and fails on look-alikes.

### 3.3 M0 results (five seeds)

2×2 (pass rate by quadrant; pass = correct answer, or abstention where no association exists):

| Memory | A | B | C | D | mean reward |
|---|---:|---:|---:|---:|---:|
| PlainKNN | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |
| NoContext | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |
| TripleBound | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |
| FIFO | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |

Contextual episode (12 queries per seed):

| Memory | mean reward | DEFAULT pass | EXCEPTION pass |
|---|---:|---:|---:|
| PlainKNN | 0.033 | 0.63 | 0.40 |
| NoContext | 0.000 | 0.00 | 1.00 |
| TripleBound | **1.000** | 1.00 | 1.00 |
| FIFO | 0.000 | 0.00 | 0.00 |

Hazard episode (8 events per seed, 24 queries; `world_reward=-1` for hazard, 0 for safe move):

| Memory | mean reward | accuracy | wrong | abstain | CAUSAL | HAZARD_LOC | SAFE_MOVE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PlainKNN | **0.683** | **0.842** | 0.158 | 0.000 | 1.00 | 0.53 | 1.00 |
| NoContext | 0.667 | 0.833 | 0.167 | 0.000 | 1.00 | 0.50 | 1.00 |
| TripleBound | 0.658 | 0.725 | 0.067 | 0.208 | 1.00 | 0.20 | 0.97 |
| FIFO | 0.333 | 0.500 | 0.167 | 0.333 | 0.50 | 0.50 | 0.50 |

After removing cross-suite contamination (fresh memory per suite), PlainKNN wins the hazard suite by mean reward (0.683), NoContext is close (0.667), and TripleBound is worse (0.658). The cause is `HAZARD_LOC`: one hazard entity is reused by several actors, and TripleBound's context binding cannot distinguish their locations (pass 0.20), while simple `(rel, subject)` overwriting partially rescues it. This is a useful negative control: context binding is not universally better. The first run (with one memory shared by all suites) produced biased numbers; the report and JSON contain only fresh-memory values.

### 3.4 Why the results look this way

- Every baseline except TripleBound ignores context, so on the contextual episode it either overwrites the default with the exception (NoContext), evicts associations under noise (FIFO), or confuses default/exception (PlainKNN).
- TripleBound binds subject·rel·context and solves the clean contextual episode perfectly (1.000 after the fresh-memory rerun), but **it does not separate identity from similarity**: on quadrant B it answers with the look-alike's location, like every other baseline. This is exactly the problem that `EntityStore` + identity gating addresses in M1.
- Abstention on quadrant D for all baselines follows from the absence of `OWNS` records, not from intelligence.
- The hazard suite exposes the other side of TripleBound: with repeated hazard entities and two contexts (storm/normal), the bound key loses accuracy on `HAZARD_LOC` (0.20), while simple `(rel, subject)` overwriting partially rescues it. This is another argument that the 200-context criterion needs an adversarial, not a random, benchmark.

---

## 4. Milestone 1 — HDC operations, contexts, exact index, KV arena

### 4.1 What was built

**`src/hdc_ops.py`**
- `pack_bipolar`/`unpack_bipolar`: ±1 → uint64 (LSB-first), D=4096 → 64 words = 512 B.
- `popcount`: `np.bitwise_count` with a LUT fallback; `hamming_similarity = 1 − 2·popcount(xor)/D`.
- `bundle`: weighted majority; ties are resolved by a **deterministic hash of the sorted packed inputs and their weights** (blake2b → seed → bits). There is no shared `b0`; the result is independent of input order.
- `bind` = XOR; `permute` = cyclic shift.
- `SimHashProjection`: rows of R are L2-normalized, D×d, frozen; `calibrate` measures bit balance (RMS/max), cross-bit correlation, and MAE against `1 − 2·arccos(cos)/π`.

**`src/context.py`**
- `ContextTracker`: `c_fast = Σ α_fast^{t−i} · ρ^{t−i}(event_i)` (order-sensitive), `c_slow = Σ α_slow^{t−i} · context_i` (no ρ); separate histories, 64-token limit.
- `direct_context_state(context)`: encodes an explicit Stage A situation without history.

**`src/index_backend.py`**
- `PartitionBackend` per relation: SoA arrays `content`, `fast`, `slow`, `value` (uint64), metadata (`subject_id`, `value_id`, `record_id`, `generation`, `valid_from/until`, `reliability`, `salience`, `valence`, `flagged`, `episode_id`).
- `search(top_k=None)` scores **every active slot**; no stage-1 truncation. Composite score: `0.65·content + 0.35·(0.35·fast + 0.65·slow)`.
- Generational handles: a slot is reused with `generation += 1`; an old handle is unreadable after invalidation/reuse.
- Validity is half-open `[valid_from, valid_until)`, so a state transition at step t does not overlap the new record.

**`src/kv_memory.py`**
- `KVMemory`: content_key = `h_subject` inside the relation partition (Option A); value = `h_value`.
- Identity gating: records with `subject_id == -1` or `value_id == -1` are not written; retrieval evidence is restricted to records with the same non-null `subject_id`; a query with `subject_id == -1` always abstains.
- `QueryAnswer`: `value_id`, calibrated `confidence`, `margin`, `reliability`, `abstained`, `source`, hits, features, provenance.
- `DecisionPolicy`: logistic calibration `features → P(correct)` (Newton, L2), then a grid search over `(τ_p, τ_m, τ_r)` on validation samples. Reliability = `support/(support+0.5)`.
- Multi-hop: `P = Π P(correct_step) · γ_hop^{k−1}`; the final threshold is applied to the product.
- Arena: four packed vectors plus metadata; measured **2118 B/slot** at D=4096 (budget 2208).

### 4.2 SimHash calibration

4096 calibration vectors, D=4096, d=128, 8192 pairs:

| Metric | Value |
|---|---:|
| bit balance RMS | 0.0157 |
| bit balance max deviation | 0.0576 |
| mean absolute cross-bit correlation | 0.0469 |
| angular similarity MAE | **0.0125** |

Cross-bit correlation (~0.047) is measured on the first 256 of 4096 bits (`calibrate` uses `min(256, hdc_dim)`). This is not a calibration defect but a consequence of 4096 random hyperplanes in 128 dimensions: for random unit rows, `E|corr| ≈ (2/π)·sqrt(2/(πd)) ≈ 0.045`. A zero value cannot be reached when d≪D without orthogonalization, which would break unbiasedness.

### 4.3 2×2 through KVMemory

| Method | A | B | C | D |
|---|---:|---:|---:|---:|
| **KVMemory** | **1.00** | **1.00** | **1.00** | **1.00** |
| PlainKNN | 1.00 | 0.00 | 1.00 | 1.00 |
| NoContext | 1.00 | 0.00 | 1.00 | 1.00 |
| TripleBound | 1.00 | 0.00 | 1.00 | 1.00 |
| FIFO | 1.00 | 0.00 | 1.00 | 1.00 |

KVMemory wins precisely because of identity gating: for a query about twin_b (which has no record), the evidence after `subject_id` filtering is empty → abstain, rather than borrowing twin_a's location.

### 4.4 200 contexts/key and 45% context flips

**Clean benchmark** (5 keys × 200 contexts, D=1024, no noise): KVMemory **1.00**, TripleBound **1.00**.

**Noise sweep** (5 keys × 200 contexts, D=512, 128-dimensional vectors, per-dimension σ):

| σ | KV accuracy | KV wrong | KV abstain | TB accuracy | TB wrong | TB abstain |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| 0.05 | 0.925 | 0.000 | 0.075 | **0.996** | 0.001 | 0.003 |
| 0.08 | 0.214 | 0.003 | 0.783 | **0.273** | 0.108 | 0.619 |

**45% context flips** (queries under an unfamiliar context; the correct behavior is abstention): at flip rates 0/0.15/0.30/0.45/0.60/0.90 all methods show pass rate **1.00**; accuracy falls from 1.00 to 0.053 and abstention rises from 0 to 0.947. At 0.45: accuracy **0.533**, wrong **0.000**, abstain **0.467**, identical for KVMemory, TripleBound and the default/calibrated policies.

**Conclusion:** the falsification criterion from specification §6 is **not met**: there is no ≥15 pp advantage; at σ=0.05 TripleBound is even more accurate. Causes are discussed in §4.8.

### 4.5 Calibrated abstention

Two benchmarks:

1. **Synthetic context-flip benchmark, zero-risk curve.** This is `bench_calibrated_abstention` in `run_m1.py`: synthetic keys/contexts with 30% flipped contexts, not `WorldSimEnv`. Calibration on train; test ECE **0.0112**; risk = 0 up to coverage ≈0.50, then risk rises to 0.413 at coverage = 1.0. The default policy gives the same accuracy/abstention on this set as the calibrated policy: both threshold away unfamiliar contexts. The real WorldSim result is §5.4 (12/12), without an ECE/risk curve.
2. **Ambiguous context pairs** (10 keys × 10 contexts × 5 seeds, D=256, σ=0.06; 50% of queries have two competing values under one context):

| Policy | correct | wrong | abstain |
|---|---:|---:|---:|
| Default `(0.35, 0.05, 0.50)` | 262 | 4 | 234 |
| Calibrated | 261 | **2** | 237 |

Error reduction **50%** at the cost of one lost correct answer; ECE **0.054**. The gain is modest because the default margin threshold already filters most genuinely ambiguous pairs; calibration catches the borderline cases.

### 4.6 c_fast ablation (order-sensitive queries)

30 order-sensitive NEXT queries (10 seeds; identical content and c_slow; histories are permutations of the same multiset, so only order differs; the target value is what must be predicted):

| Variant | Accuracy |
|---|---:|
| `c_fast + c_slow` | **0.133** |
| `c_slow` only (fast=0) | **0.000** |

Gain **+13.3 pp** at a cost of +512 B/slot. This is weaker than the initial pilot result (0.70) because the histories are now permutations of one multiset rather than different elements; only the pure order signal remains. The removal criterion (`<2%` gain) still does not trigger: the channel stays.

### 4.7 Arena and generational safety

| Metric | Value |
|---|---:|
| Bytes/slot at D=4096 | **2118** |
| Specification budget | 2208 |
| 100,000 slots | 211.8 MB |
| 120,000 slots | 254.16 MB |
| initial reads | true |
| invalidate blocks read | true |
| slot reuse stales old handle | true |

### 4.8 What did not work and why

- The **200-context / 45%-flip criterion is not supported.** Random orthogonal contexts at D≥512 make the task easy: exact per-record TripleBound does not suffer from “context leakage”, and under an unfamiliar context both methods simply abstain. For the criterion to be meaningful, the benchmark needs either adversarially similar contexts and overload (>200 contexts/key) or a superposition-memory baseline with one aggregated key rather than per-record exact.
- **Calibration gives little on the synthetic context-flip set.** The thresholds optimize conditional answer precision, so coverage drops; on the zero-risk set the default is already optimal. This is a property of the distribution, not an implementation failure; ECE/risk curves were not measured on the real WorldSim.
- **The agent's c_slow is an explicit situational code, not a recency-weighted history.** In a pilot run (not in the JSON artifacts), using `ContextTracker.state()` for c_slow on the WorldSim contextual episode gave 6/12 vs 12/12 for the explicit situational code: a recency mixture of all episode contexts blurred the current situation. In the agent, c_slow = `h(current context)` and the order-sensitive part stays in c_fast. This is a deliberate deviation from the literal formula; there is no reproducible artifact for the 6/12 pilot. The reproducible c_fast ablation on multiset permutations gives 0.133 vs 0.000 (+13.3 pp).

---

## 5. Milestone 2 — separated credit, eligibility, online agent

### 5.1 What was built

**`src/temporal_processor.py`**
- Separate `SourceProgress` for `ltm`, `wm`, `joint`; bounded error EMA and bounded delta EMA.
- Two channels: `online` (prediction before a write) and `heldout` (probe without learning). `epistemic_progress(source)` reads the held-out delta, so a WM echo does not count as learning.

**`src/eligibility.py`**
- `EligibilityTracker.observe_group(group_id, signatures, success)`: at most one trial per `event_group_id` for each signature; replay is idempotent.
- `Signature = (rel_id, subject_id, value_id)`; sentinel `-1` never matches.
- `Contingency(a,b,c,d)`, smoothed `P(S|g)`, `P(S|¬g)`, `ΔP`.
- `write_weights`: pragmatic = `|world_reward|·(1+ω_w·max(0,ΔP))`, epistemic = `max(0,ΔP)`; `apply_query_feedback` only flags record_ids and never changes ΔP/salience.

**`src/agent.py`**
- `WorkingMemory`: a recent-episodic buffer (source of the WM echo), separate from LTM.
- Online loop: predict before writing → LTM/WM/joint errors → context update → write candidates → optional gate.
- `answer_query`: LTM + WM selection by confidence; if both abstain, semantic fallback (M3).
- `query_feedback`: on −1, flags contributing LTM hits or semantic provenance; never raises salience.

### 5.2 Four-regime epistemic matrix (five seeds)

Errors are held-out probe EMAs after training.

| Regime | LTM error | WM error | joint error | Δ LTM | Δ WM | Δ joint |
|---|---:|---:|---:|---:|---:|---:|
| stable seen | 0.084 | 0.084 | 0.084 | +0.034 | +0.034 | +0.034 |
| stable unseen order/context | 0.256 | 0.256 | 0.256 | +0.038 | +0.038 | +0.038 |
| random seen (WM echo) | **0.484** | **0.105** | 0.105 | −0.014 | +0.037 | +0.037 |
| random unseen | 0.631 | **0.659** | 0.750 | −0.011 | **−0.023** | −0.028 |

Key trap: on a random sequence memorized by WM, the online/seen channel shows low error and a **positive** Δ WM (+0.037), but on an unseen continuation WM errs at 0.659 and the held-out Δ is negative (−0.023). This is why epistemic progress is read from the held-out channel, not from the WM echo. After threading temporal `at_time` through the Agent (M2 audit fix), stable-unseen rose from 0.084 to 0.256: an unseen context/order is now honestly separated from same-step records from other episodes.

### 5.3 Trial-scoped ΔP and distractor rejection

400 groups per seed, five seeds:

| Metric | Value |
|---|---:|
| true ΔP (mean) | **0.810** |
| distractor ΔP (mean) | **0.018** |
| true relevant rate (θ=0.5) | 1.00 |
| distractor relevant rate (θ=0.2) | 0.00 |
| duplicate group counts after 50 replays | `(1, 0, 0, 0)` |
| shuffled replay identical | 1.00 |

That is, repeated traces of one event do not inflate `a/b/c/d`, and replay order does not affect the contingency.

### 5.4 End-to-end WorldSim

Contextual episode, five seeds: **correct 1.00, wrong 0.00, abstain 0.00**, source LTM. Query feedback on −1 flags a record and does not change `salience`/`valence` (`query_feedback_flags_without_salience_change = true`).

### 5.5 What did not work and why

- **Joint error is a three-level rule, not a simple OR.** `agent.py` sets 0 if at least one source is correct, 0.5 if both abstain, and 1.0 otherwise. Thus “one abstain + one wrong” gives joint = 1.0, worse than either source (visible in random-unseen: joint 0.750 > LTM 0.631 and WM 0.659). The diagnostic shows not only whether a correct answer exists but also the penalty for an abstain/wrong conflict; this must be considered when interpreting it.
- **Δ values are small** (~0.03) because of the EMA with β=0.2 and short probe sequences; the error levels themselves are more informative than the delta sign.
- **Eligibility receives no signal in the M2 WorldSim run:** the contextual episode has `world_reward=0`, so `observe_group` is not called (`eligibility_groups = 0`). The hazard episode with `world_reward=-1` was added in M0, but Agent/eligibility were not run on it. ΔP is verified on synthetic groups, not on end-to-end WorldSim rewards.
- **WM echo is sensitive to capacity.** The experiments use `wm_capacity=15` (roughly one sequence of 7 transitions × 2 candidates). There is no separate artifact for a capacity-32 comparison; the trap is recorded as a property of this WM budget, not a universal law.

---

## 6. Milestone 3 — consolidation, contradictions, graduation

### 6.1 What was built

**`src/consolidation.py`**
- `last_consolidated_episode_id`, `last_decay_epoch`.
- `sleep(epoch)`: `epoch <= last_decay_epoch` is a strict no-op. A new epoch applies decay once and refreshes/graduates facts at the already-known `last_consolidated_episode_id`; new episodes require `up_to_episode`/`consolidate`.
- Decay: `importance = reliability·(1+salience)`; if `importance > tau_prot` the record is protected; otherwise `r' = r·(λ_base + (λ_max−λ_base)·r)`; if `r' < tau_prune`, prune.
- `consolidate(episode_id)`: groups active records by `(rel, subject, value)`; graduation requires:
  - at least `grad_min_episodes` distinct episodes;
  - max cross-context similarity after clustering similar contexts < `grad_max_ctx_sim`;
  - support share ≥ `grad_min_support_share`.
- `SemanticFact` stores `record_ids`, `episodes`, reliability and share; `revoke_record`/`refresh` rebuild facts from active records and an exclusion set.
- `find_contradictions`: same non-null subject+rel, different non-null value, context similarity ≥ threshold, and **overlap of half-open intervals** `[valid_from, valid_until)`; multi-valued relations are exempt.
- `resolve_contradiction`: invalidates a contradicting old record only when its reliability is not greater than the new write's reliability, and revokes its semantic support.
- `apply_state_transition`: for a MOVE event, sets `valid_until = step` on prior records without creating a contradiction.
- `semantic_answer`: context-free fallback, confidence `1−0.5^{support_episodes}`, reliability = support share.

**Agent integration:** `attach_consolidator`; semantic fallback only when LTM/WM abstain; state transitions are applied on write; semantic provenance is exposed for query feedback.

### 6.2 Results

The first three checks (`epoch_idempotency`, `rare_survival`, `contradiction_and_transition`) are deterministic single runs; only `graduation` is averaged over five seeds (42–46).

| Check | Result |
|---|---|
| `sleep(1)` applied | 1.00 |
| repeated `sleep(1)` applied | **0.00** (`retry-idempotent`) |
| state after retry identical | **1.00** |
| `sleep(2)` changes reliability | 1.00 |
| rare salient record alive after 20 epochs | **1.00**, reliability 0.90 |
| common record pruned | **1.00** |
| same-context contradictions | 1 |
| old record invalidated | 1.00 |
| transition superseded | 1.00 |
| false contradictions on transition | **0.00** |
| query at t=4 → old | 1.00 |
| query at t=5 → new | 1.00 |
| graduated facts | 1.00 |
| episodic unseen correct | 0.30 |
| semantic unseen correct | **1.00** |
| **unseen recall gain** | **+70 pp** |
| exception recall before graduation | 1.00 |
| exception recall after graduation | **1.00** |
| exception degradation | **0 pp** |
| fact revoked after episode invalidation | 1.00 |
| partial invalidation: provenance 29/30 | verified by test |

### 6.3 What did not work and why

- **Graduation requires an explicit call.** There is no autonomous nightly scheduler: an experiment/agent calls `consolidate`/`sleep(up_to_episode=...)`. This matches the watermark contract but is not automated.
- **Context clustering is mandatory.** Without it, three repetitions of one exception context give max context similarity 1.0 and the group never graduates; with clustering, repetition of the same situation is not counted as diversity. The specification does not state this literally, but it is necessary for the criterion to function.
- **Semantic fallback does not correct a confidently wrong episodic answer.** If LTM answers (even incorrectly) above the thresholds, semantic fallback is not called. This is a deliberate priority for exception override.
- **Facts are rebuilt from active records on every consolidate.** This simplifies revocation but costs O(active slots × groups); 120k slots need an incremental variant.
- **`sleep(epoch)` performs one decay step per new watermark, without catch-up for skipped epochs.** Calling `sleep(10)` after `sleep(1)` applies one decay, not nine. This matches the verified “advance by 1” scenario but is not a full calendar catch-up; that requires a loop over epochs.
- **Graduation considers only open records** (`valid_until == INT64_MAX`); state-transition records with a finite `valid_until` are excluded so a historical location cannot be resurrected as a current semantic fact.
- **`sleep(epoch)` refreshes facts at the already-known `last_consolidated_episode_id`** (post-decay refresh/graduation). New episodes do not enter facts until `up_to_episode` is passed or `consolidate` is called; this preserves the watermark contract but does not replace explicit consolidation of new episodes.
- **Temporal queries require an explicit `at_time`.** After a state transition, the old and new slots are both active; `KVMemory.query(at_time=None)` does not know which moment to answer for and abstains on a value conflict. `Agent.answer_query(query, at_time=...)` and online `_predict` now thread time through; external queries must pass `at_time` explicitly.

---

## 7. Milestone 4 — plasticity gates and bootstrap CIs

### 7.1 What was built

**`src/plasticity_gate.py`**
- Nine-feature contract: confidence, margin, reliability, existing, |reward|, signed reward, ΔP, state_transition, multi_valued.
- `HeuristicGate`: `1.5·|reward| + 0.8·max(0,ΔP) + 0.25·novelty − 0.20·confidence ≥ 0.55`.
- `RateMatchedRandom`: the same expected write rate.
- `ShadowBuffer`: M<sub>−t</sub> features plus post-hoc utility labels.
- `ShadowMLPGate`: 9→16→8→1 MLP, BCE, Adam, seeded, `predict_proba_batch`/`select_top_k`; CPU-safe (torch threads=1).
- `ReinforceGate`: Bernoulli policy + REINFORCE.
- `bootstrap_ci` (percentile, 5000 resamples) and `macro_f1`.

### 7.2 Matched-budget benchmark

20 subjects × 10 values × 6 contexts; 80 candidates per seed (20 true + 60 distractors); 10 test seeds; pilot shadow buffer of 800 rows. k<sub>h</sub> = 33.5 writes on average.

| Gate | Accuracy | F1 (mean) | F1 std | Abstain | Writes |
|---|---:|---:|---:|---:|---:|
| Heuristic | 0.300 | 0.341 | 0.129 | 0.580 | 33.5 |
| **ShadowMLP** | **0.480** | **0.567** | 0.156 | 0.520 | 33.5 |
| RateMatchedRandom | 0.075 | 0.085 | 0.084 | 0.690 | 33.5 |
| Oracle | 0.490 | 0.577 | 0.156 | 0.510 | 33.5 |
| NoGate | 0.000 | 0.000 | 0.000 | 1.000 | 80.0 |
| REINFORCE | 0.020 | 0.021 | 0.033 | 0.565 | 33.5 |

Paired bootstrap (F1):

| Comparison | Δ mean | 95% CI | Conclusion |
|---|---:|---|---|
| ShadowMLP − Heuristic | **+0.226** | **[0.153, 0.304]** | significantly better → MLP stays |
| RateMatchedRandom − Heuristic | −0.256 | [−0.333, −0.158] | worse |
| Oracle − Heuristic | +0.236 | [0.145, 0.331] | upper bound |
| ShadowMLP − Random | +0.481 | [0.383, 0.573] | significant |
| REINFORCE − ShadowMLP | **−0.546** | **[−0.633, −0.455]** | worse → removed |

### 7.3 What did not work and why

- **REINFORCE was removed from the working architecture by the specification criterion.** The class and experiment are retained only to reproduce the negative result; it is not connected to `Agent`. Even after 20 epochs on 10 pilot tasks it gives F1 0.021 versus 0.567 for the supervised MLP; variance is lower, but the mean is catastrophically lower. The cause is a sparse binary reward and no episode-level credit assignment; supervised LOO with prepared utility labels is fundamentally stronger.
- **The MLP beats Heuristic on a synthetic gate benchmark, not on the full agent.** Features and labels follow the M4 contract but are not generated from a full WorldSim rollout. Integration into `Agent` is tested functionally (a gate admits/blocks writes), but the end-to-end MLP gain in WorldSim is not measured.
- **“LOO” is implemented as M<sub>−t</sub> features, not as retraining N−1 models.** This matches the specification phrase “common reference M<sub>−t</sub>”, but strict leave-one-out retraining was not performed; this limitation is recorded.
- **NoGate writes all 80 records and gets F1=0:** with conflicting values under one subject/context, the margin is near zero and the policy abstains. This illustrates that the abstention policy can mask poor memory; accuracy/F1 honestly count abstention as an error.

---

## 8. Falsification table summary (spec §6)

| Mechanism | Criterion | What was measured | Decision |
|---|---|---|---|
| Factored content+context keys | ≥15 pp over TripleBound at 45% flips or 200 ctx/key | 45% flips: tie (pass 1.00 for all); 200 ctx: tie at σ=0; at σ=0.05 TB is **better** (0.996 vs 0.925) | **Not supported.** Retained for identity gating; no advantage claim |
| Separate c_fast + c_slow | c_fast gives <2% on order-sensitive queries at +512 B | +13.3 pp (0.133 vs 0.000) on multiset permutations | **Keep** (2% threshold not reached) |
| Strength prior ω_w>0 | Does not hurt Precision@k without F1 gain | Not implemented as a separate mechanism; `omega_w` is reserved | **Not tested** |
| ΔP contingency filter | ≥20 pp rejection over eligibility decay + ψ_rel | True ΔP 0.810 vs distractor 0.018; the decay baseline is not implemented | **Partial**: filter works; baseline comparison missing |
| Epistemic learning progress | Rejects WM-memorized random continuations | 4-regime trap: WM echo 0.105, unseen 0.659, held-out Δ −0.023 | **Qualitatively supported**; pragmatic-only baseline not implemented |
| Episodic→semantic graduation | +20 pp unseen recall, ≤5 pp exception drop | +70 pp; exception 1.00 before and after (0 degradation) | **Keep** |
| LOO supervised MLP | Significantly better than Heuristic by 95% CI over 10 seeds | +0.226, CI [0.153, 0.304] | **Keep** |
| REINFORCE training | No worse than supervised LOO in F1/variance | −0.546, CI [−0.633, −0.455] | **Remove from architecture**; code retained only as an ablation |

The two “not tested” rows are explicitly open, not hidden failures: no baseline/mechanism was implemented for them, so there is no numerical verdict.

---

## 9. v5.1 invariant audit

| # | Invariant | Status | Evidence |
|---|---|---|---|
| 1 | Similarity ≠ identity; null IDs are never merged | Satisfied | `EntityStore.resolve_identity` only explicit/confirmed; KV identity gate; 2×2 B: KV 1.00 vs all baselines 0.00 |
| 2 | Frozen online perception | Satisfied | `SimHashProjection` has no gradients; the M4 MLP trains only on gate features and does not touch the encoder |
| 3 | Calibrated HDC geometry | Satisfied with a caveat | MAE 0.0125, balance RMS 0.0157; cross-bit corr 0.047 is unavoidable at d=128, D=4096; tie-break from hash(sorted inputs, weights) |
| 4 | Relation-partitioned content key (Option A) | Satisfied | `content_key = h_subject`; partitions by `rel_id`; no separate relation binding inside content |
| 5 | Separate fast/slow contexts | Satisfied with a deviation | Stored and scored separately; c_fast ablation +13.3 pp on multiset permutations; the agent's c_slow is an explicit situational code, not a recency mixture (see §4.8) |
| 6 | No stage-1 truncation | Satisfied | `_score_key` calls `search(top_k=None)`; a 500-slot test scores all 500 |
| 7 | Separate LTM/WM/joint | Satisfied | `TemporalProcessor` plus source provenance; four-regime matrix |
| 8 | Utility / validation / valence are separated | Satisfied | `world_reward` → salience + signed valence; query feedback only sets `flagged`, ΔP/salience are unchanged; test |
| 9 | Epoch-watermarked idempotent consolidation | Satisfied | `sleep` retry no-op; repeated `sleep(1)` identical; watermarks and provenance |
| 10 | Empirical falsifiability | Partially satisfied | Five experiment runners + JSON; two criteria were not measured (ω_w, decay baseline) |

---

## 10. Limitations and next steps

1. **Stage B is not implemented** — out of Phase 1 scope. There is no autonomous relation discovery from raw pixels/text; everything runs on structured Stage A events.
2. **Optional Track A (LSH/HNSW) and Track B (C++/BitNet) are not implemented** — the exact backend is sufficient for 20k slots/rel; N>10<sup>5</sup> needs an approximate index.
3. **The 200-context criterion needs a new benchmark.** It requires contexts with high pairwise similarity, overload beyond 200 contexts/key and/or a superposition baseline; the current benchmark is too easy for exact TripleBound.
4. **Calibration modestly improves risk** (4→2 errors on 500 queries) at a coverage cost. Reconsider the objective: not “conditional precision” but expected reward maximization with a minimum coverage constraint.
5. **The M4 MLP is tested on a synthetic gate benchmark.** The next step is an end-to-end WorldSim run with real `M_-t` features and attribution labels from retrieval outcomes.
6. **Consolidation is not incremental.** For 120k slots it needs incremental graduation/revocation instead of full recomputation.
7. **The memory budget covers only the KV arena.** EntityStore, WM, free lists, Python objects and reverse-link maps are not included in 2118 B/slot.
8. **The hazard/action reward stream is not integrated with Agent.** M0 generates a hazard episode with `world_reward=-1`, but M2 eligibility is verified on synthetic groups; an end-to-end Agent run on hazard rewards has not been done.

---

## 11. Run and artifacts

```bash
cd /home/bob/Documents/Code/altai
/root/.venv-wsp/bin/python -m pytest -q
# 51 passed

/root/.venv-wsp/bin/python -m experiments.run_m0
/root/.venv-wsp/bin/python -m experiments.run_m1
/root/.venv-wsp/bin/python -m experiments.run_m2
/root/.venv-wsp/bin/python -m experiments.run_m3
/root/.venv-wsp/bin/python -m experiments.run_m4
```

Artifacts:

| File | Contents |
|---|---|
| `reports/m0_results.json` | 2×2, contextual and hazard baselines, five seeds |
| `reports/m1_results.json` | SimHash, 2×2, 200 ctx, drift, calibration, arena, c_fast |
| `reports/m2_results.json` | four-regime matrix, ΔP, WorldSim queries |
| `reports/m3_results.json` | epochs, rare survival, contradictions, graduation |
| `reports/m4_results.json` | per-gate metrics, paired bootstrap CIs |

Verification after the last code change: `pytest -q` → **51 passed** (~29 s). All table numbers come from the JSON artifacts; two pilot observations (6/12 for the c_slow mode and capacity-32 WM) are explicitly marked as not present in the artifacts.
