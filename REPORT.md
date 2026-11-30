# HDC-KV Adaptive Associative Intelligence — M0–M6 Report

Repository: `/home/bob/Documents/Code/altai`  
Specifications: `hdc_kv_adaptive_associative_intelligence_spec_v5_1.md` (v5.1) and `hdc_kv_adaptive_associative_intelligence_spec_v6.md` (v6)  
Status: **M0–M6 implemented; 79 pytest tests pass; all experiments are reproducible with the commands in “Run and artifacts”.**

---

## 1. Summary

| Milestone | Status | Main measured result |
|---|---|---|
| **M0** | Complete | 6/6 tests; 2×2: every baseline passes A/C/D and fails B (pass rate 0.0); TripleBound on the contextual episode: mean reward **1.000** |
| **M1** | Complete | KVMemory 2×2 pass rate **1.00** in every quadrant; SimHash angular MAE **0.0125**; arena **2118 B/slot** ≤ 2208; generational safety all checks true |
| **M2** | Complete | True-cause ΔP **0.810** vs distractor **0.018**; random-seen WM echo error **0.105** vs LTM **0.484**; random-unseen WM **0.659**; WorldSim queries **12/12** |
| **M3** | Complete | Repeated `sleep(1)` is bit-identical; a rare record survives 20 epochs while a common one is pruned; graduation adds **+70 pp** unseen-context recall with exception recall **1.00**; fact revocation works |
| **M4** | Complete | ShadowMLP F1 **0.567** vs Heuristic **0.341**, paired bootstrap 95% CI **[0.153, 0.304]** → MLP stays on the synthetic gate benchmark; REINFORCE F1 **0.021**, Δ vs ShadowMLP CI **[-0.633, -0.455]** → removed from the architecture |
| **M5** | Complete | Six integration bugs fixed; c_fast order accuracy **1.000** vs 0.000; unified campaign: hazard **1.00**, distractor rejection **1.00**, transitions **200/200**, contradiction queries **97/100**, unseen recall **+67 pp**, exception degradation **0 pp**. Live ShadowMLP ties Heuristic and loses to Random → **removed from the working path** |
| **M6** | Complete | Masked look-alike resolution **1.00** vs perceptual **0.50** and strict-ID **0.00**, no-evidence FP **0.00**; surprise-gated context **1.00** (120/120), scene-cut reset **1.00**, within-scene slow similarity **1.00** |

Main negative results: the old v5 200-context criterion is not supported as originally stated, but the v6 exact bit-flip benchmark **does** show a large factored advantage when each key has one context (85.6–94.0 pp at 45% context flips) and a small/negative advantage when one key has 20 contexts (see §12.4). The M5 live gate test also failed its removal criterion: ShadowMLP ties Heuristic and loses to RateMatchedRandom, so **ShadowMLP is removed from the working path** and HeuristicGate remains the supported gate.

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
  plasticity_gate.py       # M4/M5: Heuristic, RateMatchedRandom, ShadowMLP, REINFORCE
  entity_resolver.py       # M6: associative masked-ID resolution
  surprise_context.py      # M6: surprise-gated c_slow
tests/                     # 79 tests
experiments/run_m0..m6.py  # reproducible experiments
reports/m0..m6_results.json# raw measured results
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
├── milestone-4  tag m4
├── milestone-5  tag m5
└── milestone-6  tag m6
```

Each milestone was merged into `main` with `--no-ff`; history retains separate M1–M6 commits and a separate commit with the expanded M1 experiments. The final report/audit work is also on `main`, tagged `final` and `v6`.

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
| Factored content+context keys | ≥15 pp over TripleBound at 45% flips or 200 ctx/key | v5 random-context sweep: tie; v6 exact bit-flips: +85.6/+94.0 pp at M=1, but not at M=20 (see §12.4) | **Partially supported**: keep, with explicit M=20 limitation |
| Separate c_fast + c_slow | c_fast gives <2% on order-sensitive queries at +512 B | M1 v5: +13.3 pp (0.133 vs 0.000); corrected M5 cyclic benchmark: **+100 pp (1.000 vs 0.000)** | **Keep** |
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
| 5 | Separate fast/slow contexts | Satisfied | Stored and scored separately; M1 v5 +13.3 pp, corrected M5 cyclic benchmark **1.000 vs 0.000**; the agent supports surprise-gated c_slow in M6 |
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
8. **The hazard/action reward stream is now integrated in M5**, but the live gate comparison is negative: ShadowMLP ties Heuristic and loses to RateMatchedRandom; MLP is removed from the working path.
9. **BENCH-1 is conditional.** The factored advantage is large at M=1 context/key but does not reach the ≥15 pp criterion at M=20; the v5 200-context row is not fully resolved.
10. **The "true-capacity matched" gate mode is a cap, not an exact budget.** The cap at the pilot true-label count is far above actual gate write rates, so it is only an upper-bound ablation; exact matched-budget evaluation remains open.
11. **Entity resolution uses location/co-occurrence evidence only.** Semantic fallback is not used inside the resolver; masked entities with no LTM evidence correctly abstain.
12. **Surprise-gated queries use a query-cue preview.** This is not the old direct `context_vec` bypass, but it still relies on the explicit cue to evaluate scene-specific queries.

---

## 12. Milestone 5 (v6) — integration repair and unified Stage A

### 12.1 Mandatory bug repairs

| Bug | Repair | Evidence |
|---|---|---|
| BUG-1 | Effective hit reliability `r_eff = r·ρ_flag` for flagged hits; score penalty `δ_flag`; flagged records lose τ_prot immunity and decay with `0.5·factor` | `test_bug1_flag_penalty_and_effective_reliability`; flagging flips retrieval to the unflagged competitor and sleeping lowers the flagged record's reliability |
| BUG-2 | Candidates are written with the pre-observation `state.fast`; `tracker.observe` runs after candidate writes | `test_bug2_written_fast_context_is_pre_observation`; c_fast benchmark **1.000** vs slow-only **0.000** |
| BUG-3 | WM always receives rejected candidates; shadow logs all candidates with `admitted`; eligibility records neutral **and** negative-salient groups; online contradictions run before LTM writes; semantic fallback is reachable with `use_wm=False` | `test_bug3_*` (WM/shadow, eligibility, contradictions, semantic fallback) |
| BUG-4 | Threshold search optimizes expected per-query reward over all samples, not conditional precision; ties by coverage then τ_p | `test_bug4_expected_reward_thresholds_not_degenerate`; τ_p < 0.95 |
| BUG-5 | `refresh()` clears facts when no watermark exists, otherwise recomputes only the committed watermark | `test_bug5_refresh_without_watermark_does_not_graduate_future_episodes` |
| BUG-6 | Multihop tracks visited IDs, terminates with `cycle=True`; slow history is aged one extra step so a query cue is uniquely freshest | `test_bug6_query_context_is_fresher_and_multihop_cycle_abstains` |

### 12.2 D-1 relation-adaptive weights and D-2 capture

Relation weights (`MemoryConfig.use_relation_weights=True`) are applied in `PartitionBackend` and `WorkingMemory`:

| Relation | ω_cont | ω_ctx | λ_fast |
|---|---:|---:|---:|
| NEXT | 0.45 | 0.55 | 0.80 |
| LOCATED_IN | 0.60 | 0.40 | 0.15 |
| CAUSES | 0.55 | 0.45 | 0.50 |
| OWNS | 0.75 | 0.25 | 0.10 |
| CO_OCCURS | 0.60 | 0.40 | 0.35 |
| ATTR | 0.80 | 0.20 | 0.10 |

Uniform-weight ablation is available with `use_relation_weights=False`. On the M1/M5 order-sensitive benchmark (cyclic permutations of one multiset), full `c_fast` accuracy is **1.000** vs **0.000** for slow-only, far above the required 0.70.

D-2 delayed capture is exercised by the live gates: under Heuristic, ShadowMLP and Random gates the campaign records **39.0 / 49.5 / 65.4** delayed WM-to-LTM captures per run respectively. When no gate rejects candidates, all traces are committed directly and the counter is 0 by construction.

### 12.3 Unified multi-episode campaign (10 seeds, 10 episodes)

| Metric | Mean |
|---|---:|
| Mean query reward | **0.873** |
| Eligibility groups | **490** |
| Delayed captures (no gate) | 0.0 (all candidates committed directly) |
| Contradictions resolved online | **247.0** |
| MOVE transitions applied | **40.0** |
| Hazard causal recall | **1.00** |
| Distractor rejection | **1.00** |
| DEFAULT / EXCEPTION recall | **1.00 / 1.00** |
| TRANSITION recall | **200/200** |
| CONTRADICTION query recall | **97/100** |
| UNSEEN recall (episodic only) | 9.5/60 |
| UNSEEN recall (with semantic fallback) | **497/600** |
| Unseen recall gain | **+67 pp** |
| Exception degradation | **0 pp** |

The campaign queries are answered at the end of their own episode, before later episodes can supersede temporal state. No false contradiction was generated by a MOVE transition: transitions are routed to `apply_state_transition`, and online contradiction checks skip transition candidates by design.

### 12.4 BENCH-1: exact packed-bit drift

Queries corrupt 15% of object bits; context bits are flipped at `p_flip`. At `p_flip = 0.45`:

| Config | KV accuracy | TB accuracy | KV reward | TB reward |
|---|---:|---:|---:|---:|
| N=1000, M=1 | **1.000** | 0.144 | **1.000** | 0.144 |
| N=1000, M=20 | 0.007 | 0.025 | 0.007 | −0.099 |
| N=10000, M=1 | **1.000** | 0.060 | **1.000** | 0.060 |
| N=10000, M=20 | 0.000 | 0.000 | 0.000 | −0.060 |

The factored advantage over packed TripleBound is **85.6 pp** (N=1000) and **94.0 pp** (N=10000) with one context per key. With 20 contexts per key, the context signal is destroyed at 45% flips and both methods abstain/fail; KV still has zero wrong answers and a better reward than TripleBound, but the **≥15 pp accuracy** criterion is **not met at M=20**. The v5 "200 contexts" row is therefore only partially resolved: the new true bit-flip benchmark supports the mechanism for M=1, not for M=20.

### 12.5 BENCH-2: live gates on the real campaign

Ten seeds, five episodes per campaign run, pilot shadow buffer trained on real agent features:

| Gate | Reward | Writes | Hazard | Unseen gain | Delayed captures |
|---|---:|---:|---:|---:|---:|
| Heuristic | 25.9 | 69.0 | 1.00 | 3.33 | 39.0 |
| ShadowMLP | 25.9 | 74.0 | 1.00 | 3.33 | 49.5 |
| RateMatchedRandom | **32.1** | 96.0 | 1.00 | 1.33 | 65.4 |

Soft write-cost `U = Reward − κ·Writes` at κ=0.05: Heuristic **22.45**, ShadowMLP **22.20**, Random **27.30**. ShadowMLP does **not** beat Heuristic or Random. The "true-capacity" mode is implemented as a cap at the pilot true-label count (`k_true=1650`); because this cap is above the gates' actual write rates it is not an exact matched budget, and it also does not change the verdict (MLP 25.9 vs Heuristic 25.9).

**Decision (spec §5): remove ShadowMLP from the working path and keep HeuristicGate.** REINFORCE remains excluded. The live campaign is the authoritative falsification test; the synthetic M4 win is not sufficient.

---

## 13. Milestone 6 (Stage A.5) — masked resolution and surprise segmentation

### 13.1 D-4 associative entity resolution

Masked queries sit at the midpoint between look-alike twins, so perceptual top-1 is ambiguous; contextual location evidence breaks the tie. Ten seeds, 120 masked queries:

| Strategy | Accuracy / rate |
|---|---:|
| AssociativeEntityResolver | **1.00** |
| Perceptual-only top-1 | 0.50 |
| Stage A strict-ID abstention | 0.00 |
| No-evidence false-positive rate | **0.00** |

The resolver's safety gate requires posterior > τ_id, associative score > τ_assoc_min and associative margin > τ_assoc_margin; pure perceptual similarity never resolves. Tests cover correct Twin A/B, wrong/absent evidence, empty candidates, determinism and candidate diagnostics.

### 13.2 D-5 surprise-gated c_slow

Ten seeds on the contextual default/exception episode, Agent with `use_surprise_gated_context=True` and no direct `context_vec` write bypass:

| Metric | Value |
|---|---:|
| Contextual query accuracy | **1.00** (120/120) |
| Explicit-context baseline | 1.00 |
| Scene-cut success | **1.00** |
| Within-scene slow similarity | **1.00** |

Direct tracker probes confirm that within-scene 10–20% cue drift keeps slow similarity ≥0.55, a sharp scene cut resets within one step to ≥0.85, and a `query_context` preview does not mutate the permanent accumulator. Exact-zero ties use a hash of `(episode_id, step)`.

### 13.3 Agent wiring and tests

`Agent(enable_associative_resolution=True, use_surprise_gated_context=True)` are explicit A/B flags. Masked observation resolution and surprise-context query answering are covered by `tests/test_stage_a5.py`; module tests are in `tests/test_entity_resolver.py` and `tests/test_surprise_context.py`. Total suite: **79 passed**.

---

## 14. Run and artifacts

```bash
cd /home/bob/Documents/Code/altai
/root/.venv-wsp/bin/python -m pytest -q
# 79 passed

/root/.venv-wsp/bin/python -m experiments.run_m0
/root/.venv-wsp/bin/python -m experiments.run_m1
/root/.venv-wsp/bin/python -m experiments.run_m2
/root/.venv-wsp/bin/python -m experiments.run_m3
/root/.venv-wsp/bin/python -m experiments.run_m4
/root/.venv-wsp/bin/python -m experiments.run_m5
/root/.venv-wsp/bin/python -m experiments.run_m6
```

Artifacts:

| File | Contents |
|---|---|
| `reports/m0_results.json` | 2×2, contextual and hazard baselines, five seeds |
| `reports/m1_results.json` | SimHash, 2×2, 200 ctx, drift, calibration, arena, c_fast |
| `reports/m2_results.json` | four-regime matrix, ΔP, WorldSim queries |
| `reports/m3_results.json` | epochs, rare survival, contradictions, graduation |
| `reports/m4_results.json` | per-gate metrics, paired bootstrap CIs |
| `reports/m5_results.json` | M5 bug integration, c_fast, bit-flip drift, unified campaign, live gates |
| `reports/m6_results.json` | masked-twins resolution, surprise-context metrics |

Verification after the last code change: `pytest -q` → **79 passed** (~28 s). All table numbers come from the JSON artifacts; two pilot observations (6/12 for the c_slow mode and capacity-32 WM) are explicitly marked as not present in the artifacts.
