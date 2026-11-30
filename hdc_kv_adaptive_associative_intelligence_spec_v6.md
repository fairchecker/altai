# Project Specification (v6): HDC-KV Adaptive Associative Intelligence — Integration Repair & Stage A.5

## 1. Current Baseline & Mission of v6

Milestones 0–4 (`m0`–`m4`, 51 passing `pytest` tests) established solid low-level primitives:
* **Keep intact (verified foundations):** `src/hdc_ops.py` (packed `uint64` algebra, weighted input-hash tie-breaker, calibrated `SimHashProjection`), `src/index_backend.py` (`2,118 B/slot` SoA exact arena, generational handles, half-open validity intervals), and `src/temporal_processor.py` (separated online/held-out LTM/WM/joint EMAs).
* **Permanently removed:** `ReinforceGate` is excluded from the working architecture by the M4 falsification criterion (retained only as a dead ablation reference if needed; never wired into `Agent`).

Code-level auditing of M0–M4 revealed **six silent integration bugs** and **two miscalibrated benchmarks** that kept M2, M3, and M4 operating in silos rather than as a unified adaptive agent. Version 6 defines two concrete engineering milestones:
1. **Milestone 5 (M5 — Integration Repair & Unified Stage A Benchmark):** Fix all 6 code bugs and 2 benchmark flaws, wire true two-stage WM-to-LTM capture, add relation-adaptive context weights, and validate the complete M0–M4 loop end-to-end inside a unified multi-episode `WorldSimEnv`.
2. **Milestone 6 (M6 — Stage A.5 Cognitive Leap):** Move past pure oracle-ID lookup by adding **Associative Entity Resolution** (resolving look-alike entities via contextual/relational evidence when `subject_id == -1`) and **Surprise-Gated Event Segmentation** (allowing `c_slow` to track scenes smoothly and reset sharply on scene cuts without an external room oracle).

*Optional Tracks A (Bit-Sampling LSH / Binary HNSW for $N > 10^5$) and B (C++20 zero-allocation runtime + BitNet `b1.58` / INT8 encoder) remain deferred until M5 and M6 pass.*

---

## 2. Verified Bugnotes (Mandatory Fixes in Milestone 5)

Agents must fix every item below and add dedicated regression tests before running M5 benchmarks. Never weaken an existing test to make a fix pass.

### BUG-1 [Critical] — Stored `reliability` and `flagged` are ignored at query time and during sleep
* **Files:** `src/kv_memory.py` (`_score_key`), `src/consolidation.py` (`sleep`)
* **Root Cause:**
  1. `KVMemory._score_key()` accumulates `entry["reliability"] += h.reliability` and then discards it, overwriting `reliability = float(support / (support + 0.5))`. Sleep decay in `Consolidator.sleep()` therefore has zero effect on retrieval confidence until a record drops below $\tau_{\text{prune}}$ and is deleted.
  2. `Agent.query_feedback()` sets `part.flagged[slot] = True` on $-1$ answers, but nothing in `index_backend.py`, `kv_memory.py`, or `consolidation.py` ever reads `flagged`.
  3. A wrong high-salience record with $\text{importance} > \tau_{\text{prot}}$ remains permanently immune to decay even after being flagged.
* **Required Fix:**
  1. Compute effective per-hit reliability at retrieval time:
     $$r^{\text{eff}}_h = h.\text{reliability} \cdot \begin{cases} \rho_{\text{flag}} & \text{if } h.\text{flagged} \\ 1.0 & \text{otherwise} \end{cases}$$
     with default $\rho_{\text{flag}} = 0.25$ (configurable in `MemoryConfig`). Compute aggregated value reliability as:
     $$R_{\text{val}} = \frac{\sum_{h \in \text{val}} r^{\text{eff}}_h}{\sum_{h \in \text{val}} r^{\text{eff}}_h + 0.5}$$
  2. In `KVMemory._score_key()`, multiply or penalize flagged hits when selecting the winning `top_value` (or apply a configurable score penalty $-\delta_{\text{flag}}$ when `h.flagged` is `True`, default $\delta_{\text{flag}} = 0.15$) so an unflagged competing record beats a flagged wrong one.
  3. In `Consolidator.sleep()`, strip $\tau_{\text{prot}}$ immunity whenever `rec.flagged` is `True` (and apply an accelerated decay multiplier, e.g., $0.5 \cdot \text{factor}$, to flagged slots).

### BUG-2 [Critical] — `c_fast` is phase-shifted by 1 step between write and prediction
* **Files:** `src/agent.py` (`process_observation`)
* **Root Cause:** `process_observation()` builds pre-observation `state` for `_predict()`, then calls `post_state = self.tracker.observe(h_subject, h_ctx)` (which appends step $t$ at shift $0$ and shifts step $t-1$ to shift $1$), and writes candidates using `write_state.fast = post_state.fast`. Because cyclic permutation makes $\rho^k(x)$ nearly orthogonal to $\rho^{k+1}(x)$, every stored record—especially `NEXT` transitions—has its target already baked into `c_fast` and its history shifted by $+1$, making query-time `c_fast` orthogonal to write-time `c_fast`.
* **Required Fix:**
  1. Write all candidates using the **pre-observation** causal fast context `state.fast` (the history *leading up to* step $t$).
  2. Call `self.tracker.observe(h_subject, h_ctx)` **after** candidate writes complete so step $t$ becomes part of the causal context for step $t+1$.

### BUG-3 [Critical] — Missing two-stage WM-to-LTM capture, broken $\Delta P$ wiring, missing online contradictions, and `use_wm=False` bypass
* **Files:** `src/agent.py` (`process_observation`, `answer_query`), `src/eligibility.py`
* **Root Cause:**
  1. When `self.gate(feat)` returns `False`, `process_observation()` executes `continue` *before* `self.wm.add()` and *before* `self.shadow_logger()`, preventing rejected candidates from entering Working Memory or being logged to the shadow buffer.
  2. `self.eligibility.observe_group()` is called *only* when `obs.world_reward != 0.0`, and passes `success = obs.world_reward > 0.0`. Neutral observations (`0.0`) never populate the non-salient $(b, d)$ contingency cells, while hazards (`world_reward = -1.0`) are counted as non-events instead of high-salience negative-valence outcomes.
  3. `consolidator.find_contradictions()` and `resolve_contradiction()` are never called during online `process_observation()`.
  4. In `answer_query()`, returning `ltm_ans` early when `use_wm=False` skips `consolidator.semantic_answer()` fallback.
* **Required Fix:** See **Decision D-2** in Section 3.

### BUG-4 [High] — `DecisionPolicy.fit()` optimizes conditional precision instead of expected task reward
* **Files:** `src/kv_memory.py` (`DecisionPolicy.fit`)
* **Root Cause:** Threshold search evaluates `rewards[answer].sum() / max(1, answer.sum())` (mean reward over *answered* queries only). Answering 1 trivial query out of 1,000 scores $+1.0$, beating 999 correct and 1 wrong ($+0.998$), which pushes `tau_p` to the ceiling ($0.98$).
* **Required Fix:**
  1. Optimize **expected per-query reward** across all samples:
     $$J(\tau_p, \tau_m, \tau_r) = \frac{1}{N} \sum_{i=1}^{N} r_i \cdot \mathbb{I}[\text{answer}_i]$$
     where $r_i = +1$ if answered correctly, $-1$ if answered incorrectly, and $0$ if abstained.
  2. Break ties by higher coverage, then higher $\tau_p$. Keep `min_coverage` as an optional floor.

### BUG-5 [High] — `Consolidator.refresh()` leaks unconsolidated future episodes
* **Files:** `src/consolidation.py` (`refresh`)
* **Root Cause:** `refresh()` calls `self.consolidate(int(1e18))` and then restores `self.last_consolidated_episode_id`, temporarily sweeping and graduating episodes beyond the committed watermark.
* **Required Fix:** If `self.last_consolidated_episode_id < 0`, clear `self.facts` and return a no-op `SleepReport`; otherwise call `self.consolidate(self.last_consolidated_episode_id, epoch=epoch)`.

### BUG-6 [Medium] — Unchecked cycles in `query_multihop()` and 50/50 tie in `ContextTracker.state()`
* **Files:** `src/kv_memory.py` (`query_multihop`), `src/context.py` (`ContextTracker.state`)
* **Root Cause:**
  1. `query_multihop()` does not track `visited` entity IDs, allowing cyclic graphs (`A -> B -> A`) to loop across hops, and accepts an unused second tuple item in `chain`.
  2. `ContextTracker.state(query_context=...)` gives weight $\alpha_{\text{slow}}^0 = 1.0$ to the latest stored context *and* weight `1.0` to `query_context`, causing a 50/50 tie on scene changes.
* **Required Fix:**
  1. Maintain `visited = {int(subject_id)}`; if a hop returns an ID already in `visited`, terminate and abstain (flagging cycle). Accept `chain: Sequence[int]` (keeping backwards-compatible support for `(rel_id, _)` tuples if existing tests pass them).
  2. In `ContextTracker.state(query_context=...)`, age historical slow terms by one step ($\alpha_{\text{slow}}^{n - i}$ for $i \in \{0, \dots, n-1\}$) when `query_context` is supplied at weight $1.0$.

### BENCH-1 [High] — Misimplemented "45% context flips" drift benchmark
* **Files:** `experiments/run_m1.py`
* **Root Cause:** M1's drift benchmark replaced 45% of queries with completely unfamiliar contexts (expecting abstention), rather than flipping 45% of the bits inside valid query contexts (simulating heavy context drift where retrieval should still succeed).
* **Required Fix:** Add `bench_bitflip_context_drift()` in `run_m5.py`:
  * Store $N \in \{1{,}000, 10{,}000\}$ records with $M$ contexts per content key ($M \in \{1, 20\}$).
  * Corrupt query object vectors by $15\%$ random bit flips and query context vectors by $p_{\text{flip}} \in \{0.00, 0.15, 0.30, 0.40, 0.45, 0.48, 0.50\}$ random bit flips (directly on packed/unpacked hypervectors so bit-flip rate is exact).
  * Compare `KVMemory` (factored) vs `TripleBoundMemory` on Top-1 accuracy, wrong rate, abstention rate, and $+1 / 0 / -1$ mean task reward. This directly resolves the open M1 falsification row.

### BENCH-2 [High] — M4 matched write budget forced `Oracle` to write distractors
* **Files:** `experiments/run_m4.py`
* **Root Cause:** With only 20 true facts out of 80 candidates, matching `k_heuristic = 33.5` forced `Oracle` to write 13.5 conflicting distractors, capping accuracy at $0.49$ and driving `NoGate` to $0.00$ via margin collapse.
* **Required Fix:** Evaluate M4/M5 gates in **both** modes inside a real multi-episode `WorldSimEnv` rollout:
  1. **True-capacity matched budget** ($k = k_{\text{true}}$) so `Oracle` is an uncorrupted ceiling.
  2. **Soft write-cost utility** (unconstrained write count):
     $$U_{\text{gate}} = \text{TotalQueryReward} - \kappa_{\text{write}} \cdot N_{\text{writes}}$$
     with $\kappa_{\text{write}} \in \{0.02, 0.05, 0.10\}$, where each gate chooses its own write rate.

---

## 3. Architectural Decisions & Mathematical Contracts for v6

### Decision D-1: Relation-Adaptive Context Weighting (Milestone 5)
A single global weighting ($\omega_{\text{cont}} = 0.65, \omega_{\text{ctx}} = 0.35, \lambda_{\text{fast}} = 0.35$) gives `c_fast` only $12.25\%$ of the retrieval score, starving order-sensitive `NEXT` queries while injecting sequence noise into static `LOCATED_IN` / `ATTR` queries.

Define a per-relation weight table `relation_weights` in `MemoryConfig` passed to `PartitionBackend` and `WorkingMemory`:

| `RelationType` | $\omega_{\text{cont}}$ | $\omega_{\text{ctx}}$ | $\lambda_{\text{fast}}$ | Rationale |
| :--- | :---: | :---: | :---: | :--- |
| `NEXT` | `0.45` | `0.55` | `0.80` | Sequence prediction depends strongly on recent event order (`c_fast`). |
| `LOCATED_IN` | `0.60` | `0.40` | `0.15` | Location depends primarily on situational context (`c_slow`). |
| `CAUSES` | `0.55` | `0.45` | `0.50` | Causal events use both immediate sequence and situation. |
| `OWNS` | `0.75` | `0.25` | `0.10` | Ownership is largely situation-stable with rare contextual exceptions. |
| `CO_OCCURS` | `0.60` | `0.40` | `0.35` | Balanced episodic co-occurrence. |
| `ATTR` | `0.80` | `0.20` | `0.10` | Entity attributes are nearly context-invariant. |

*(Keep a `use_relation_weights: bool = True` toggle in `MemoryConfig` for clean ablation against uniform weights.)*

### Decision D-2: True Two-Stage Capture, Trial-Scoped Salience $\Delta P$, and Full Online Wiring (Milestone 5)
Fix `Agent.process_observation()` and `Agent.answer_query()` to execute the full CLS pipeline cleanly:

1. **Always record $\Delta P$ trials (salient AND non-salient):**
   On every non-query event group with valid `event_group_id != -1`, call:
   ```python
   is_salient = abs(obs.world_reward) > 0.0
   self.eligibility.observe_group(int(obs.event_group_id), sigs, success=is_salient)
   ```
   *Rename the parameter from `success` to `salient` in `EligibilityTracker.observe_group()` (keeping `success` as a deprecated alias for backwards compatibility).* Positive and negative world rewards (`+1` goal, `-1` hazard) both mark `salient=True`, while signed `world_reward` is preserved in slot `valence`. Neutral `world_reward == 0.0` steps properly increment the non-salient cells $(b, d)$ so $\Delta P = P(\text{salient} \mid g) - P(\text{salient} \mid \neg g)$ converges on real WorldSim streams.
2. **Working Memory first, Shadow Log all candidates, then Gate into LTM:**
   For each valid candidate (`subject_id != -1` and `value_id != -1`):
   * Compute pre-write features `feat = self._gate_features(cand, state)` against $M_{-t}$ **before** any LTM write.
   * **Always** insert `cand` into `WorkingMemory` (using pre-observation `state.fast` and current `c_slow`) so short-term working memory holds recent experience even if LTM rejects it. Apply WM state transition if `cand.is_state_transition`.
   * Evaluate `admit = True if self.gate is None else bool(self.gate(feat))`.
   * **Always** emit `self.shadow_logger({... , "admitted": admit})` (for both admitted and rejected candidates) so offline leave-one-out utility training sees the full candidate distribution.
   * Only if `admit` is `True`:
     * If `self.consolidator is not None` and **not** `cand.is_state_transition`, run `find_contradictions()` and `resolve_contradiction()` before/on write so genuine same-context, overlapping-validity factual corrections take effect online.
     * Write to `self.ltm.write(cand, write_state, ...)` where `write_state = ContextState(fast=state.fast, slow=h_ctx)` (or tracker `c_slow` in M6).
     * If `cand.is_state_transition` and `self.consolidator is not None`, call `apply_state_transition()`.
3. **Delayed Capture from WM to LTM on World Salience:**
   When a salient world event arrives (`abs(obs.world_reward) > 0.0`), scan recent same-episode `WorkingMemory` traces within horizon $H_{\text{cap}}$ (default $H_{\text{cap}} = 6$ steps) that were **not yet committed to LTM**. If a trace's signature has $\Delta P(g) > \tau_{\Delta P}$ (default $0.20$) or shares an entity/event bridge with the salient event, promote it into LTM with decayed write reliability $\eta \cdot \lambda_{\text{cap}}^{\Delta t}$ and inherited salience $|R^{\text{world}}_t|$.
4. **Always run Semantic Fallback in `answer_query()`:**
   Remove the early return when `use_wm=False` so `consolidator.semantic_answer()` is consulted whenever LTM (or LTM+WM) abstains.

### Decision D-3: Unified Multi-Episode `WorldSimEnv` Benchmark (Milestone 5)
Add `generate_unified_campaign(num_episodes=10)` to `src/world_sim.py` that combines every capability in one continuous, deterministic campaign:
* Default actor locations across varying situational contexts (to test semantic graduation).
* Contextual exceptions (`ctx_festival` overrides) that must survive graduation.
* Valid `MOVE` state transitions (temporal validity) AND same-context factual contradictions (must resolve).
* Negative-valence `HAZARD` events (`world_reward = -1.0`) preceded by true causal cues (delayed by $1$–$3$ steps) and frequent background distractors (testing live $\Delta P$ and delayed WM-to-LTM capture).
* Pure i.i.d. `NOISE` distractors and look-alike twin decoys (Quadrant B).
* Between episodes: call `consolidator.sleep(epoch, up_to_episode=ep)`.
* Held-out delayed `+1 / 0 / -1` queries at episode end + post-campaign unseen-context queries.

### Decision D-4 [Stage A.5 / Milestone 6]: Associative Entity Resolution (Dropping the ID Oracle)
In Stage A, `KVMemory._score_key()` abstains whenever `subject_id == -1`. In Stage A.5, introduce `src/entity_resolver.py` (`AssociativeEntityResolver`) to resolve ambiguous observations (`subject_id == -1`) using **associative context evidence** without violating Invariant 1.

Given an unresolved query or observation with perceptual vector $x_t$, current context $c_t$, and optional co-occurring/situational evidence $\mathcal{E}_t$ (e.g., observed location $h_{\text{loc}}$ or co-occurring known entity $e_{\text{co}}$):
1. **Perceptual Proposal:** Fetch top-$K_e$ candidates from `EntityStore.match_candidates(x_t, top_k=K_e)` with $\cos(x_t, \mu_e) \ge \tau_{\text{perc}}$ (default $K_e = 4, \tau_{\text{perc}} = 0.70$).
   * If $|\mathcal{C}| = 0$: return `UNRESOLVED_ID`.
   * If $|\mathcal{C}| = 1$ and $\cos(x_t, \mu_{e_1}) \ge \tau_{\text{unique}}$ (default $0.90$) with no look-alike within $\Delta_{\text{twin}} = 0.12$: optionally resolve (or require context confirmation in strict mode).
2. **Associative Likelihood Scoring (Active Inference / Free-Energy Check):**
   For each candidate $e \in \mathcal{C}$, evaluate how well entity $e$'s stored LTM + Semantic associations predict the current situation / co-event evidence:
   * Query `KVMemory` (and `Consolidator.semantic_answer`) for candidate $e$ across available contextual relations (e.g., `LOCATED_IN` matching observed location vector $h_{\text{loc}}$, or `CO_OCCURS` matching known co-actor $e_{\text{co}}$).
   * Let $s_{\text{assoc}}(e) \in [0, 1]$ be the mean calibrated match score between candidate $e$'s predicted targets and the observed situational evidence ($0.0$ if candidate $e$ has no supporting memory).
   * Compute free-energy score and posterior:
     $$E(e) = \beta_{\text{perc}} \cdot s_{\text{perc}}(e) + \beta_{\text{assoc}} \cdot s_{\text{assoc}}(e)$$
     $$P(e \mid x_t, \mathcal{E}_t) = \frac{\exp(E(e))}{\sum_{e' \in \mathcal{C}} \exp(E(e'))}$$
3. **Invariant 1 Safety Gate (No Pure-Similarity Merging):**
   Let $e_{(1)}, e_{(2)}$ be the top two candidates by $E(e)$. Resolve to $e_{(1)}$ **if and only if**:
   $$P(e_{(1)} \mid x_t, \mathcal{E}_t) > \tau_{\text{id}} \;\land\; s_{\text{assoc}}(e_{(1)}) > \tau_{\text{assoc\_min}} \;\land\; \big(s_{\text{assoc}}(e_{(1)}) - s_{\text{assoc}}(e_{(2)})\big) > \tau_{\text{assoc\_margin}}$$
   Otherwise return `UNRESOLVED_ID` (`-1`) and abstain.
   * *Why this preserves Invariant 1:* If Twin A and Twin B look $92\%$ identical and Twin B has **no** association in Quadrant B (or no disambiguating situational cue), $s_{\text{assoc}}(\text{Twin A}) - s_{\text{assoc}}(\text{Twin B})$ fails the safety gate on Quadrant B queries, so the resolver refuses to borrow Twin A's identity from similarity alone. When Twin A *is* seen inside House 1 (which matches Twin A's `LOCATED_IN` memory and not Twin B's), associative evidence breaks the perceptual tie cleanly.

### Decision D-5 [Stage A.5 / Milestone 6]: Surprise-Gated Event Segmentation for `c_slow`
In M1–M4, `Agent` bypassed `ContextTracker`'s slow accumulator with an explicit situational `context_vec` because a fixed leaky EMA smeared the previous scene into the new scene (dropping contextual accuracy from `12/12` to `6/12`).

Upgrade `ContextTracker` in `src/context.py` with **Surprise-Gated Event Segmentation**:
1. Maintain a continuous float32 accumulator $g_t \in \mathbb{R}^D$ (initialized to zeros on episode reset) rather than re-bundling a raw history list every step—this is both $O(D)$ per step and directly C++-ready.
2. When a new environmental context cue $h^{\text{ctx}}_t \in \{-1, +1\}^D$ arrives, measure situational shift (surprise):
   $$\sigma_t = 1 - \max\!\Big(0, \; \frac{1}{D} (h^{\text{ctx}}_t)^\top \operatorname{sign}(g_{t-1})\Big) \in [0, 1]$$
   (with $\sigma_0 = 1.0$ when $g_0 = \mathbf{0}$).
3. Compute the boundary reset gate $r_t \in [0, 1]$:
   $$r_t = \sigma_{\text{sigmoid}}\!\big(k_{\text{seg}} \cdot (\sigma_t - \tau_{\text{seg}})\big)$$
   (defaults: $\tau_{\text{seg}} = 0.55$, $k_{\text{seg}} = 12.0$; or hard threshold mode for ablation).
4. Update the slow situational accumulator:
   $$\alpha_{\text{eff}} = \alpha_{\text{slow}} \cdot (1 - r_t)$$
   $$g_t = \alpha_{\text{eff}} \cdot g_{t-1} + (1 - \alpha_{\text{eff}}) \cdot h^{\text{ctx}}_t$$
   $$c^{\text{slow}}_t = \operatorname{sign}_{\text{hash}}(g_t)$$
   * **Within a noisy scene** ($\sigma_t \approx 0.15 < \tau_{\text{seg}}$): $r_t \approx 0$, so $\alpha_{\text{eff}} \approx \alpha_{\text{slow}} = 0.92$, smoothly averaging out observation noise.
   * **Across a sharp scene cut** ($\sigma_t \approx 0.95 > \tau_{\text{seg}}$, e.g., `ctx_normal` $\to$ `ctx_festival`): $r_t \approx 1$, so $\alpha_{\text{eff}} \approx 0$, cleanly snapping $g_t$ to the new scene without an external boundary oracle.
   * Tie-breaking for exact zeros in $g_t$ uses a deterministic hash of `(episode_id, step_t)` rather than a shared global $b_0$.

---

## 4. Execution Plan & Acceptance Criteria

### Milestone 5 (`milestone-5`, tag `m5`) — Integration Repair & Unified Stage A
**Deliverables:**
* Patch BUG-1 through BUG-6 in `src/kv_memory.py`, `src/consolidation.py`, `src/agent.py`, `src/context.py`, `src/eligibility.py`, and `config.py`.
* Implement D-1 (relation-adaptive weights), D-2 (two-stage WM$\to$LTM capture + salience $\Delta P$ + online contradictions), and D-3 (`WorldSimEnv.generate_unified_campaign()`).
* Add `tests/test_m5_integration.py` ($\ge 12$ regression & integration tests).
* Add `experiments/run_m5.py` saving `reports/m5_results.json`.

**Hard Acceptance Criteria (M5):**
1. **Zero regressions:** All 51 existing tests + all new M5 regression tests pass.
2. **BUG-1 verification:** Flagging a high-salience wrong record strips $\tau_{\text{prot}}$ immunity, reduces its retrieved reliability, and allows an unflagged competing record to win retrieval.
3. **BUG-2 + D-1 verification:** On the M1 multiset-permutation order-sensitive benchmark (`NEXT`), accuracy rises from `0.133` to $\ge 0.70$ (vs `0.000` for `c_slow`-only).
4. **BENCH-1 (True Bit-Flip Drift) verdict:** Sweep $p_{\text{flip}} \in \{0.00, 0.15, 0.30, 0.40, 0.45, 0.48, 0.50\}$ with $15\%$ object bit flips. Report `KVMemory` vs `TripleBoundMemory` accuracy and $+1 / 0 / -1$ reward; formally update the §6 falsification verdict based on the real bit-flip curve.
5. **BUG-4 verification:** `DecisionPolicy.fit()` produces non-degenerate thresholds ($\tau_p < 0.95$) and matches or beats default policy expected reward on held-out noisy/ambiguous queries.
6. **Unified WorldSim Campaign (10 seeds):**
   * `eligibility_groups > 0` during live online play.
   * Live hazard causal recall $\ge 0.90$ and distractor rejection $\ge 0.85$.
   * Online factual contradictions resolved; `MOVE` transitions create $0$ false contradictions.
   * Post-sleep unseen-context recall gain $\ge +40$ pp with $\le 5$ pp exception degradation.
   * **BENCH-2 Live Gate Comparison:** Under both $k = k_{\text{true}}$ and soft write-cost $U_{\text{gate}} = \text{Reward} - \kappa \cdot \text{Writes}$, `ShadowMLPGate` trained on real agent shadow-buffer logs beats `HeuristicGate` and `RateMatchedRandom` with 95% paired bootstrap CI (or triggers explicit removal if it fails on real WorldSim rollouts!).

### Milestone 6 (`milestone-6`, tag `m6`) — Stage A.5 Cognitive Leap
**Deliverables:**
* Implement `src/entity_resolver.py` (`AssociativeEntityResolver`, D-4) and surprise-gated `ContextTracker` (D-5).
* Wire both into `Agent` behind explicit config flags (`enable_associative_resolution`, `use_surprise_gated_context`) for clean A/B ablations.
* Add `tests/test_stage_a5.py` and `experiments/run_m6.py` saving `reports/m6_results.json`.

**Hard Acceptance Criteria (M6):**
1. **Masked-ID Look-Alike Disambiguation (10 seeds):**
   * Mask `subject_id = -1` on $50\%$ of look-alike observations/queries where situational context (location or co-occurring entity) distinguishes Twin A from Twin B.
   * `AssociativeEntityResolver` achieves $\ge 0.85$ correct entity resolution on contextually disambiguated masked twins (vs `0.00` for Stage A strict-ID abstention and $\le 0.50$ for perceptual-only matching).
   * **Invariant 1 Non-Regression:** On Quadrant B (masked look-alike with *no* valid contextual match), false-positive rate remains $\le 0.05$ (abstention $\ge 0.95$).
2. **Surprise-Gated Event Segmentation (10 seeds):**
   * Running `Agent` with `use_surprise_gated_context=True` (no oracle `context_vec` bypass) achieves $\ge 0.92$ accuracy ($\ge 11/12$) on the contextual default/exception episode (recovering from the `6/12` fixed-EMA failure).
   * Within a single noisy scene ($10\%$–$20\%$ cue drift), slow-context similarity stays $\ge 0.55$, while across a scene cut it resets within $1$ step to $\ge 0.85$ match with the new scene.

---

## 5. Updated Falsification & Removal Table (v6)

| Mechanism | Baseline / Ablation | Removal / Simplification Trigger |
| :--- | :--- | :--- |
| **Factored Content + Context Keys** | `TripleBoundMemory` on true bit-flip drift (BENCH-1) | Fails to beat `TripleBound` by $\ge 15$ pp at $45\%$ context bit flips + $15\%$ object flips |
| **Relation-Adaptive Context Weights (D-1)** | Uniform `(0.65, 0.35, 0.35)` | Fails to raise `NEXT` permutation accuracy above `0.50` or hurts `LOCATED_IN` by $> 2$ pp |
| **Two-Stage WM$\to$LTM Delayed Capture (D-2)** | Direct LTM write without delayed capture | Fails to improve hazard-campaign utility or distractor rejection on unified WorldSim |
| **Live `ShadowMLPGate` on WorldSim** | `HeuristicGate` under soft write cost $U_{\text{gate}}$ | Fails to beat `HeuristicGate` (95% paired bootstrap CI across 10 seeds) on real WorldSim rollouts $\implies$ remove MLP and keep `HeuristicGate` |
| **Associative Entity Resolution (D-4)** | Stage A strict-ID abstention & perceptual-only | Fails to hit $\ge 0.85$ masked-twin accuracy OR exceeds $5\%$ false positives on Quadrant B |
| **Surprise-Gated `c_slow` (D-5)** | Fixed-EMA `ContextTracker` & oracle bypass | Scores $< 0.90$ on contextual episode without oracle bypass OR loses stability under within-scene noise |

---

## 6. Agent Engineering Protocol

1. **Git Hygiene:** Execute M5 on branch `milestone-5` (tag `m5`), merge `--no-ff` to `main`, then execute M6 on `milestone-6` (tag `m6`), merge `--no-ff` to `main`.
2. **No Unlogged Pilots:** Every number cited in `REPORT.md` must come from a saved `reports/m*_results.json` artifact produced by a reproducible script in `experiments/`.
3. **Strict Honesty:** If a mechanism triggers its Section 5 removal criterion on the real unified WorldSim campaign (for example, if `ShadowMLPGate` beats `HeuristicGate` only on synthetic features but not on live WorldSim rollouts), document the negative result explicitly and follow the removal rule.
4. **Verification Command:** Run `pytest -q` and regenerate `reports/m5_results.json` / `reports/m6_results.json` after the final edit on each milestone.