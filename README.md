# HDC-KV Adaptive Associative Intelligence — M0–M6

Implementation of `hdc_kv_adaptive_associative_intelligence_spec_v5_1.md` and the v6 M5/M6 integration specification:
Stage A (oracle-assisted) associative memory over bipolar HDC vectors with
separate LTM/WM, trial-scoped ΔP, epoch-watermarked consolidation and
plasticity-gate ablations.

## Quick start

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q          # 79 passed
```

The recorded environment used `/root/.venv-wsp/bin/python` (Python 3.13.5,
NumPy 2.5.4, PyTorch 2.11).

## Experiments

```bash
python -m experiments.run_m0   # 2x2, contextual and hazard baselines
python -m experiments.run_m1   # SimHash, 2x2, 200 contexts, drift, calibration, arena
python -m experiments.run_m2   # four-regime epistemic matrix, Delta-P, WorldSim
python -m experiments.run_m3   # epochs, decay, contradictions, graduation
python -m experiments.run_m4   # matched-budget gates, 10-seed bootstrap CIs
python -m experiments.run_m5   # v6 integration repair, bit-flip drift, unified campaign
python -m experiments.run_m6   # Stage A.5 entity resolution + surprise-gated context
```

Raw results: `reports/m0..m6_results.json`.  
Full report with numbers, deviations and falsification decisions:
[`REPORT.md`](REPORT.md).

## Layout

- `config.py` — SimConfig / AbstentionConfig / MemoryConfig.
- `src/` — M0–M6 modules (including `entity_resolver.py` and `surprise_context.py`).
- `tests/` — 79 acceptance/regression tests.
- `experiments/` — reproducible benchmark runners.

## Git

`main` contains all milestone branches (`milestone-0` … `milestone-6`,
tags `m0` … `m6`) and the final report. M4 REINFORCE was removed from the
working architecture by the falsification criterion. The live M5 campaign also
removed `ShadowMLPGate` from the working path; `HeuristicGate` remains the supported gate.
Stage A.5 modules are available behind Agent flags.
