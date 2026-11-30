# HDC-KV Adaptive Associative Intelligence — M0–M4

Реализация спецификации `hdc_kv_adaptive_associative_intelligence_spec_v5_1.md`:
Stage A (oracle-assisted) ассоциативная память на биполярных HDC-векторах с
раздельными LTM/WM, trial-scoped ΔP, эпохальной консолидацией и
plasticity-gate абляциями.

## Быстрый старт

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q          # 51 passed
```

В текущем окружении использовался готовый интерпретатор
`/root/.venv-wsp/bin/python` (Python 3.13.5, NumPy 2.5.4, PyTorch 2.11).

## Эксперименты

```bash
python -m experiments.run_m0   # 2x2, contextual baselines
python -m experiments.run_m1   # SimHash, 2x2, 200 contexts, drift, calibration, arena
python -m experiments.run_m2   # 4-regime epistemic matrix, Delta-P, WorldSim
python -m experiments.run_m3   # epochs, decay, contradictions, graduation
python -m experiments.run_m4   # matched-budget gates, 10-seed bootstrap CIs
```

Сырые результаты: `reports/m0..m4_results.json`.  
Полный отчёт с числами, отклонениями и решениями по критериям фальсификации:
[`REPORT.md`](REPORT.md).

## Структура

- `config.py` — SimConfig / AbstentionConfig / MemoryConfig.
- `src/` — M0–M4 модули (см. шапки файлов).
- `tests/` — 51 acceptance/regression tests.
- `experiments/` — воспроизводимые benchmark runner’ы.

## Git

`main` содержит все milestone-ветки (`milestone-0` … `milestone-4`,
теги `m0` … `m4`). M4 REINFORCE удалён из рабочей архитектуры по критерию
фальсификации; `ShadowMLPGate` оставлен как экспериментальный gate.
