# HDC-KV Adaptive Associative Intelligence — отчёт по M0–M4

Репозиторий: `/home/bob/Documents/Code/altai`  
Спецификация: `hdc_kv_adaptive_associative_intelligence_spec_v5_1.md` (v5.1)  
Итоговый статус: **M0–M4 реализованы, 51 pytest-тест проходит, все эксперименты воспроизводимы командами из раздела «Запуск».**

---

## 1. Краткий итог

| Milestone | Статус | Главный измеренный результат |
|---|---|---|
| **M0** | Готов | 6/6 тестов; 2×2: все baseline’ы проходят A/C/D и проваливают B (pass rate 0.0); TripleBound на contextual episode: mean reward **1.000** |
| **M1** | Готов | KVMemory: 2×2 pass rate **1.00** по всем квадрантам; SimHash angular MAE **0.0125**; арена **2118 B/slot** ≤ 2208; generational safety — все проверки true |
| **M2** | Готов | ΔP истинной причины **0.810** против дистрактора **0.018**; random-seen: WM echo error **0.105** vs LTM **0.484**; random-unseen WM **0.659**; WorldSim queries **12/12** |
| **M3** | Готов | retry `sleep(1)` побитово идентичен; редкая запись выживает 20 эпох, обычная удалена; graduation даёт **+70 п.п.** recall на unseen-контексте при exception recall **1.00**; revoke факта работает |
| **M4** | Готов | ShadowMLP F1 **0.567** vs Heuristic **0.341**, paired bootstrap 95% CI **[0.153, 0.304]** → MLP остаётся; REINFORCE F1 **0.021**, Δ vs ShadowMLP CI **[-0.633, -0.455]** → выведен из архитектуры |

Главный отрицательный результат: **критерий «Factored Content + Context Keys бьёт TripleBound на ≥15 п.п. при 200 contexts/key или 45% context flips» не подтверждён** на реализованных бенчмарках (подробно в §3.4 и §7). Механизм оставлен из-за identity-gating (квадрант B: 100% против 0% у всех baseline’ов), но заявлять преимущество по 200 контекстам нет оснований.

---

## 2. Среда, структура, git

### 2.1 Окружение

Фактически использовалось:

| Компонент | Версия |
|---|---|
| Python | 3.13.5 |
| NumPy | 2.5.4 (`np.bitwise_count` доступен) |
| PyTorch | 2.11.0+cu128 (CPU-режим для MLP; CUDA не требуется) |
| pytest | 9.2.0 |
| scipy | 1.18.1 (установлен, но в итоговом коде не используется) |

Интерпретатор: `/root/.venv-wsp/bin/python` (системный Python не содержал NumPy). Для чистой установки:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

`requirements.txt`: `numpy>=1.26`, `torch>=2.2`, `pytest>=8`.

### 2.2 Структура репозитория

```text
config.py                  # SimConfig, AbstentionConfig, MemoryConfig
src/
  entity_store.py          # M0: int64 identity, perceptual lookup != merge
  relation_proposer.py     # M0: Stage A WorldEvent -> CandidateRelation
  world_sim.py             # M0: WorldSimEnv, 2x2, contextual episodes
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
tests/                     # 51 тест
experiments/run_m0..m4.py  # воспроизводимые эксперименты
reports/m0..m4_results.json# сырые измеренные результаты
pytest.ini
requirements.txt
REPORT.md                  # этот файл
```

### 2.3 Git

Репозиторий инициализирован с исходными артефактами, затем каждый milestone — отдельная ветка с тегом:

```text
main
├── milestone-0  tag m0
├── milestone-1  tag m1
├── milestone-2  tag m2
├── milestone-3  tag m3
└── milestone-4  tag m4
```

Каждый milestone вливался в `main` через `--no-ff`; история сохраняет отдельные коммиты по M1–M4 и отдельный коммит с расширенными M1-экспериментами.

---

## 3. Milestone 0 — среда, сущности, оракульный парсер, baseline’ы

### 3.1 Что сделано

- Исходные файлы переименованы в структуру спецификации: `project_configuration.py → config.py`, `persistent_entity_store.py → src/entity_store.py`, `stage_a_oracle_assisted_relation_proposer.py → src/relation_proposer.py`, `stateful_worldsim_environment.py → src/world_sim.py`, `milestone_0_baselines_and_evaluator.py → src/baselines.py`, `milestone_0_pytest_suite.py → tests/test_world_sim.py`.
- `EntityStore`: int64 ID, `resolve_identity` принимает только `explicit_id`/`confirmed_id`, перцептивное сходство никогда не резолвит identity; look-alike пары с контролируемым cosine.
- `RelationProposer`: Stage A, превращает структурированные события в `CandidateRelation`; поддержаны `NEXT`, `LOCATED_IN`, `OWNS`, `CAUSES`, `CO_OCCURS`, `ATTR`; `MOVE` помечается как state transition.
- `WorldSimEnv`: детерминированный 2×2 benchmark (A/B/C/D), contextual episode с default/exception правилами, шумовыми дистракторами и отложенными запросами, а также hazard episode: `CAUSES actor -> hazard` с `world_reward=-1`, `hazard -> location` и безопасный `MOVE`; отложенные запросы `CAUSAL`, `HAZARD_LOC`, `SAFE_MOVE`.
- Baseline’ы: `PlainKNNMemory`, `NoContextMemory`, `TripleBoundMemory` (элементное связывание subject·rel·context), `FIFOMemory`; evaluator с reward +1/0/−1 и разбивкой по квадрантам.
- `experiments/run_m0.py` — 5 seed’ов, JSON и markdown-таблица.

### 3.2 Найденные проблемы исходного M0 и исправления

1. **Несовпадение имён файлов и импортов.** Код импортировал `config`, `src.entity_store`, `src.relation_proposer`, `src.world_sim`, `src.baselines`, но файлы лежали плоско. Исправлено структурой.
2. **Некорректный масштаб шума.** `obs_noise_std = 0.12` и `context_noise_std = 0.10` — это per-dimension σ. При `embed_dim = 128` ожидаемый косинус между двумя независимыми наблюдениями одной сущности равен `1/(1 + d·σ²)`. Для σ=0.12 это **0.3518**, то есть повторные наблюдения одной сущности становились почти ортогональными; все M0-ожидания («высокое сходство у same entity») рушились. Дефолты откалиброваны: σ=0.02 → cos ≈ **0.9516**, look-alike остаются в диапазоне 0.88–0.95.
3. **Порог abstention у PlainKNN маскировал failure на квадранте B.** При σ=0.08 twin_b имел сходство ~0.51 с twin_a, порог `min_similarity=0.50` заставлял baseline абстенироваться, и тест «PlainKNN проваливает B» проходил по неверной причине. Порог снижен до **0.30**, чтобы baseline честно отвечал и ошибался на look-alike.

### 3.3 Результаты M0 (5 seed’ов)

2×2 (pass rate по квадрантам; pass = правильный ответ или abstention там, где ассоциации нет):

| Memory | A | B | C | D | mean reward |
|---|---:|---:|---:|---:|---:|
| PlainKNN | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |
| NoContext | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |
| TripleBound | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |
| FIFO | 1.00 | **0.00** | 1.00 | 1.00 | 0.250 |

Contextual episode (12 запросов на seed):

| Memory | mean reward | DEFAULT pass | EXCEPTION pass |
|---|---:|---:|---:|
| PlainKNN | 0.033 | 0.63 | 0.40 |
| NoContext | 0.000 | 0.00 | 1.00 |
| TripleBound | **1.000** | 1.00 | 1.00 |
| FIFO | 0.000 | 0.00 | 0.00 |

Hazard episode (8 событий/seed, 24 запроса; `world_reward=-1` у hazard, 0 у safe move):

| Memory | mean reward | accuracy | wrong | abstain | CAUSAL | HAZARD_LOC | SAFE_MOVE |
|---|---:|---:|---:|---:|---:|---:|---:|
| PlainKNN | **0.683** | **0.842** | 0.158 | 0.000 | 1.00 | 0.53 | 1.00 |
| NoContext | 0.667 | 0.833 | 0.167 | 0.000 | 1.00 | 0.50 | 1.00 |
| TripleBound | 0.658 | 0.725 | 0.067 | 0.208 | 1.00 | 0.20 | 0.97 |
| FIFO | 0.333 | 0.500 | 0.167 | 0.333 | 0.50 | 0.50 | 0.50 |

После устранения cross-suite загрязнения (fresh memory на каждый suite) hazard suite выигрывает PlainKNN по mean reward (0.683), NoContext близко (0.667), TripleBound хуже (0.658). Причина — `HAZARD_LOC`: одна и та же hazard используется несколькими акторами, и context-binding TripleBound не может различить их локации (pass 0.20), тогда как простая перезапись ключа `(rel, subject)` частично спасает. Это полезный отрицательный контроль: контекстное связывание не является универсально лучшим. Первый прогон (с общими для всех suite memory) давал смещённые числа; в отчёте и JSON — только fresh-memory значения.

### 3.4 Почему получилось именно так

- Все baseline’ы, кроме TripleBound, игнорируют контекст, поэтому на contextual episode либо перезаписывают default исключением (NoContext), либо вытесняют ассоциации шумом (FIFO), либо путают default/exception (PlainKNN).
- TripleBound связывает subject·rel·context и на чистом contextual episode решает задачу идеально (1.000; после fresh-memory rerun), но **не разделяет identity и similarity**: на квадранте B он, как и все, отвечает локацией look-alike. Это ровно та проблема, ради которой вводится `EntityStore` + identity-gating в M1.
- Abstention на квадранте D у всех — следствие отсутствия записей `OWNS`, а не интеллекта.
- Hazard suite показывает обратную сторону TripleBound: при повторяющихся hazard-сущностях и двух контекстах (storm/normal) связанный ключ теряет точность на `HAZARD_LOC` (0.20), тогда как простая перезапись `(rel, subject)` частично спасает. Это ещё один аргумент, что 200-context критерий надо проверять на адверсариальном, а не на случайном наборе.

---

## 4. Milestone 1 — HDC-операции, контексты, точный индекс, KV-арена

### 4.1 Что сделано

**`src/hdc_ops.py`**
- `pack_bipolar`/`unpack_bipolar`: ±1 → uint64 (LSB-first), D=4096 → 64 слова = 512 B.
- `popcount`: `np.bitwise_count` с LUT-fallback; `hamming_similarity = 1 − 2·popcount(xor)/D`.
- `bundle`: взвешенное большинство; ничьи разрешаются **детерминированным хешем отсортированных packed-входов и их весов** (blake2b → seed → биты). Общего `b0` нет; результат не зависит от порядка входа.
- `bind` = XOR; `permute` = циклический сдвиг.
- `SimHashProjection`: строки R L2-нормированы, D×d, заморожены; `calibrate` измеряет bit balance (RMS/max), cross-bit correlation, MAE против `1 − 2·arccos(cos)/π`.

**`src/context.py`**
- `ContextTracker`: `c_fast = Σ α_fast^{t−i} · ρ^{t−i}(event_i)` (порядок важен), `c_slow = Σ α_slow^{t−i} · context_i` (без ρ); отдельные истории, ограничение 64 токена.
- `direct_context_state(context)` — кодирование явной ситуации Stage A без истории.

**`src/index_backend.py`**
- `PartitionBackend` на каждую relation: SoA-массивы `content`, `fast`, `slow`, `value` (uint64), метаданные (`subject_id`, `value_id`, `record_id`, `generation`, `valid_from/until`, `reliability`, `salience`, `valence`, `flagged`, `episode_id`).
- `search(top_k=None)` скорит **все активные слоты**; никакого stage-1 truncation. Композитный скор: `0.65·content + 0.35·(0.35·fast + 0.65·slow)`.
- Generational handles: слот переиспользуется с `generation += 1`; старый handle после invalidation/reuse не читается.
- Валидность полуоткрытая `[valid_from, valid_until)`; это позволяет state transition в шаг t не пересекаться с новой записью.

**`src/kv_memory.py`**
- `KVMemory`: content_key = `h_subject` внутри партиции rel (Option A); value = `h_value`.
- Identity-gating: записи с `subject_id == -1` или `value_id == -1` не пишутся; при запросе evidence — только записи с тем же ненулевым `subject_id`; запрос с `subject_id == -1` всегда abstain.
- `QueryAnswer`: `value_id`, calibrated `confidence`, `margin`, `reliability`, `abstained`, `source`, hits, features.
- `DecisionPolicy`: логистическая калибровка `features → P(correct)` (Newton, L2); затем grid-search порогов `(τ_p, τ_m, τ_r)` по validation samples. Reliability = `support/(support+0.5)`.
- Multi-hop: `P = Π P(correct_step) · γ_hop^{k−1}`, финальный порог применяется к произведению.
- Arena: 4 packed-вектора + метаданные; измерено **2118 B/slot** при D=4096 (бюджет 2208).

### 4.2 Калибровка SimHash

4096 калибровочных векторов, D=4096, d=128, 8192 пар:

| Метрика | Значение |
|---|---:|
| bit balance RMS | 0.0157 |
| bit balance max deviation | 0.0576 |
| mean absolute cross-bit correlation | 0.0469 |
| angular similarity MAE | **0.0125** |

Cross-bit correlation ~0.047 измерена на первых 256 из 4096 бит (`calibrate` использует `min(256, hdc_dim)`). Это не дефект калибровки, а следствие 4096 случайных гиперплоскостей в 128-мерном пространстве: для случайных единичных строк `E|corr| ≈ (2/π)·sqrt(2/(πd)) ≈ 0.045`. Нулевого значения при d≪D достичь нельзя без ортогонализации, которая сломала бы несмещённость.

### 4.3 2×2 через KVMemory

| Метод | A | B | C | D |
|---|---:|---:|---:|---:|
| **KVMemory** | **1.00** | **1.00** | **1.00** | **1.00** |
| PlainKNN | 1.00 | 0.00 | 1.00 | 1.00 |
| NoContext | 1.00 | 0.00 | 1.00 | 1.00 |
| TripleBound | 1.00 | 0.00 | 1.00 | 1.00 |
| FIFO | 1.00 | 0.00 | 1.00 | 1.00 |

KVMemory выигрывает ровно за счёт identity-gating: на запрос twin_b (у которого нет записи) evidence после фильтра по `subject_id` пуст → abstain, а не заимствование локации twin_a.

### 4.4 200 contexts/key и 45% context flips

**Чистый benchmark** (5 ключей × 200 контекстов, D=1024, без шума): KVMemory **1.00**, TripleBound **1.00**.

**Noise sweep** (5 ключей × 200 контекстов, D=512, 128-мерные векторы, per-dim σ):

| σ | KV accuracy | KV wrong | KV abstain | TB accuracy | TB wrong | TB abstain |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 |
| 0.05 | 0.925 | 0.000 | 0.075 | **0.996** | 0.001 | 0.003 |
| 0.08 | 0.214 | 0.003 | 0.783 | **0.273** | 0.108 | 0.619 |

**45% context flips** (запрос под незнакомым контекстом; правильное поведение — abstain): при flip rate 0/0.15/0.30/0.45/0.60/0.90 все методы дают pass rate **1.00**, accuracy падает с 1.00 до 0.053, abstention растёт с 0 до 0.947. На 0.45: accuracy **0.533**, wrong **0.000**, abstain **0.467** — у KVMemory, TripleBound и default/calibrated политик одинаково.

**Вывод:** критерий фальсификации из §6 спецификации **не выполнен**: преимущества ≥15 п.п. нет; при σ=0.05 TripleBound даже точнее. Причины разобраны в §7.

### 4.5 Calibrated abstention

Два бенчмарка:

1. **Synthetic context-flip benchmark, zero-risk curve.** Это `bench_calibrated_abstention` в `run_m1.py`: синтетические ключи/контексты с 30% flipped-контекстов, не `WorldSimEnv`. Калибровка на train, ECE теста **0.0112**; risk=0 до coverage ≈0.50, затем risk растёт до 0.413 при coverage=1.0. Default-политика на этом наборе даёт те же accuracy/abstain, что и calibrated: оба порога отсекают незнакомые контексты. Реальный WorldSim-результат — §5.4 (12/12), без ECE/risk-curve.
2. **Ambiguous context pairs** (10 ключей × 10 контекстов × 5 seed’ов, D=256, σ=0.06; 50% запросов имеют два конкурирующих значения под одним контекстом):

| Политика | correct | wrong | abstain |
|---|---:|---:|---:|
| Default `(0.35, 0.05, 0.50)` | 262 | 4 | 234 |
| Calibrated | 261 | **2** | 237 |

Снижение ошибок **50%** ценой одного потерянного верного ответа; ECE **0.054**. Выигрыш скромный, потому что default-порог margin уже отсекает большинство действительно неоднозначных пар; калибровка добивает пограничные.

### 4.6 c_fast ablation (order-sensitive queries)

30 order-sensitive NEXT-запросов (10 seed’ов; одинаковый content и c_slow, различается только порядок истории):

| Вариант | Accuracy |
|---|---:|
| `c_fast + c_slow` | **0.133** |
| только `c_slow` (fast=0) | **0.000** |

Прирост **+13.3 п.п.** при цене +512 B/slot. Это слабее первоначального pilot-результата (0.70) потому что теперь истории — перестановки одного multiset, а не разные элементы; остаётся только чистый order-сигнал. Критерий удаления (`<2%` прироста) всё равно не срабатывает: канал остаётся.

### 4.7 Арена и generational safety

| Метрика | Значение |
|---|---:|
| Bytes/slot при D=4096 | **2118** |
| Бюджет спецификации | 2208 |
| 100 000 слотов | 211.8 MB |
| 120 000 слотов | 254.16 MB |
| initial reads | true |
| invalidate blocks read | true |
| slot reuse stales old handle | true |

### 4.8 Что не сработало и почему

- **Критерий 200 contexts / 45% flips не подтверждён.** Случайные ортогональные контексты при D≥512 делают задачу лёгкой: точный per-record TripleBound не страдает от «утечки» контекста, а при незнакомом контексте оба метода просто abstain’ят. Чтобы критерий имел смысл, нужен либо адверсариальный benchmark с похожими контекстами и перегрузкой (>200 контекстов/ключ), либо baseline в виде суперпозиционной памяти с одним агрегированным ключом, а не per-record exact.
- **Kalibraция даёт мало на синтетическом context-flip наборе.** Пороги оптимизируют условную точность ответа, поэтому coverage падает; на zero-risk наборе default уже оптимален. Это не ошибка реализации, а свойство распределения; на реальном WorldSim ECE/risk-curve не измерялись.
- **c_slow в агенте — явный ситуационный код, а не recency-weighted история.** В pilot-прогоне (не входит в JSON-артефакты) использование `ContextTracker.state()` для c_slow на WorldSim contextual episode давало 6/12 против 12/12 у явного situational-кода: recency-смесь всех контекстов эпизода размывала текущую ситуацию. В агенте c_slow = `h(current context)`, а order-sensitive часть остаётся в c_fast. Это осознанное отклонение от буквальной формулы; воспроизводимого артефакта для 6/12 нет. Воспроизводимый `c_fast`-ablation на перестановках одного multiset даёт 0.133 vs 0.000 (+13.3 п.п.).

---

## 5. Milestone 2 — раздельный credit, eligibility, online-агент

### 5.1 Что сделано

**`src/temporal_processor.py`**
- Отдельные `SourceProgress` для `ltm`, `wm`, `joint`; bounded EMA ошибки и bounded EMA дельты.
- Два канала: `online` (прогноз перед записью) и `heldout` (probe без обучения). `epistemic_progress(source)` читает held-out дельту, поэтому WM-эхо не считается обучением.

**`src/eligibility.py`**
- `EligibilityTracker.observe_group(group_id, signatures, success)`: не более одного trial на `event_group_id` для каждого signature; replay идемпотентен.
- `Signature = (rel_id, subject_id, value_id)`; sentinel `-1` никогда не матчится.
- `Contingency(a,b,c,d)`, сглаженные `P(S|g)`, `P(S|¬g)`, `ΔP`.
- `write_weights`: pragmatic = `|world_reward|·(1+ω_w·max(0,ΔP))`, epistemic = `max(0,ΔP)`; `apply_query_feedback` только флагует record_id, не меняя ΔP/salience.

**`src/agent.py`**
- `WorkingMemory` — recent-episodic буфер (источник WM-эха), отдельный от LTM.
- Online loop: предсказание до записи → ошибки LTM/WM/joint → обновление контекста → запись кандидатов → (опционально) gate.
- `answer_query`: LTM + WM, выбор по confidence; если оба abstain — semantic fallback (M3).
- `query_feedback`: при −1 флагует contributing LTM hits или semantic provenance; никогда не повышает salience.

### 5.2 4-regime epistemic matrix (5 seed’ов)

Ошибки — held-out probe EMA после обучения.

| Regime | LTM error | WM error | joint error | Δ LTM | Δ WM | Δ joint |
|---|---:|---:|---:|---:|---:|---:|
| stable seen | 0.084 | 0.084 | 0.084 | +0.034 | +0.034 | +0.034 |
| stable unseen order/context | 0.256 | 0.256 | 0.256 | +0.038 | +0.038 | +0.038 |
| random seen (WM echo) | **0.484** | **0.105** | 0.105 | −0.014 | +0.037 | +0.037 |
| random unseen | 0.631 | **0.659** | 0.750 | −0.011 | **−0.023** | −0.028 |

Ключевой trap: на случайной последовательности, которую WM запомнил, online/seen-канал показывает низкую ошибку и **положительную** Δ WM (+0.037), но на unseen continuation WM ошибается 0.659, а held-out Δ отрицательна (−0.023). Именно поэтому epistemic progress читается из held-out, а не из WM-эха. После включения temporal `at_time` в Agent (M2 audit fix) stable-unseen вырос с 0.084 до 0.256: unseen-контекст/порядок теперь честно отделяется от записей с тем же шагом из других эпизодов.

### 5.3 Trial-scoped ΔP и distractor rejection

400 групп/seed, 5 seed’ов:

| Метрика | Значение |
|---|---:|
| true ΔP (mean) | **0.810** |
| distractor ΔP (mean) | **0.018** |
| true relevant rate (θ=0.5) | 1.00 |
| distractor relevant rate (θ=0.2) | 0.00 |
| duplicate group counts после 50 replay’ев | `(1, 0, 0, 0)` |
| shuffled replay identical | 1.00 |

То есть повторные трассы одного события не раздувают `a/b/c/d`, а порядок replay не влияет на контингенцию.

### 5.4 End-to-end WorldSim

Contextual episode, 5 seed’ов: **correct 1.00, wrong 0.00, abstain 0.00**, источник — LTM. Query feedback при −1 флагует запись и не меняет `salience`/`valence` (проверка `query_feedback_flags_without_salience_change = true`).

### 5.5 Что не сработало и почему

- **Joint error — это трёхуровневое правило, не просто OR.** `agent.py` ставит 0, если хотя бы один источник прав; 0.5, если оба abstain; 1.0 иначе. Поэтому «один abstain + один wrong» даёт joint=1.0, хуже каждого источника (видно в random-unseen: joint 0.750 > LTM 0.631 и WM 0.659). Диагностика показывает не только наличие правильного ответа, но и штраф за конфликт abstain/wrong; это надо учитывать при интерпретации.
- **Δ-дельты маленькие** (0.03) из-за EMA с β=0.2 и коротких probe-последовательностей; для отчётности важнее сами ошибки, чем знак дельты.
- **Eligibility не получает сигнала в M2 WorldSim-прогоне:** используется contextual episode, где `world_reward` всегда 0, поэтому `observe_group` не вызывается (`eligibility_groups = 0`). Hazard episode с `world_reward=-1` добавлен в M0, но Agent/eligibility на нём не прогонялись. ΔP проверен на синтетических группах, а не на сквозном WorldSim-награждении.
- **WM-эхо чувствительно к capacity.** Эксперименты используют `wm_capacity=15` (примерно одна последовательность из 7 переходов × 2 кандидата). Отдельного артефакта для capacity-32 сравнения нет; trap зафиксирован как свойство конкретного бюджета WM, а не универсальный закон.

---

## 6. Milestone 3 — консолидация, противоречия, graduation

### 6.1 Что сделано

**`src/consolidation.py`**
- `last_consolidated_episode_id`, `last_decay_epoch`.
- `sleep(epoch)`: `epoch <= last_decay_epoch` — строгий no-op. Новый epoch применяет decay один раз и обновляет/graduating факты на уже известном `last_consolidated_episode_id`; новые эпизоды требуют `up_to_episode`/`consolidate`.
- Decay: `importance = reliability·(1+salience)`; при `importance > tau_prot` запись защищена; иначе `r' = r·(λ_base + (λ_max−λ_base)·r)`; при `r' < tau_prune` — prune.
- `consolidate(episode_id)`: группировка активных записей по `(rel, subject, value)`; graduation при:
  - ≥ `grad_min_episodes` различных эпизодов;
  - max cross-context similarity после кластеризации похожих контекстов < `grad_max_ctx_sim`;
  - support share ≥ `grad_min_support_share`.
- `SemanticFact` хранит `record_ids`, `episodes`, reliability, share; `revoke_record`/`refresh` пересобирают факты из активных записей.
- `find_contradictions`: same non-null subject+rel, different non-null value, context similarity ≥ threshold, **пересечение полуоткрытых интервалов** `[valid_from, valid_until)`.
- `resolve_contradiction` инвалидирует старую запись и отзывает её semantic support.
- `apply_state_transition`: для MOVE-события ставит `valid_until = step` предыдущим записям, не создавая contradiction.
- `semantic_answer`: context-free fallback, confidence `1−0.5^{support_episodes}`, reliability = support share.

**Интеграция в Agent:** `attach_consolidator`, semantic fallback только если LTM/WM abstain, обработка state transition при записи.

### 6.2 Результаты

Первые три проверки (`epoch_idempotency`, `rare_survival`, `contradiction_and_transition`) — детерминированные single-run проверки; только `graduation` усреднён по 5 seed’ам (42–46).

| Проверка | Результат |
|---|---|
| `sleep(1)` применён | 1.00 |
| повторный `sleep(1)` применён | **0.00** (`retry-idempotent`) |
| состояние после retry идентично | **1.00** |
| `sleep(2)` меняет reliability | 1.00 |
| rare salient alive после 20 эпох | **1.00**, reliability 0.90 |
| common pruned | **1.00** |
| same-context contradictions | 1 |
| old invalidated | 1.00 |
| transition superseded | 1.00 |
| false contradictions на transition | **0.00** |
| query at t=4 → old | 1.00 |
| query at t=5 → new | 1.00 |
| graduated facts | 1.00 |
| episodic unseen correct | 0.30 |
| semantic unseen correct | **1.00** |
| **unseen recall gain** | **+70 п.п.** |
| exception recall before graduation | 1.00 |
| exception recall after graduation | **1.00** |
| exception degradation | **0 п.п.** |
| fact revoked after episode invalidation | 1.00 |
| partial invalidation: provenance 29/30 | проверено тестом |

### 6.3 Что не сработало и почему

- **Graduation требует явного вызова.** Нет автономного «ночного» scheduler’а: `consolidate`/`sleep(up_to_episode=...)` вызывает эксперимент/агент. Это соответствует watermark-контракту, но не автоматизировано.
- **Кластеризация контекстов обязательна.** Без неё три повтора одного exception-контекста дают max ctx similarity 1.0 и группа никогда не graduating’ится; с кластеризацией повтор одной и той же ситуации не считается diversity. Это не описано буквально в спецификации, но необходимо для работоспособности критерия.
- **Semantic fallback не исправляет уверенно неверный episodic ответ.** Если LTM отвечает (пусть и неверно) с прохождением порогов, semantic не вызывается. Это сознательный приоритет exception override.
- **Факты пересчитываются из активных записей при каждом consolidate.** Это упрощает revocation, но стоимость O(active slots × groups); для 120k слотов нужен инкрементальный вариант.
- **`sleep(epoch)` делает один decay-шаг на новый watermark, без catch-up за пропущенные эпохи.** Если вызвать `sleep(10)` после `sleep(1)`, decay применится один раз, а не девять. Это соответствует проверенному сценарию «advance by 1», но не является полным календарным catch-up; для него нужен цикл по эпохам.
- **Graduation рассматривает только открытые записи** (`valid_until == INT64_MAX`); state-transition записи с конечным `valid_until` исключены, чтобы историческая локация не воскресала как текущий semantic fact.
- **`sleep(epoch)` обновляет факты на уже известном `last_consolidated_episode_id`** (post-decay refresh/graduation). Новые эпизоды в факты не попадают, пока не передан `up_to_episode` или не вызван `consolidate`; это сохраняет watermark-контракт, но не заменяет явную консолидацию новых эпизодов.
- **Temporal queries требуют явного `at_time`.** После state transition старый и новый слоты оба активны; `KVMemory.query(at_time=None)` не знает, на какой момент отвечать, и при конфликте значений abstain’ит. `Agent.answer_query(query, at_time=...)` и online `_predict` теперь прокидывают время; для внешних запросов `at_time` нужно передать явно.

---

## 7. Milestone 4 — plasticity gates и bootstrap CI

### 7.1 Что сделано

**`src/plasticity_gate.py`**
- Контракт 9 признаков: confidence, margin, reliability, existing, |reward|, signed reward, ΔP, state_transition, multi_valued.
- `HeuristicGate`: `1.5·|reward| + 0.8·max(0,ΔP) + 0.25·novelty − 0.20·confidence ≥ 0.55`.
- `RateMatchedRandom`: тот же expected write rate.
- `ShadowBuffer`: M<sub>−t</sub>-features + post-hoc utility labels.
- `ShadowMLPGate`: 9→16→8→1 MLP, BCE, Adam, seed, `predict_proba_batch`/`select_top_k`; потокобезопасно для CPU (torch threads=1).
- `ReinforceGate`: Bernoulli policy + REINFORCE.
- `bootstrap_ci` (percentile, 5000 resamples) и `macro_f1`.

### 7.2 Матч-бюджетный benchmark

20 субъектов × 10 значений × 6 контекстов; 80 кандидатов/seed (20 true + 60 distractor); 10 test seed’ов; pilot shadow buffer 800 строк. k<sub>h</sub> = 33.5 записей в среднем.

| Gate | Accuracy | F1 (mean) | F1 std | Abstain | Writes |
|---|---:|---:|---:|---:|---:|
| Heuristic | 0.300 | 0.341 | 0.129 | 0.580 | 33.5 |
| **ShadowMLP** | **0.480** | **0.567** | 0.156 | 0.520 | 33.5 |
| RateMatchedRandom | 0.075 | 0.085 | 0.084 | 0.690 | 33.5 |
| Oracle | 0.490 | 0.577 | 0.156 | 0.510 | 33.5 |
| NoGate | 0.000 | 0.000 | 0.000 | 1.000 | 80.0 |
| REINFORCE | 0.020 | 0.021 | 0.033 | 0.565 | 33.5 |

Paired bootstrap (F1):

| Comparison | Δ mean | 95% CI | Вывод |
|---|---:|---|---|
| ShadowMLP − Heuristic | **+0.226** | **[0.153, 0.304]** | значимо лучше → MLP остаётся |
| RateMatchedRandom − Heuristic | −0.256 | [−0.333, −0.158] | хуже |
| Oracle − Heuristic | +0.236 | [0.145, 0.331] | верхняя граница |
| ShadowMLP − Random | +0.481 | [0.383, 0.573] | значимо |
| REINFORCE − ShadowMLP | **−0.546** | **[−0.633, −0.455]** | хуже → **выведен** |

### 7.3 Что не сработало и почему

- **REINFORCE выведен из рабочей архитектуры по критерию спецификации.** Класс и эксперимент сохранены только для воспроизведения отрицательного результата; в `Agent` он не подключён. Даже после 20 эпох обучения на 10 pilot-задачах он даёт F1 0.021 против 0.567 у supervised MLP; дисперсия ниже, но среднее катастрофически ниже. Причина — разреженная бинарная награда и отсутствие credit assignment на уровне эпизода; supervised LOO с готовыми метками utility принципиально сильнее.
- **MLP обыгрывает Heuristic на синтетическом gate-benchmark, а не на полном агенте.** Признаки и метки сгенерированы по контракту M4, но не из полного WorldSim-rollout. Интеграция в `Agent` проверена функционально (тест gate пропускает/блокирует записи), но end-to-end выигрыш MLP в WorldSim не измерен.
- **«LOO» реализован как M<sub>−t</sub>-features, а не как переобучение N−1 моделей.** Это соответствует формулировке «common reference M<sub>−t</sub>» в спецификации, но строгий leave-one-out retraining не делался; это ограничение зафиксировано.
- **NoGate пишет все 80 записей и получает F1=0:** при конфликтующих значениях под одним subject/context margin близок к нулю, политика abstain’ит. Это иллюстрирует, что abstention-политика может маскировать плохую память; accuracy/F1 честно считают abstain ошибкой.

---

## 8. Сводка по таблице фальсификации (spec §6)

| Механизм | Критерий | Что измерено | Решение |
|---|---|---|---|
| Factored content+context keys | ≥15 п.п. над TripleBound при 45% flips или 200 ctx/key | 45% flips: tie (pass 1.00 у всех); 200 ctx: tie при σ=0; при σ=0.05 TB **лучше** (0.996 vs 0.925) | **Не подтверждено.** Оставлено из-за identity-gating; заявлять преимущество нельзя |
| Separate c_fast + c_slow | c_fast даёт <2% на order-sensitive queries при +512 B | +13.3 п.п. (0.133 vs 0.000) на перестановках одного multiset | **Оставить** (порог 2% не достигнут) |
| Strength prior ω_w>0 | Не ухудшает Precision@k без роста F1 | Не реализован как отдельный механизм; `omega_w` зарезервирован | **Не проверено** |
| ΔP contingency filter | ≥20 п.п. rejection над eligibility decay + ψ_rel | True ΔP 0.810 vs distractor 0.018; baseline decay не реализован | **Частично**: фильтр работает, сравнение с baseline отсутствует |
| Epistemic learning progress | Отвергает WM-memorized random continuations | 4-regime trap: WM echo 0.105, unseen 0.659, held-out Δ −0.023 | **Подтверждено качественно**; pragmatic-only baseline не реализован |
| Episodic→semantic graduation | +20 п.п. unseen recall, ≤5 п.п. падения exception | +70 п.п.; exception 1.00 до и после (0 degradation) | **Оставить** |
| LOO supervised MLP | Значимо лучше Heuristic по 95% CI на 10 seed’ах | +0.226, CI [0.153, 0.304] | **Оставить** |
| REINFORCE training | Не хуже supervised LOO по F1/дисперсии | −0.546, CI [−0.633, −0.455] | **Вывести из архитектуры**; код сохранён только как ablation |

Два «не проверено» — не скрытые провалы, а явно незакрытые пункты: для них нет реализованного baseline’а/механизма, поэтому численного вердикта нет.

---

## 9. Аудит инвариантов v5.1

| # | Инвариант | Статус | Доказательство |
|---|---|---|---|
| 1 | Similarity ≠ identity; null-ID не мержатся | Выполнен | EntityStore.resolve_identity только explicit/confirmed; KV identity-gate; 2×2 B: KV 1.00 vs все baseline 0.00 |
| 2 | Замороженное online-восприятие | Выполнен | `SimHashProjection` без градиентов; MLP M4 обучается только на gate-признаках, энкодер не затрагивает |
| 3 | Калиброванная HDC-геометрия | Выполнен с оговоркой | MAE 0.0125, balance RMS 0.0157; cross-bit corr 0.047 — неустранимо при d=128, D=4096; tie-break от hash(sorted inputs, weights) |
| 4 | Relation-partitioned content key (Option A) | Выполнен | `content_key = h_subject`; партиции по `rel_id`; отдельного relation-binding в content нет |
| 5 | Раздельные fast/slow контексты | Выполнен с отклонением | Хранятся/скорируются раздельно; c_fast ablation +13.3 п.п. на перестановках multiset; в агенте c_slow = явный situational code, не recency-смесь (см. §4.8) |
| 6 | Нет stage-1 truncation | Выполнен | `_score_key` вызывает `search(top_k=None)`; тест 500 слотов: все 500 скорируются |
| 7 | Раздельные LTM/WM/joint | Выполнен | `TemporalProcessor` + source provenance; 4-regime matrix |
| 8 | Utility / validation / valence разделены | Выполнен | `world_reward` → salience + signed valence; query feedback только `flagged`, ΔP/salience не меняются; тест |
| 9 | Epoch-watermarked идемпотентная консолидация | Выполнен | `sleep` retry no-op; повторный `sleep(1)` идентичен; watermark’и и provenance |
| 10 | Эмпирическая фальсифицируемость | Выполнен частично | 5 experiment runner’ов + JSON; два критерия не измерены (ω_w, decay-baseline) |

---

## 10. Ограничения и следующие шаги

1. **Stage B не реализован** — по спецификации вне Phase 1. Autonomous relation discovery из сырых пикселей/текста отсутствует; всё работает на структурированных Stage A событиях.
2. **Optional Track A (LSH/HNSW) и Track B (C++/BitNet) не реализованы** — точный backend достаточен для 20k слотов/rel; для N>10<sup>5</sup> нужен approximate index.
3. **200-context критерий требует нового benchmark’а.** Нужны контексты с высокой pairwise similarity, перегрузка >200 контекстов/ключ и/или baseline-суперпозиция; текущий benchmark слишком лёгкий для exact TripleBound.
4. **Калибровка скромно улучшает risk** (4→2 ошибки на 500 запросов) и стоит coverage. Стоит пересмотреть objective: не «conditional precision», а максимизация ожидаемой награды с минимальным coverage.
5. **M4 MLP проверен на синтетическом gate-benchmark.** Следующий шаг — end-to-end WorldSim с реальными `M_-t`-features и attribution-метками из retrieval outcome.
6. **Consolidation не инкрементальна.** Для 120k слотов нужен инкрементальный graduation/revocation вместо полного пересчёта.
7. **Память учитывает только KV-арену.** EntityStore, WM, free lists, Python-объекты и reverse-link maps не входят в 2118 B/slot.
8. **Hazard/action reward-поток не интегрирован с Agent.** M0 генерирует hazard episode с `world_reward=-1`, но M2 eligibility проверен на синтетических группах; сквозной прогон Agent на hazard-наградах ещё не сделан.

---

## 11. Запуск и артефакты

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

Артефакты:

| Файл | Содержимое |
|---|---|
| `reports/m0_results.json` | 2×2, contextual и hazard baseline’ы, 5 seed’ов |
| `reports/m1_results.json` | SimHash, 2×2, 200 ctx, drift, calibration, arena, c_fast |
| `reports/m2_results.json` | 4-regime, ΔP, WorldSim queries |
| `reports/m3_results.json` | epochs, rare survival, contradictions, graduation |
| `reports/m4_results.json` | per-gate метрики, paired bootstrap CI |

Проверка после последнего изменения кода: `pytest -q` → **51 passed** (~25 s). Все табличные числа взяты из JSON-артефактов; два pilot-наблюдения (6/12 для c_slow-режима и capacity-32 WM) явно помечены как не входящие в артефакты.
