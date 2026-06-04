# VNIIGAS — прокси-моделирование TNavigator

Монорепозиторий объединяет три Python-пакета для построения **прокси-модели месторождения** на данных симулятора **TNavigator**:

| Пакет | Версия (в `dist/`) | Роль |
|-------|-------------------|------|
| **omega_parser** | 0.9.1 | Парсинг `.DATA`, RSM/UNSMRY, сборка `Dataset` |
| **per_connection_model** | 0.2.4 | ML-модель пласта **на каждую перфорацию** (CBP, BSWAT) |
| **omega_model2** | 0.3.0 | Оркестрация прогноза: пласт + приток + (сеть — TODO) |

Цепочка данных:

```mermaid
flowchart TB
  TNAV[TNavigator: .DATA + RESULTS + RSM/UNSMRY]
  OP[omega_parser<br/>Pipeline1]
  DS[dataset.pkl<br/>тензоры C×T×N×F]
  PCM[per_connection_model<br/>обучение ReservoirModel]
  PKL[model.pkl CBP / BSWAT]
  OM2[omega_model2<br/>MultiModelManager]
  FCST[прогноз по шагам времени]

  TNAV --> OP --> DS
  DS --> PCM --> PKL
  DS --> OM2
  PKL --> OM2
  OM2 --> FCST
```

**Содержание**

1. [Установка и окружение](#установка-и-окружение)
2. [omega_parser — данные](#omega_parser--данные)
3. [per_connection_model — подробно](#per_connection_model--подробно)
4. [omega_model2 — мультимодель](#omega_model2--мультимодель)
5. [Разработка и тесты](#разработка-и-тесты)
6. [Структура репозитория](#структура-репозитория)

Подробная документация парсера (API, ключевые слова, CLI): [omega_parser/README.md](omega_parser/README.md).

Углублённый разбор только `per_connection_model`: [per_connection_model/README.md](per_connection_model/README.md).

---

## Установка и окружение

### Требования

| Пакет | Python |
|-------|--------|
| omega_parser | ≥ 3.10.15 |
| per_connection_model | ≥ 3.10.15 |
| omega_model2 | ≥ **3.12** |

Рекомендуется один venv на весь стек (в репозитории уже есть `.venv312`).

### Порядок установки

Зависимости идут строго снизу вверх:

```bash
cd /path/to/vniigas

python3.12 -m venv .venv
source .venv/bin/activate

# 1. Парсер (источник данных)
pip install -e ./omega_parser
# или: pip install ./dist/omega_parser-0.9.1-py3-none-any.whl

# 2. Модель по перфорациям
pip install -e ./per_connection_model
# или: pip install ./dist/per_connection_model-0.2.4-py3-none-any.whl

# 3. Мультимодель (тянет оба пакета выше)
pip install -e ./omega_model2
# или: pip install ./dist/omega_model2-0.3.0-py3-none-any.whl
```

Проверка импортов:

```bash
python -c "from omega_parser.data.dataset import Dataset; print('parser OK')"
python -c "from per_connection_model.models.reservoir.model import ReservoirModel; print('pcm OK')"
python -c "from omega_model2.manager.manager import MultiModelManager; print('om2 OK')"
```

### Типичный рабочий цикл

1. **Pipeline1** (`omega_parser`) → `dataset.pkl`
2. **Training pipeline** (`per_connection_model`) → `model.pkl`, `features.yaml`, метрики
3. **Forecast** (`omega_model2`) → подставляет обученные `ReservoirModel` и считает приток по шагам

---

## omega_parser — данные

### Назначение

`omega_parser` превращает сырые файлы TNavigator в структуру **`Dataset`** — единый контейнер с уровнями:

- `block`, `perforation`, `well`, `group`, `edge`
- `graph`, `vfp`, `udq`, `persistent_data` (PROPS и др. из `.DATA`)
- `scenarios` — список имён сценариев (порядок важен для train/val/test в моделях)

Для ML по перфорациям критичен уровень **`perforation`**.

### Тензоры признаков

На уровне перфорации данные хранятся как список массивов `features[i]` и параллельный список имён `features_names[i]`.

Типичная схема для `per_connection_model`:

| Индекс `pos` | Содержимое |
|--------------|------------|
| `0` | Базовые признаки из парсера |
| `1` | Вспомогательный буфер (auxiliary) |
| `2` (`pos2`) | Признаки после feature engineering — **вход регрессии** |

Форма основного тензора: **`(C, T, N, F)`**

- **C** — число перфораций (connections),
- **T** — временные шаги (`metadata.primary.dt`),
- **N** — сценарии,
- **F** — признаки в данной «позиции».

Индексация по имени: `dataset.perforation.features_idx["CBP"]` → `(pos, col)`.

Маска валидности сценария для перфорации: `metadata.group_to_scenarios_mask` формы `(C, N)`.

После загрузки pickle почти всегда вызывают:

```python
dataset.add_extra_data()  # well_id, perf_K, и др. из metadata.extra
```

### Pipeline1 — от TNAV до dataset.pkl

Запуск (порядок шагов = порядок ключей в YAML `components`):

```bash
python -m omega_parser.pipelines.run -p pipeline1 -cf /path/to/pipeline1_config.yaml
```

Компоненты (`omega_parser/pipelines/pipeline1/components/`):

| Компонент | Назначение |
|-----------|------------|
| `DatafileCleaningComponent` | Очистка `.DATA` |
| `DatafileParsingComponent` | Парсинг ключевых слов |
| `ResultsParsingComponent` | RSM / UNSMRY / бинарные RESULTS |
| `PreprocessingComponent` | Сведение в таблицы/тензоры, перфорации, сценарии |

На выходе preprocessing обычно сохраняется **`dataset.pkl`** — путь задаётся в конфиге pipeline1.

Минимальный пример чтения:

```python
from pathlib import Path
from omega_parser.utils.common import read_pkl

dataset = read_pkl(Path("dataset.pkl"))
dataset.add_extra_data()
print(dataset.scenarios)
print(dataset.perforation.features[0].shape)  # C, T, N, F
```

Дальше: [omega_parser/README.md](omega_parser/README.md) — парсеры ключевых слов, RSM/UNSMRY, CLI, query/events.

---

## per_connection_model — подробно

Пакет обучает **отдельную линейную модель на каждую перфорацию** (или piecewise-константу) для прогноза **CBP** или **BSWAT**. Это основной пакет для доработок ML-логики пласта.

### Архитектура пайплайна

```mermaid
flowchart LR
  PKL[dataset.pkl]
  YAML[components_config.yaml]

  FE[FeatureEngineering]
  PF[FeaturePreFilter]
  FS[FeatureSelection]
  FS2[FeatureSelectionSecondary]
  TR[Training]
  PR[Prediction]
  EV[Evaluation]

  PKL --> FE
  YAML --> FE
  FE --> PF --> FS --> FS2 --> TR --> PR --> EV
  TR --> model_pkl[model.pkl]
  PR --> pred_pkl[pred.pkl]
  EV --> metrics[metrics.csv / PNG]
```

Запуск:

```bash
python -m per_connection_model.pipeline -cf /path/to/components_config.yaml
```

или:

```python
from pathlib import Path
from per_connection_model.pipeline import run_training_pipeline

run_training_pipeline(Path("components_config.yaml"))
```

**Порядок выполнения** = порядок ключей в `config["components"]` (Python 3.7+ сохраняет порядок dict). Компонент с `skip: true` только логирует пропуск.

Механизм (`pipeline.py`):

```python
for comp_class_name in config["components"]:
    component = globals()[comp_class_name](config=config)
    component.run()
```

Имена в YAML **должны точно совпадать** с классами из `components/__init__.py`.

### Конфигурация YAML

Структура файла:

```yaml
default:
  base_dir: /path/to/experiment      # должен существовать
  raw_data_dir: /path/to/dataset.pkl
  experiment_name: run_001
  target: CBP                        # или BSWAT
  start_timestamp: "2020-01-01"      # начало горизонта TNAV
  actual_start_timestamp: "2020-06-01"  # начало прогнозного периода обучения
  end_timestamp: "2025-01-01"
  train_scenarios: [history, scen_a]
  validation_scenarios: [scen_val]
  test_scenarios: [scen_test]
  evaluation_timestamps:
    start: "2020-06-01"
    end: "2024-12-31"
    freq: MS
  fit_method: stream                 # или ridge_trick
  prediction_adjustment_factor: 0.1  # max относительный скачок прогноза (0.01–0.5)
  bounds: [100, 500]                 # опционально для CBP
  epsilon: 1e-6                      # для ridge_trick
  as_experiment: true                # артефакты в base_dir/save_dir/experiment_name/
  verbose: true

components:
  FeatureEngineeringComponent:
    save_dir: fe
    skip: false
    features_to_scale: [CBP, CGPR, ...]
    persistent_features_to_add: [...]
    non_persistent_features_to_add: [...]
    features_to_lag: [...]
  FeaturePreFilterComponent:
    save_dir: prefilter
    apply: true
    mode: shared
    features: [...]
  FeatureSelectionComponent:
    save_dir: fs
    method: sffs
    metric: MAPE
    percentile: 95
  FeatureSelectionSecondaryComponent:
    save_dir: fs2
    apply: true
  TrainingComponent:
    save_dir: train
  PredictionComponent:
    save_dir: predict
  EvaluationComponent:
    save_dir: eval
    percentiles: [50, 95]
```

Параметры компонента = **`default` ∪ `components[ИмяКласса]`** (см. `get_component_config` в `settings.py`). Валидация — Pydantic при создании `*ComponentConfig`.

#### Важные поля `default`

| Поле | Смысл |
|------|--------|
| `get_subset_mask(scenarios, "train" \| "val" \| "test" \| "train + val" \| "all")` | `slice` по оси сценариев; **порядок имён в списках должен совпадать с `dataset.scenarios`** |
| `actual_start_timestamp` | С какого `t` идёт `fit` и прогноз; до этого — история/лаги |
| `prediction_adjustment_factor` | Ограничение скачка относительно предыдущего факта (`max_delta` в `ReservoirModel`) |

### Компоненты по шагам

Базовый класс: `components/base.py` — `run()` → `_execute()`, пути через `_get_save_path()`.

| Компонент | Файл | Вход | Выход |
|-----------|------|------|-------|
| FeatureEngineering | `feature_engineering.py` | `dataset.pkl` | Расширяет `features[pos2]` в памяти |
| FeaturePreFilter | `feature_pre_filter.py` | пул признаков | `pre_filtered_features.yaml` |
| FeatureSelection | `feature_selection.py` | pre-filter + FE | `features.yaml`, parquet метрик |
| FeatureSelectionSecondary | `feature_selection_secondary.py` | FS метрики | обновлённый `features.yaml` (`__piecewise__`) |
| Training | `training.py` | `features.yaml` | `model.pkl`, `feature_importance.yaml` |
| FeatureImportance | `feature_importance.py` | model | permutation importance (опционально) |
| Prediction | `prediction.py` | `model.pkl` | `pred.pkl` |
| Evaluation | `evaluation.py` | `pred.pkl` + факт | `metrics.csv`, графики |

#### FeatureEngineeringComponent

- `persistent_features_to_add` — константы по времени;
- `non_persistent_features_to_add` — агрегаты `groupby` / кастомные `func`;
- `features_to_lag` — лаги (`fill_value`, `is_persistent`);
- `features_to_scale` — min-max перед регрессией (**лаги не масштабируются**).

Кастомные `func` должны быть методами `FeatureEngineeringComponent`. Граф зависимостей признаков: `config.draw_feature_generation_graph()`.

Модули притока (`models/inflow/`):

- `Interpolator` — таблицы SGFN/SWFN/PVT;
- `BlockKrPhase` — масштабированная ОФП по блокам.

#### FeaturePreFilterComponent

Режимы:

- **`shared`** — один список признаков на все перфорации (совместим с `brute_force`, `sffs`, `lofo`);
- **`per_perforation`** — свой пул на `conn_id` (только `sffs` / `lofo`).

Цепочка фильтров в `filters` (см. docstring в `feature_pre_filter.py`): `variance`, `target_correlation`, `mutual_info`, `collinearity`, `vif`.

#### FeatureSelectionComponent

| `method` | Описание |
|----------|----------|
| `brute_force` | Полный перебор **общего** пула (тяжело) |
| `sffs` | Sequential Forward Floating Selection, векторизация по C |
| `lofo` | Leave-One-Feature-Out |

| `evaluation_mode` | Описание |
|-------------------|----------|
| `holdout` | train → validation |
| `loso` | Leave-One-Scenario-Out (≥ 2 сценария в `loso_scenarios` / `train_scenarios`) |

Метрика отбора: `MAPE` или `MAE` + `percentile` → колонка вида `MAPEp95`.

Параллелизм: `n_jobs`, `joblib` + `prepare_dataset()` в `utils/dataset.py` (каждый воркер перечитывает pickle и применяет FE).

#### FeatureSelectionSecondaryComponent

Для перфораций с плохой метрикой FS проверяется **piecewise** (среднее target по train). При улучшении > `metric_eps` в `features.yaml` для `conn_id` пишется `["__piecewise__"]`.

#### TrainingComponent

Последовательность (`components/training.py`):

1. `read_pkl(raw_data_dir)` + `add_extra_data()`
2. FE: `_expand_features_buffer`, persistent/non-persistent, lags (`pos=1`, `pos2=2`)
3. Чтение `features.yaml` из каталога `FeatureSelectionSecondaryComponent`
4. Построение **`FMASK`** `(C, F2)` и **`PWMASK`** `(C,)`
5. `ReservoirModel.fit_scalers()` → `fit()` → `save_pkl(model.pkl)`

#### PredictionComponent

Загружает `TrainingComponent/.../model.pkl`, вызывает `model.predict()`, сохраняет срез target в `pred.pkl`.

#### EvaluationComponent

`calculate_metrics_with_quantiles` (`utils/metrics.py`) — MAE, RMSE, MAPE, R² по квантилям и сценариям; графики по скважинам.

### ReservoirModel — ядро ML

Файл: `models/reservoir/model.py`.

**Идея:** для каждой перфорации `c` своя линейная модель в масштабированном пространстве; веса `weights` формы **`(C, F+1)`** (intercept + коэффициенты).

| Этап | Метод | Детали |
|------|--------|--------|
| Масштабирование | `fit_scalers()` | Min-max по train, per (c, feature); лаги наследуют масштаб базового признака |
| Piecewise | `_fit_piecewise()` | Среднее target по valid сценариям для `PWMASK[c]` |
| Регрессия | `_fit_wells()` | `stream` — потоковое OLS по сценариям; `ridge_trick` — закрытая форма + `epsilon` |
| Прогноз (шаг) | `predict_single_timestamp()` | Лаги → регрессия / piecewise → `max_delta` → `bounds` |
| Прогноз (все t) | `predict()` | Цикл по `t` от `actual_start_timestamp` |

После fit для piecewise: `weights[PWMASK] = 0`.

`omega_model2` при прогнозе вызывает **`predict_single_timestamp`** через `ReservoirModelManager` — поэтому сохранённый `model.pkl` должен содержать `fe_component` и `_features_names_in`.

### Формат `features.yaml`

Ключ — индекс перфорации `conn_id` (строка или int в YAML):

```yaml
0: [CGPR, CWPR, CBP_lag_1]
1: [__piecewise__]
42: [BSWAT, CGPT_lag_2]
```

- Обычный список → столбцы в `FMASK[c, :]`
- `["__piecewise__"]` → `PWMASK[c] = True`, регрессия не используется

### Артефакты эксперимента

При `base_dir=/exp`, `as_experiment: true`, `experiment_name=run_001`:

```
/exp/
  prefilter/run_001/pre_filtered_features.yaml
  fs/run_001/features.yaml
  fs/run_001/*.parquet
  fs2/run_001/features.yaml
  fs2/run_001/metrics.csv
  train/run_001/model.pkl
  train/run_001/feature_importance.yaml
  predict/run_001/pred.pkl
  eval/run_001/metrics.csv
  eval/run_001/*.png
```

Логи: `per_connection_model.log` (см. `config/logger.yaml`).

### Точки входа для изменений кода

| Задача | Куда смотреть |
|--------|----------------|
| Новый признак | `components/feature_engineering.py` (+ при необходимости `models/inflow/`) |
| Новый фильтр признаков | `components/feature_pre_filter.py` |
| Логика отбора | `components/feature_selection.py`, класс `_SelectionEvaluator` |
| Обучение / сохранение | `components/training.py` |
| Формула регрессии / прогноз | `models/reservoir/model.py` |
| Метрики | `utils/metrics.py` |
| Новый шаг пайплайна | новый класс в `components/`, экспорт в `__init__.py`, ключ в YAML |
| Схема конфига | `settings.py` — новый `*ComponentConfig` |

### Частые ошибки

| Симптом | Причина |
|---------|---------|
| `base_dir path does not exist` | Не создан каталог эксперимента |
| `Uknown 'subset'` | Имя сценария не в `dataset.scenarios` или неверный порядок |
| `Fit the scalers first` | Вызван `fit` без `fit_scalers` |
| `brute_force` + `per_perforation` pre-filter | Несовместимые режимы (см. docstring FS) |
| Пустой `features.yaml` для conn | Перфорация отфильтрована — проверить CMASK и pre-filter |
| Расхождение train/predict | Разный `raw_data_dir`, не вызван `add_extra_data()`, другой FE-конфиг |

---

## omega_model2 — мультимодель

### Назначение

`MultiModelManager` загружает готовый **`dataset.pkl`** и обученные **`model.pkl`** (из `per_connection_model`), затем выполняет **пошаговый прогноз** по времени:

1. **Reservoir model** — CBP, BSWAT на перфорациях (`ReservoirModelManager`)
2. **Inflow model** — `Inflow` на каждый сценарий: ОФП, CTFACROC×BKR*, CGPR/CWPR при известном WBHP
3. **Network model** — не реализован (заглушка в логах)

Запуск:

```bash
python -m omega_model2.pipeline -cf /path/to/multimodel_config.yaml
```

Конфиг содержит:

- `pipeline_config` → `PipelineConfig` (`save_dir` для eval)
- секция для `MultiModelManager.from_config_file()` — `dataset_path`, `cbp_init_path`, флаги `enable_reservoir_model` / `enable_inflow_model`, пути к `model.pkl` для CBP и BSWAT (`ReservoirModelConfig`: `model_type: LR`, `model_path: ...`)

`ReservoirModelManager` (`models/reservoir/model.py`) при `model_type: LR` загружает pickle из `per_connection_model` и на каждом шаге вызывает `predict_single_timestamp`.

Зависимости (METADATA): `omega-parser>=0.9.1`, `per-connection-model>=0.2.4`, Python 3.12.

---

## Разработка и тесты

В каталоге **vniigas** лежат исходники трёх пакетов; полные **pytest**-наборы — в upstream-репозиториях на GitHub (см. METADATA: `GitHub-User228/omega-parser`, `per-connection-model`, `omega-model2`). В монорепо тестов в корне нет — ниже практика для локальной работы.

### Editable-установка для разработки

```bash
source .venv312/bin/activate  # или свой venv
pip install -e ./omega_parser
pip install -e ./per_connection_model
pip install -e ./omega_model2
```

После правок в `per_connection_model` переустановка не нужна (editable). Для `omega_model2` импортируется установленный `per_connection_model` — убедитесь, что в venv не осталась старая wheel-версия:

```bash
pip show per-connection-model | grep Location
```

### Запуск тестов upstream (omega_parser)

Клонировать [omega-parser](https://github.com/GitHub-User228/omega-parser) или использовать тесты из полного релиза:

```bash
# в клоне omega-parser с каталогом tests/ и data/test_data/
pytest
pytest -m "not slow"
pytest tests/test_main_parser.py -v
pytest --cov=omega_parser --cov-report=html
```

Для vniigas достаточно smoke-теста на импорты и чтение малого `dataset.pkl`, если полный test_data недоступен.

### Проверки при изменении per_connection_model

#### 1. Статический импорт и конфиг

```bash
python -c "
from per_connection_model.settings import get_component_config, FeatureSelectionComponentConfig
from per_connection_model.models.reservoir.model import ReservoirModel
print('imports OK')
"
```

#### 2. Минимальный unit-тест (добавить в `per_connection_model/tests/`)

Рекомендуется создать каталог `per_connection_model/tests/` в монорепо:

```python
# test_reservoir_smoke.py — пример
import numpy as np
import pytest
from per_connection_model.models.reservoir.model import ReservoirModel

def test_ridge_trick_shape():
    model = ReservoirModel(fit_method="ridge_trick", epsilon=1e-4)
    # полный тест требует mock Dataset — используйте fixture из dataset.pkl
```

Запуск:

```bash
pip install pytest pytest-cov
pytest per_connection_model/tests -v
```

#### 3. Интеграционный прогон пайплайна (основная проверка)

На реальном или урезанном `dataset.pkl`:

```bash
# Урезанный конфиг: только Training + Prediction с skip на FS,
# если features.yaml уже есть от предыдущего прогона
python -m per_connection_model.pipeline -cf components_config.yaml
```

Чеклист после прогона:

- [ ] `train/<experiment>/model.pkl` открывается через `read_pkl`, `model._is_fitted`
- [ ] `predict/<experiment>/pred.pkl` форма `(C, T, N)` или срез target
- [ ] `eval/<experiment>/metrics.csv` без NaN по основным сценариям
- [ ] Лог без ERROR в `per_connection_model_errors.log`

#### 4. Сравнение до/после изменения

```python
from pathlib import Path
import numpy as np
from omega_parser.utils.common import read_pkl

pred_before = read_pkl("exp/predict/run_old/pred.pkl")
pred_after = read_pkl("exp/predict/run_new/pred.pkl")
print(np.nanmax(np.abs(pred_before - pred_after)))
```

#### 5. Подключение к omega_model2

После переобучения обновить пути `model_path` в YAML мультимодели и прогнать:

```bash
python -m omega_model2.pipeline -cf multimodel_config.yaml
```

### Отладка одного компонента

```python
from pathlib import Path
from per_connection_model.utils.common import read_yaml
from per_connection_model.components.training import TrainingComponent

config = read_yaml(Path("components_config.yaml"))
TrainingComponent(config=config).run()  # только training, если предыдущие артефакты есть
```

Или временно оставить в YAML только нужные ключи в `components`.

### Логирование

| Пакет | Конфиг |
|-------|--------|
| per_connection_model | `per_connection_model/config/logger.yaml` |
| omega_model2 | `omega_model2/config/logger.yaml` |
| omega_parser | `omega_parser/config/logger.yaml` |

Уровень DEBUG — в YAML или через переменные окружения проекта.

### Стиль кода (upstream)

Black, isort, flake8, mypy — как в исходных репозиториях пакетов.

---

## Структура репозитория

```
vniigas/
├── README.md                 # этот файл — обзор всего стека
├── dist/                     # готовые wheel (0.9.1 / 0.2.4 / 0.3.0)
├── omega_parser/             # парсинг TNavigator → Dataset
│   ├── README.md             # полная документация парсера
│   ├── parsers/
│   ├── pipelines/pipeline1/
│   └── data/dataset.py
├── per_connection_model/     # ML по перфорациям
│   ├── README.md             # дублирующий углублённый раздел
│   ├── pipeline.py
│   ├── settings.py           # Pydantic-конфиги
│   ├── components/
│   ├── models/reservoir/model.py
│   └── utils/
└── omega_model2/             # MultiModelManager + Inflow
    ├── pipeline.py
    ├── manager/manager.py
    ├── models/inflow/
    └── models/reservoir/     # ReservoirModelManager → per_connection_model
```

---

## Версии и авторы

| Пакет | Версия в `dist/` | Автор (METADATA) |
|-------|------------------|------------------|
| omega-parser | 0.9.1 | Egor Udalov |
| per-connection-model | 0.2.4 | Egor Udalov |
| omega-model2 | 0.3.0 | Egor Udalov |

Модели притока (`BlockKrPhase`, `Interpolator`): Vladislav Kurochkin.

Лицензия: MIT.
