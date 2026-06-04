# per_connection_model

Библиотека для обучения и применения **прокси-модели пласта по каждому соединению (перфорации)**. На входе — подготовленный `Dataset` из [omega_parser](https://github.com/GitHub-User228/omega-parser) (результаты TNavigator), на выходе — прогноз целевой величины (обычно **CBP** или **BSWAT**) отдельно для каждой перфорации.

Пакет вырос из `omega_model` и сфокусирован на **ReservoirModel**: линейная регрессия «на соединение» с масштабированием признаков, отбором признаков и опциональной **кусочно-постоянной** заменой регрессии для «плохих» соединений.

**Версия:** 0.2.4

Обзор всего стека (omega_parser → per_connection_model → omega_model2): [../README.md](../README.md).

---

## Содержание

1. [Зачем нужен пакет](#зачем-нужен-пакет)
2. [Зависимости и установка](#зависимости-и-установка)
3. [Быстрый старт](#быстрый-старт)
4. [Общая схема работы](#общая-схема-работы)
5. [Пайплайн и компоненты](#пайплайн-и-компоненты)
6. [Конфигурация YAML](#конфигурация-yaml)
7. [ReservoirModel](#reservoirmodel)
8. [Feature engineering и inflow](#feature-engineering-и-inflow)
9. [Отбор признаков](#отбор-признаков)
10. [Артефакты на диске](#артефакты-на-диске)
11. [Метрики](#метрики)
12. [Структура репозитория](#структура-репозитория)
13. [Разработка, отладка и тесты](#разработка-отладка-и-тесты)

---

## Зачем нужен пакет

| Уровень | Что делает |
|--------|------------|
| **omega_parser** | Парсит `.DATA` / `.RSM`, собирает `Dataset` (скважины, перфорации, сценарии, тензоры признаков). |
| **per_connection_model** | Строит ML-модель **на каждую перфорацию** (connection): FE → pre-filter → selection → обучение → прогноз → оценка. |
| **omega_model2** (отдельный пакет) | Оркестрация нескольких подмоделей (пласт, приток, потери в стволе, сеть) — см. `dist/omega_model2-*.whl`. |

Одна перфорация = один индекс `c` в тензорах формы `(C, T, N, F)`:

- `C` — число соединений (перфораций),
- `T` — временные шаги,
- `N` — сценарии,
- `F` — признаки.

Цель обучения задаётся полем `target` в конфиге (например, `CBP` или `BSWAT`).

---

## Зависимости и установка

**Python:** ≥ 3.10.15  

**Обязательно:** `omega-parser` ≥ 0.7.2 (в репозитории vniigas — пакет `omega_parser/`).

```bash
# из каталога vniigas (сначала parser, потом модель)
pip install ./omega_parser   # или wheel из dist/
pip install ./dist/per_connection_model-0.2.4-py3-none-any.whl

# либо editable из исходников
pip install -e ./per_connection_model
```

Основные зависимости: `numpy`, `pandas`, `scikit-learn`, `pydantic`, `pyyaml`, `joblib`, `tqdm`, `matplotlib`, `seaborn`.

---

## Быстрый старт

### 1. Подготовить данные

Нужен сериализованный `Dataset` (обычно `dataset.pkl`), собранный пайплайном **omega_parser** (парсинг, препроцессинг перфораций). Путь к нему указывается в конфиге как `raw_data_dir`.

### 2. Подготовить YAML-конфиг компонентов

Файл содержит секции `default` (общие поля для всех шагов) и `components` (словарь: **ключ** — имя класса, **значение** — переопределения конфига). Порядок запуска = порядок ключей в YAML (в Python 3.7+ порядок словаря сохраняется).

```yaml
default:
  base_dir: /path/to/experiment
  raw_data_dir: /path/to/dataset.pkl
  experiment_name: run_001
  target: CBP
  start_timestamp: "2020-01-01"
  actual_start_timestamp: "2020-06-01"
  end_timestamp: "2025-01-01"
  train_scenarios: [history, scen_a, scen_b]
  validation_scenarios: [scen_val]
  test_scenarios: [scen_test]
  evaluation_timestamps:
    start: "2020-06-01"
    end: "2024-12-31"
    freq: MS
  fit_method: stream          # или ridge_trick
  prediction_adjustment_factor: 0.1
  bounds: [100, 500]          # опционально, ограничение прогноза CBP
  epsilon: 1e-6
  as_experiment: true
  verbose: true

# Порядок ключей = порядок выполнения pipeline
components:
  FeatureEngineeringComponent:
    save_dir: fe
    skip: false
    # persistent_features_to_add, features_to_lag, ...
  FeaturePreFilterComponent:
    save_dir: prefilter
    apply: true
    mode: shared
    features: [CBP, BSWAT, ...]
  FeatureSelectionComponent:
    save_dir: fs
    method: sffs
    metric: MAPE
    percentile: 95
    # ...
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

Полные примеры конфигов обычно лежат в артефактах репозитория [per-connection-model](https://github.com/GitHub-User228/per-connection-model) (`artifacts/config/components_config.yaml`).

### 3. Запустить обучение

```bash
python -m per_connection_model.pipeline -cf /path/to/components_config.yaml
```

или из Python:

```python
from pathlib import Path
from per_connection_model.pipeline import run_training_pipeline

run_training_pipeline(Path("/path/to/components_config.yaml"))
```

`pipeline.py` читает YAML, для каждого имени из `config["components"]` создаёт компонент и вызывает `component.run()`. Компонент с `skip: true` только пишет в лог, что шаг пропущен.

---

## Общая схема работы

```mermaid
flowchart LR
  subgraph input [Вход]
    PKL[dataset.pkl]
    YAML[components_config.yaml]
  end

  subgraph pcm [per_connection_model]
    FE[FeatureEngineering]
    PF[FeaturePreFilter]
    FS[FeatureSelection]
    FS2[FeatureSelectionSecondary]
    TR[Training / ReservoirModel]
    PR[Prediction]
    EV[Evaluation]
  end

  PKL --> FE
  YAML --> FE
  FE --> PF --> FS --> FS2 --> TR --> PR --> EV
  TR --> model_pkl[model.pkl]
  PR --> pred_pkl[pred.pkl]
  EV --> metrics_csv[metrics.csv / plots]
```

Логи пишутся в `per_connection_model.log` / `per_connection_model_errors.log` (см. `config/logger.yaml`).

---

## Пайплайн и компоненты

Все компоненты наследуют `BaseComponent` (`components/base.py`):

- конфиг: `get_component_config()` из `settings.py` (Pydantic-модели `*ComponentConfig`);
- каталог результатов: `base_dir / save_dir [/ experiment_name]`, если `as_experiment: true`.

| Компонент | Назначение | Ключевые выходы |
|-----------|------------|-----------------|
| **FeatureEngineeringComponent** | Добавляет persistent / non-persistent признаки и лаги в `Dataset`. | Расширенный тензор признаков в памяти (на диск обычно не пишет сам по себе). |
| **FeaturePreFilterComponent** | Дешёвый отсев кандидатов (дисперсия, корреляция с target, VIF, …). | `pre_filtered_features.yaml` |
| **FeatureSelectionComponent** | Подбор подмножества признаков **на перфорацию** (или общий пул). | `features.yaml`, parquet с метриками по `conn_id` |
| **FeatureSelectionSecondaryComponent** | Для соединений с плохой метрикой — замена на `__piecewise__` (среднее по train). | Обновлённый `features.yaml` |
| **TrainingComponent** | Обучает `ReservoirModel`, сохраняет веса и важность признаков. | `model.pkl`, `feature_importance.yaml` |
| **FeatureImportanceComponent** | Permutation importance (опционально). | по конфигу |
| **PredictionComponent** | Прогноз по всем сценариям в `Dataset`. | `pred.pkl` |
| **EvaluationComponent** | MAE/RMSE/MAPE/R² по сценариям, графики. | CSV, PNG |

### FeatureEngineeringComponent

Конфиг (`FeatureEngineeringComponentConfig`):

- `persistent_features_to_add` — признаки, не меняющиеся по времени;
- `non_persistent_features_to_add` — агрегаты / функции по группам;
- `features_to_lag` — лаги с `fill_value`, `is_persistent`;
- `features_to_scale` — что нормировать перед регрессией (лаги не масштабируются).

Можно построить граф зависимостей признаков: `config.draw_feature_generation_graph()`.

Часть признаков строится через модели из `models/inflow/` (`BlockKrPhase`, `Interpolator`) — масштабированная ОФП и таблицы PVT.

### FeaturePreFilterComponent

Режимы (`mode`):

- `shared` — один список признаков для всех перфораций (совместим с `brute_force`, `sffs`, `lofo`);
- `per_perforation` — свой пул на каждое соединение (только `sffs` / `lofo`).

Цепочка фильтров задаётся в `filters` (см. docstring в `feature_pre_filter.py`).

### FeatureSelectionComponent

| `method` | Смысл |
|----------|--------|
| `brute_force` | Перебор подмножеств **общего** пула (тяжело, только shared pre-filter). |
| `sffs` | Sequential Forward Floating Selection, векторизовано по перфорациям. |
| `lofo` | Leave-One-Feature-Out (отбор назад). |

| `evaluation_mode` | Смысл |
|-------------------|--------|
| `holdout` | Обучение на `train_scenarios`, оценка на validation. |
| `loso` | Leave-One-Scenario-Out по `loso_scenarios` (≥ 2 сценария). |

Метрика отбора: `MAPE` или `MAE` + `percentile` (например, `MAPEp95`).

### FeatureSelectionSecondaryComponent

Если `apply: true`, для перфораций, у которых метрика FS хуже `metric_threshold`, проверяется простая **piecewise**-модель (среднее target по train-сценариям). Если улучшение больше `metric_eps`, в `features.yaml` для этого `conn_id` записывается `["__piecewise__"]`.

### TrainingComponent

1. Загружает `dataset.pkl`, `add_extra_data()`.
2. Повторяет FE (как при отборе признаков).
3. Читает `features.yaml` из `FeatureSelectionSecondaryComponent`.
4. Строит маски `FMASK` (какие признаки в регрессии) и `PWMASK` (piecewise).
5. `ReservoirModel.fit_scalers()` → `fit()` → `save_pkl(model.pkl)`.

### PredictionComponent

Загружает `TrainingComponent/.../model.pkl`, вызывает `model.predict()`, сохраняет тензор прогнозов в `pred.pkl`.

### EvaluationComponent

Сравнивает прогноз с фактом, считает квантили ошибок (`calculate_metrics_with_quantiles`), строит графики по скважинам/перфорациям.

---

## Конфигурация YAML

### Общие поля (`default` + каждый компонент)

Наследуются от `BaseComponentConfig` (`settings.py`):

| Поле | Описание |
|------|----------|
| `base_dir` | Корень эксперимента (должен существовать). |
| `raw_data_dir` | Путь к `dataset.pkl`. |
| `save_dir` | Подпапка в `base_dir` для артефактов компонента. |
| `experiment_name` | Подпапка при `as_experiment: true`. |
| `skip` | Пропустить шаг. |
| `train_scenarios` / `validation_scenarios` / `test_scenarios` | Списки имён сценариев (порядок важен для `get_subset_mask`). |
| `start_timestamp` | Начало горизонта по модели TNavigator. |
| `actual_start_timestamp` | Начало прогнозного периода для мультимодели; до него — «история». |
| `end_timestamp` | Конец прогноза. |
| `evaluation_timestamps` | Диапазон дат для метрик отбора/оценки (`start`, `end`, `freq`). |
| `target` | Имя целевого признака в `Dataset`. |
| `prediction_adjustment_factor` | Ограничение скачка прогноза относительно последнего факта (0.01–0.5). |
| `bounds` | Жёсткие границы прогноза (для CBP). |
| `fit_method` | `stream` или `ridge_trick`. |
| `epsilon` | Регуляризация для `ridge_trick`. |

Параметры компонента = `default` + секция `components[ИмяКласса]`.

Валидация выполняется Pydantic при создании `*ComponentConfig`.

---

## ReservoirModel

Файл: `models/reservoir/model.py`.

**Идея:** для каждой перфорации `c` своя линейная модель по отмасштабированным признакам; intercept + коэффициенты в `weights` формы `(C, F+1)`.

| Этап | Метод | Описание |
|------|--------|----------|
| Масштабирование | `fit_scalers()` | Min-max по train (на уровне перфорации и признака). |
| Piecewise | `_fit_piecewise()` | Для `PWMASK[c]=True` — среднее target по сценариям на каждом `t`. |
| Регрессия | `_fit_wells()` | `stream` — потоковое накопление; `ridge_trick` — закрытая форма с `epsilon`. |
| Прогноз | `predict()` | С учётом `max_delta`, `bounds`, FE-компонента для подачи признаков. |

После обучения для piecewise-перфораций веса регрессии обнуляются (`weights[PWMASK] = 0`).

---

## Feature engineering и inflow

| Модуль | Роль |
|--------|------|
| `models/inflow/interpolator.py` | Интерполяция таблиц SGFN/SWFN/PVT. |
| `models/inflow/bkrw_bkrg.py` | `BlockKrPhase` — масштабированная ОФП по блокам. |

Эти классы вызываются из методов `FeatureEngineeringComponent` (кастомные `func` в конфиге FE должны быть реализованы в этом классе).

---

## Отбор признаков

Типичная цепочка:

1. **FE** — полный пул признаков в `Dataset`.
2. **Pre-filter** — сужение пула (`pre_filtered_features.yaml`).
3. **FS** (`sffs` / `lofo` / `brute_force`) — финальный набор **по conn_id** → `features.yaml` + метрики в parquet.
4. **FS secondary** — пометка `__piecewise__` для части conn_id.
5. **Training** — `FMASK` / `PWMASK` из итогового `features.yaml`.

Связь pre-filter ↔ selection описана в docstring `feature_selection.py` (форматы shared / per_perforation).

---

## Артефакты на диске

При `base_dir=/exp`, `as_experiment: true`, `experiment_name=run_001`:

```
/exp/
  <FeatureEngineeringComponent.save_dir>/run_001/     # если пишет на диск
  <FeaturePreFilterComponent.save_dir>/run_001/
    pre_filtered_features.yaml
  <FeatureSelectionComponent.save_dir>/run_001/
    features.yaml
    *.parquet
  <FeatureSelectionSecondaryComponent.save_dir>/run_001/
    features.yaml
    metrics.csv
  <TrainingComponent.save_dir>/run_001/
    model.pkl
    feature_importance.yaml
  <PredictionComponent.save_dir>/run_001/
    pred.pkl
  <EvaluationComponent.save_dir>/run_001/
    metrics.csv, графики ...
```

Точные имена `save_dir` задаются в YAML для каждого компонента.

---

## Метрики

`utils/metrics.py`:

- **`calculate_metrics`** — MAE/MAPE с перцентилем по осям времени и сценариев (для отбора признаков), имена вида `MAPEp95`.
- **`calculate_metrics_with_quantiles`** — полная таблица R², MAE, RMSE, MAPE по квантилям для каждого сценария (evaluation).

Маска `CMASK` (`group_to_scenarios_mask`) отключает невалидные пары перфорация–сценарий.

---

## Структура репозитория

```
per_connection_model/
├── __init__.py              # версия 0.2.4
├── pipeline.py              # CLI и run_training_pipeline
├── settings.py              # Pydantic-конфиги всех компонентов
├── logger.py
├── components/
│   ├── base.py
│   ├── feature_engineering.py
│   ├── feature_pre_filter.py
│   ├── feature_selection.py
│   ├── feature_selection_secondary.py
│   ├── training.py
│   ├── prediction.py
│   ├── evaluation.py
│   └── feature_importance.py
├── models/
│   ├── reservoir/model.py   # ReservoirModel
│   └── inflow/              # BlockKrPhase, Interpolator
├── utils/
│   ├── dataset.py           # prepare_dataset для параллельного FS
│   ├── metrics.py
│   └── common.py            # read_yaml, save_pkl, ...
└── config/
    └── logger.yaml
```

---

## Полезные точки входа в код

| Задача | Файл |
|--------|------|
| Порядок запуска | `pipeline.py` → `run_training_pipeline` |
| Схема конфигов | `settings.py` |
| Обучение модели | `components/training.py` |
| Логика регрессии | `models/reservoir/model.py` |
| Отбор признаков | `components/feature_selection.py` |
| Подготовка данных для воркеров | `utils/dataset.py` |

---

## Связанные пакеты в vniigas

| Пакет | Роль |
|-------|------|
| `omega_parser` | Парсинг TNavigator → `Dataset`. |
| `per_connection_model` | Этот README — модель пласта по перфорациям. |
| `omega_model2` | Менеджер нескольких подмоделей (если нужен полный прокси-симулятор). |

---

## Разработка, отладка и тесты

### Установка для разработки

```bash
cd /path/to/vniigas
pip install -e ./omega_parser
pip install -e ./per_connection_model
pip install pytest pytest-cov joblib  # joblib уже в зависимостях FS
```

Проверка, что используется локальный код, а не wheel из `dist/`:

```bash
pip show per-connection-model | grep Editable
# Location должен указывать на .../vniigas/per_connection_model
```

### Запуск одного компонента

Удобно при правках `ReservoirModel` или `TrainingComponent`:

```python
from pathlib import Path
from per_connection_model.utils.common import read_yaml
from per_connection_model.components.training import TrainingComponent

cfg = read_yaml(Path("components_config.yaml"))
TrainingComponent(config=cfg).run()
```

Условие: каталог `FeatureSelectionSecondaryComponent` уже содержит `features.yaml`.

### Отладка feature selection

`FeatureSelectionComponent` — самый тяжёлый шаг. Для отладки в YAML:

```yaml
FeatureSelectionComponent:
  n_jobs: 1
  max_iterations: 5
  max_features: 8
  # временно сузить пул в FeaturePreFilter / features
```

Логи joblib/tqdm смотреть в `per_connection_model.log`.

### Инспекция model.pkl

```python
from omega_parser.utils.common import read_pkl
from pathlib import Path

m = read_pkl(Path("exp/train/run_001/model.pkl"))
print(m._is_fitted, m.fit_method, m.weights.shape)
print(m.pwmask.sum(), "piecewise perforations")
print(m._features_names_in[:5], "...")
```

### Создание локальных тестов

В монорепо vniigas каталог `tests/` в пакете можно добавить самостоятельно:

```
per_connection_model/tests/
  conftest.py          # fixture: mini dataset.pkl
  test_reservoir.py    # fit_scalers + fit на синтетике
  test_config.py       # валидация Pydantic-конфигов
```

Запуск:

```bash
pytest per_connection_model/tests -v --tb=short
pytest per_connection_model/tests --cov=per_connection_model --cov-report=term-missing
```

Минимальный smoke без данных:

```bash
python -c "from per_connection_model.pipeline import run_training_pipeline; print('OK')"
```

### Интеграционный чеклист (полный пайплайн)

1. `dataset.pkl` собран Pipeline1, сценарии в конфиге совпадают с `dataset.scenarios`.
2. `base_dir` существует; `as_experiment: true` создаёт подпапку `experiment_name`.
3. Прогон `python -m per_connection_model.pipeline -cf ...`.
4. Проверить артефакты: `features.yaml`, `model.pkl`, `pred.pkl`, `eval/.../metrics.csv`.
5. При использовании в omega_model2 — обновить `model_path` в конфиге мультимодели.

### Регрессия после изменения кода

```python
import numpy as np
from omega_parser.utils.common import read_pkl

a = read_pkl("exp/predict/baseline/pred.pkl")
b = read_pkl("exp/predict/after_change/pred.pkl")
diff = np.nanmax(np.abs(a - b))
print("max abs diff:", diff)
```

Для изменений только в FS допустимо расхождение только в `features.yaml`; для изменений в `ReservoirModel` — пересчитать train + predict.

### Типичные места для багов при доработках

| Область | Риск |
|---------|------|
| `FMASK` / индексы в `features.yaml` | Несовпадение имён с `features_idx` после FE |
| Лаги в `predict_single_timestamp` | Порядок вызова `_add_lag_features` vs non-persistent |
| `CMASK` | Нулевые сценарии для перфорации → пустая регрессия |
| `stream` vs `ridge_trick` | Разные численные результаты на малых выборках |
| Multiprocessing в FS | Воркеры должны видеть тот же `raw_data_dir` (путь абсолютный) |

---

## Авторы

- **Egor Udalov** — основная разработка (`egor_udalov@mail.ru`)
- **Vladislav Kurochkin** — модели притока (`models/inflow`)

Лицензия: MIT.
