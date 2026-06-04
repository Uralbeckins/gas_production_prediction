# omega_model2

Оркестратор **мультимодельного прокси-прогноза** на базе TNavigator: пласт (per_connection) + приток + сеть (TODO).

**Версия:** 0.3.0 · **Python:** ≥ 3.12

Обзор стека: [../README.md](../README.md).

## Зависимости

- `omega-parser` ≥ 0.9.1
- `per-connection-model` ≥ 0.2.4

## Запуск

```bash
pip install -e ./omega_parser
pip install -e ./per_connection_model
pip install -e ./omega_model2

python -m omega_model2.pipeline -cf /path/to/multimodel_config.yaml
```

## Что делает MultiModelManager

1. Загружает `dataset.pkl`, `add_extra_data()`
2. Загружает `model.pkl` для CBP и BSWAT (`ReservoirModelConfig.model_type: LR`)
3. `prepare_data()` — FE-буферы, inflow-колонки
4. `forecast()` — цикл по `timestamp_idx`: reservoir → inflow → post-processing
5. `eval.evaluate()` — сравнение с TNAV (CBP_TNAV vs CBP, BSWAT_TNAV vs BSWAT, inflow-метрики)

Ключевой файл: `manager/manager.py`.

## Конфиг

YAML читается в `pipeline.py`: секция `pipeline_config` + параметры для `MultiModelManager.from_config_file()`.

Пример полей:

- `dataset_path` — путь к `dataset.pkl`
- `enable_reservoir_model` / `enable_inflow_model`
- `reservoir_model_config.CBP.model_path` — `model.pkl` из TrainingComponent
- `reservoir_model_config.BSWAT.model_path` — отдельный прогон с `target: BSWAT`

## Связь с per_connection_model

`ReservoirModelManager` импортирует `ReservoirModel` из `per_connection_model` и на каждом шаге вызывает `predict_single_timestamp`. Обучение всегда выполняется пайплайном `per_connection_model`, не в omega_model2.
