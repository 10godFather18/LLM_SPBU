# Реализация Llama3

## Файлы

- `llama3_model.py` - Основная реализация модели
- `test_simple.py` - Скрипт для тестирования
- `run_test.sh` - Shell скрипт для запуска тестов
- `train.py` - Скрипт обучения с TensorBoard
- `config.yaml` - Конфигурация обучения
- `pyproject.toml` - Конфигурация проекта для uv
- `requirements.txt` - Зависимости
- `setup.sh` - Скрипт установки

## Установка

```bash
pip install -r requirements.txt
```

## Запуск тестов

```bash
chmod +x run_test.sh
./run_test.sh
```

Или напрямую:
```bash
python test_simple.py
```

## Запуск обучения

```bash
source .venv/bin/activate

python train.py --config config.yaml
```

```bash
python3 -m tensorboard.main --logdir ./logs
```
