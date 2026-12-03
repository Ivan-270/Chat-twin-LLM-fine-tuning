# Карта проекта

Все команды запускаются из корня проекта.

| Где | Что хранится |
|---|---|
| [README.md](README.md) | Описание проекта «chat-twin & LLM fine-tuning», сводка экспериментов и запуск публичного сценария. |
| [RESEARCH_REPORT.md](RESEARCH_REPORT.md) | Гипотезы, протоколы, полные таблицы и примеры из синтетических тестов. |
| [results/](results/) | Публичные отчёты по бронированию и оценки 288 генераций в CSV. |
| [baseline/](baseline/) | Символьный Transformer с нуля и команды обучения и генерации. |
| [preprocessing/](preprocessing/) | Конвертация собственного экспорта Telegram и построение хронологии и Reply-цепочек. |
| [finetune/](finetune/) | SFT, DPO, абляция Reply, поиск BM25 и публичные эксперименты. |
| [requirements.txt](requirements.txt) | Версии библиотек для прогонов Qwen в MLX. Для символьной модели нужен PyTorch, для чтения HTML — Beautiful Soup. |

## Точки запуска

| Задача | Куда смотреть |
|---|---|
| Подготовка собственного экспорта | Модули [preprocessing/](preprocessing/). Пример запуска — `python -m preprocessing.prepare_replies --help`. |
| Символьная модель | [baseline/train.py](baseline/train.py) и [baseline/chat.py](baseline/chat.py) |
| SFT и Reply-only | [Конфиг SFT](finetune/lora_qwen3_4b_v2.yaml), [продолжение Reply-only](finetune/resume_reply_only.py) |
| Предпочтения и ручная разметка | [finetune/DPO.md](finetune/DPO.md) |
| Контролируемая абляция и поиск | [finetune/reply_ablation.py](finetune/reply_ablation.py), [finetune/history_retrieval.py](finetune/history_retrieval.py) |
| Хлестаков | [finetune/revizor.py](finetune/revizor.py) и публичные сценарии `finetune/revizor_*.jsonl` |
| Текстовое дообучение на MultiWOZ | [finetune/BOOKING.md](finetune/BOOKING.md) |
| Структурированный ответ и терминальный чат | [finetune/BOOKING_ACTIONS.md](finetune/BOOKING_ACTIONS.md) |

При воспроизведении экспериментов сырые входы и результаты записываются в `data/`, адаптеры — в `adapters/` или в каталог прогона, веса символьной модели — в `baseline/out/`. Эти каталоги исключены правилами Git.
