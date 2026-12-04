# Источники и лицензии

В репозитории публикуются код экспериментов, агрегированные метрики и вымышленные тестовые ситуации с генерациями. Эксперименты на приватной переписке представлены сводными результатами. Скрипты загружают открытые корпуса и базовые веса в локальный каталог при подготовке прогона.

## Модель и корпуса

- **Qwen3‑4B‑Instruct‑2507.** Используется 4-битная конверсия MLX Community. В карточке исходной модели и у зафиксированного снимка конверсии указана Apache 2.0. [Исходная модель Qwen](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) · [Снимок MLX](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit/tree/50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)
- **«Ревизор» Н. В. Гоголя.** Для эксперимента по переносу стиля использовано TEI-издание RusDraCor. В XML указана CC0 1.0. При подготовке мы выделили реплики Хлестакова и разделили материал по целым сценам. [RusDraCor](https://github.com/dracor-org/rusdracor) · [Зафиксированное TEI-издание](https://raw.githubusercontent.com/dracor-org/rusdracor/c7d05aedea4f3fc9d7cb47b03a7c9c7db87b9386/tei/gogol-revizor.xml) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)
- **Russian MultiWOZ.** Для прогона брались ресторанные диалоги из зафиксированной версии корпуса Анастасии Копачинской и Ильи Никитина. Русский проект указывает MIT для инструментария. Отдельное указание лицензии русских диалогов в его документации не найдено. Англоязычный выпуск MultiWOZ 2.1 опубликован Кембриджским университетом под CC BY 4.0. В публичные примеры проекта входят вымышленные тестовые диалоги и ответы моделей. [Russian MultiWOZ](https://github.com/vonCount/Russian-MultiWOZ/tree/1bd77673533e568ba0746ee304f758296f8dc77f) · [Лицензия инструментария](https://github.com/vonCount/Russian-MultiWOZ/blob/1bd77673533e568ba0746ee304f758296f8dc77f/LICENSE) · [Англоязычный корпус](https://www.repository.cam.ac.uk/items/74e8d468-9442-424a-bb3b-1bb88dcb8673) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Код и методы

- **nanoGPT Андрея Карпати.** Символьная модель в `baseline/model.py` реализована по образцу nanoGPT. Оригинальный текст MIT-лицензии с уведомлением об авторских правах включён в репозиторий для частей, основанных на этом коде. [nanoGPT](https://github.com/karpathy/nanoGPT) · [Текст лицензии](third_party/nanoGPT-LICENSE)
- **Методы дообучения.** В экспериментах применены низкоранговая адаптация модели, обучение адаптеров на 4-битных весах и прямое обучение по предпочтениям. [LoRA](https://arxiv.org/abs/2106.09685) · [QLoRA](https://arxiv.org/abs/2305.14314) · [DPO](https://arxiv.org/abs/2305.18290)
