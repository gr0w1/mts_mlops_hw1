# Fraud Detection Service

Docker-сервис для пакетного скоринга транзакций с помощью заранее обученной модели `CatBoostClassifier`.

Сервис принимает файл `test.csv`, выполняет препроцессинг, рассчитывает вероятность мошеннической транзакции и формирует файл для отправки в Kaggle в формате шаблона.

Обучение модели внутри контейнера не выполняется. Контейнер используется только для inference на CPU.

## Возможности

После запуска контейнер последовательно выполняет четыре этапа ML-пайплайна:

1. Загружает входной файл из директории `input/`.
2. Выполняет препроцессинг и формирование признаков.
3. Загружает обученную модель CatBoost и рассчитывает предсказания.
4. Сохраняет результаты в директорию `output/`.

Дополнительно сервис формирует:

- JSON-файл с топ-5 наиболее важных признаков модели;
- PNG-файл с графиком плотности распределения предсказанных скоров.

## Структура проекта

```text
fraud-detection-service/
├── app/
│   └── main.py                    # запуск полного inference-пайплайна
├── input/
│   ├── test.csv                   # датасет для скоринга
│   └── sample_submition.csv       # шаблон результата из Kaggle
├── models/
│   └── my_catboost.cbm            # обученная модель CatBoost
├── output/                        # директория с результатами
├── src/
│   ├── data_loader.py             # загрузка входного файла
│   ├── preprocessing.py           # препроцессинг и генерация признаков
│   ├── scorer.py                  # загрузка модели и скоринг
│   └── output_writer.py           # сохранение результатов
├── Dockerfile
├── requirements.txt
└── README.md
```

Этапы загрузки данных, препроцессинга, скоринга и сохранения результата реализованы отдельными скриптами в директории `src/`. Файл `app/main.py` последовательно запускает эти этапы.

## Препроцессинг данных

Во время препроцессинга сервис:

- рассчитывает расстояние `haversine` между координатами клиента и продавца;
- преобразует `transaction_time` в формат даты и времени;
- извлекает признаки `year`, `month`, `day`, `hour`, `minute` и `weekend`;
- удаляет исходный столбец `transaction_time`;
- удаляет текстовые столбцы `name_1`, `name_2` и `street`;
- передаёт модели признаки в том порядке, который сохранён в обученной модели.

Категориальные признаки обрабатываются CatBoost.

## Подготовка входных данных

В директорию `input/` необходимо поместить два файла:

```text
input/test.csv
input/sample_submition.csv
```

`test.csv` содержит объекты, для которых необходимо получить предсказания.

`sample_submition.csv` является шаблоном из Kaggle. Из него сервис получает названия и порядок столбцов итогового файла. В используемом шаблоне содержатся столбцы:

```text
index,prediction
```

Количество строк в `sample_submition.csv` должно совпадать с количеством строк в `test.csv`.

## Сборка Docker image

Клонируйте репозиторий и перейдите в его директорию:

```bash
git clone <URL_РЕПОЗИТОРИЯ>
cd fraud-detection-service
```

Соберите Docker image:

```bash
docker build -t fraud-detector:v1 .
```

После успешной сборки image можно проверить командой:

```bash
docker images fraud-detector
```

## Запуск на macOS или Linux

Из корневой директории проекта выполните:

```bash
docker run --rm \
  -e SAMPLE_SUBMISSION_NAME=sample_submition.csv \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  fraud-detector:v1
```

Параметр

```text
-e SAMPLE_SUBMISSION_NAME=sample_submition.csv
```

передаёт контейнеру фактическое имя шаблона из Kaggle. Это необходимо, поскольку файл в соревновании называется `sample_submition.csv`.

## Запуск на Windows PowerShell

```powershell
docker run --rm `
  -e SAMPLE_SUBMISSION_NAME=sample_submition.csv `
  -v "${PWD}/input:/app/input" `
  -v "${PWD}/output:/app/output" `
  fraud-detector:v1
```

## Результаты работы

После успешного завершения контейнера в директории `output/` появятся файлы:

| Файл | Содержание |
|---|---|
| `submission.csv` | предсказания модели в формате шаблона Kaggle |
| `feature_importances.json` | топ-5 наиболее важных признаков модели |
| `scores_density.png` | график плотности распределения предсказанных скоров |

Файл `submission.csv` будет иметь структуру шаблона `sample_submition.csv`.

В столбец `prediction` записывается бинарный прогноз модели. Класс `1` присваивается, если рассчитанная вероятность мошенничества превышает установленный порог.

## Переменные окружения

Сервис поддерживает следующие переменные окружения:

| Переменная | Значение по умолчанию | Назначение |
|---|---:|---|
| `INPUT_FILENAME` | `test.csv` | имя входного файла в директории `input/` |
| `SAMPLE_SUBMISSION_NAME` | `sample_submission.csv` | имя файла-шаблона в директории `input/` |
| `THRESHOLD` | `0.5` | порог преобразования вероятности в бинарный класс |

Так как файл из Kaggle называется `sample_submition.csv`, при запуске контейнера передаётся:

```bash
-e SAMPLE_SUBMISSION_NAME=sample_submition.csv
```

Пример запуска с другим порогом классификации:

```bash
docker run --rm \
  -e SAMPLE_SUBMISSION_NAME=sample_submition.csv \
  -e THRESHOLD=0.4 \
  -v "$(pwd)/input:/app/input" \
  -v "$(pwd)/output:/app/output" \
  fraud-detector:v1
```

## Используемые технологии

- Python 3.11;
- CatBoost;
- pandas;
- NumPy;
- Matplotlib;
- Docker.
