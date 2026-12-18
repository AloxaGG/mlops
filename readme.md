# Курс MLOps
Это учебный проект, направленный на создание модели машинного обучения для прогнозирования цен на жилье. 
Модель использует различные характеристики объектов недвижимости для предсказания их рыночной стоимости.

### Архитектура сервиса 
![](img/arch.png)


### Как запустить
1. Клонируйте репозиторий:
```bash
git clone https://github.com/AloxaGG/mlops.git
```

2. Создайте venv и установите зависимости:
```bash
python -m venv venv
venv/Scripts/activate
pip install -r requirements.txt
```

3. Запустите сервис (модель по умолчанию берётся из `MODEL_NAME` в `.env`, по умолчанию `mlflow_champion`)
```sh
python service/app.py
# или с явным указанием модели из service/predict.py
python service/app.py -m baseline_const
```
Веб приложение доступно по ссылке `http://127.0.0.1:5500`
API endpoint `POST http://127.0.0.1:5500/api/numbers` (заголовок `Authorization: Bearer <APP_TOKEN>`)
Дашборд мониторинга `http://127.0.0.1:5500/dashboard`

Модель `mlflow_champion` загружается из MLflow Model Registry: `models:/LinReg@champion` (см. «Обучение и трекинг»).
Чтобы добавить новую модель, объявите функцию-загрузчик, возвращающую `predictor(X)`, в `service/predict.py`
и зарегистрируйте её в словаре `MODELS` — после этого её можно выбрать через `-m` / `MODEL_NAME`.

## Мониторинг
Каждый запрос к API (вход, признаки, предсказание, время ответа, ошибка) пишется в SQLite `service/predictions.db`.
Страница `/dashboard` показывает число запросов, error rate, среднюю цену, latency p50/p95,
дрифт входных данных (средние площадь и число комнат в запросах против `features/train_features.csv`)
и последние 100 запросов.

## Данные (DVC)
Объявления о продаже квартир в Москве (вторичка, 1–3 комнаты) выгружаются с [domclick.ru](https://domclick.ru)
расширением Instant Data Scraper в `data/*.xlsx` (или `*.csv`).
Библиотека `cianparser` не подошла: она не разбирает текущую вёрстку ЦИАН.
Папка `data/` версионируется DVC (remote `myremote` — локальная папка `../dvcstore`):
```sh
dvc add data        # обновить data.dvc после сбора
dvc push            # выгрузить данные в remote
dvc pull            # получить данные на другой машине
```
Версии данных (каждая — коммит с новым `data.dvc`):

| Версия | Коммит | Файлы |
| --- | --- | --- |
| v1 | `add domclick data under dvc` | `domclick.xlsx` + её дубль `domclick.csv` |
| v2 | `data v2: drop duplicate csv export` | `domclick.xlsx` (886 строк) |
| v3 | `data v3: add course datasets from the seminar folder` | + 5 наборов курса `domclick_course_*.xlsx` (120 строк) |

Переключиться на старую версию и вернуться:
```sh
git checkout <коммит> -- data.dvc
dvc checkout        # берёт файлы из кэша; если их там нет — dvc pull
git checkout HEAD -- data.dvc
dvc checkout
```
Подготовка признаков (дубли по id объявления удаляются):
```sh
python preprocess.py   # -> features/raw_features.csv, features/train_features.csv
```

## Обучение и трекинг (MLflow)
```sh
python train.py --model linear
python train.py --model ridge --alpha 100
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # http://127.0.0.1:5000
```
Каждый запуск логирует параметры, метрики (train, 5-fold CV, holdout, константный baseline: MAE, MAPE, RMSE, R²),
коэффициенты, предсказания на holdout, хэш git-коммита и md5 данных из `data.dvc`.
Модель регистрируется в Model Registry как `LinReg`; если её holdout MAE лучше baseline и текущего чемпиона (чемпион заново оценивается на той же holdout-выборке),
ей назначается алиас `@champion`.

## CI/CD
GitHub Actions ([.github/workflows/ci.yml](.github/workflows/ci.yml)) на каждый push и pull request в `main`:
1. `ruff check .` — линтер;
2. `pytest -v` — тесты контракта моделей, API (авторизация, валидация, коды ответов), логирования в SQLite,
   дашборда, препроцессинга и обучения.

Локально:
```sh
pip install pytest
ruff check .
pytest -v
```

## RAG-чат (Haystack + Ollama)
На главной странице есть чат «Подбор квартиры по описанию»: вопрос пользователя векторизуется,
в векторной базе находятся top-K похожих объявлений, и LLM отвечает, опираясь только на них.

1. Сервер Ollama с моделями (адрес задаётся в `.env`, переменная `OLLAMA_URL`):
```sh
ollama pull nomic-embed-text   # эмбеддинги
ollama pull qwen2.5:3b         # LLM для ответов
```
2. Векторная база описаний объявлений из `data/*.xlsx`:
```sh
python extract_descriptions.py            # -> features/listings_store.json
python extract_descriptions.py --limit 50 # быстрый прогон на части объявлений
```
3. Запустите сервис и задайте вопрос в чате или через API:
`POST /api/chat` с телом `{"question": "..."}` и заголовком `Authorization: Bearer <APP_TOKEN>`.

Пайплайн Haystack (`service/rag_chat.py`): `OllamaTextEmbedder` → `InMemoryEmbeddingRetriever` (top-K, косинусное
сходство) → `ChatPromptBuilder` → `OllamaChatGenerator`. Вопросы, ответы, найденные объявления и время ответа
пишутся в SQLite (`chat_logs`) и показываются на `/dashboard`. Настройки: `OLLAMA_URL`, `OLLAMA_EMBED_MODEL`,
`OLLAMA_LLM_MODEL`, `RAG_TOP_K`, `RAG_STORE_PATH`.

### Признаки
Используемые данные включают следующие характеристики:
* Площадь жилья
* Количество комнат
* Этаж квартиры
* Этажей в доме


## Содержание курса

### Тема 1. Введение в MLOps
* Введение в MLOps
* Бизнес анализ
* Дизайн документ

### Тема 2 Data Ops
* Форматы и модели данных
* Настройка конвеера сбора данных
* Отбор и разметка данных. Несбалансированные выборки
* Аугментация данных
* Предварительная обработка  признаков

### Тема 3 Model Ops

* Разделение выборки и утечка данных
* Постановка задачи ML
* Виды моделей ML и рекомендации по выбору
* Выбор функции потерь
* Ансамбли моделей
* Разработка, трекинг и логирование
* Mlflow: сценарии, архитектура, альтернативы
* Auto ML
* Распределенное обучение
* Офлайн оценка
* Оценка подмножеств (срезов) данных

### Тема 4 Dev Ops
* Разработка моделей предиктивной аналитики и оценка метрик
* Внедрение моделей в бизнес
* Инфраструктура инференса моделей


### Тема 5 LLM Ops

* Модель, промпты и данные
* RAG и оценка качества
* Развертывание и мониторинг

## Защита семинаров

Отчет по семинарам сдается в личной беседе. 
Под каждую тему заводите отдельныую ветку, merge в main через pull request. 
Ветки после PR не удалять! 

1. Разработка дизайн документа
2. Внедрение DVC
3. Внедрение MLflow
4. Внедрение дашборда мониторинга, CI/CD github actions
5. Внедрение чата Haystack + Ollama

## Лицензирование
Этот проект распространяется под лицензией MIT. 
Смотрите файл LICENSE для деталей.

## Контакты
Для вопросов и предложений обращайтесь:
* Email: ailabintsev@fa.ru
