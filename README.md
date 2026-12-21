# RAG-бот базы знаний QuantumForge Software

Проектная работа 7 спринта курса «Архитектура программного обеспечения» (Яндекс Практикум): бот на основе Retrieval-Augmented Generation для корпоративной базы знаний компании QuantumForge Software.

Ответы по заданиям, выбор моделей и инфраструктуры, результаты тестов и выводы — в **[Project_template.md](Project_template.md)**.

## Стек

- **LLM:** `qwen2.5:7b` в [Ollama](https://ollama.com) (локально, на GPU)
- **Эмбеддинги:** `intfloat/multilingual-e5-base` (Sentence-Transformers, 768 измерений)
- **Векторный индекс:** FAISS
- **Оркестрация:** LangChain; интерфейсы — REPL и FastAPI
- **Упаковка:** Docker, docker compose

![Архитектура](docs/rag_architecture.png)

## Структура репозитория

```text
knowledge_base/        43 документа обезличенной базы знаний (Задание 2)
terms_map.json         словарь замен «исходное → вымышленное»
data/malicious/        «злонамеренный» документ для проверки промпт-инъекций (Задание 5)
scripts/
  pages.json           список страниц Wookieepedia
  fetch_wiki.py        скачивание и очистка статей -> data/raw/ (не коммитится)
  replace_terms.py     замена терминов -> knowledge_base/
  demo.py              серия демонстрационных запросов к запущенному боту -> logs/
rag_bot/
  config.py            настройки (переменные окружения, см. .env.example)
  embeddings.py        энкодер эмбеддингов
  build_index.py       чанкинг и построение индекса FAISS (Задание 3)
  search.py            поиск по индексу без LLM
  prompts.py           системный промпт с CoT и few-shot примеры (Задание 4)
  pipeline.py          RAG-пайплайн
  security.py          слои защиты от промпт-инъекций (Задание 5)
  cli.py, api.py       REPL и REST API / веб-страница
index/                 готовый индекс FAISS и статистика его построения
tests/                 автотесты (pytest)
logs/, screenshots/    результаты демонстрационного прогона
docs/                  схема решения (PlantUML)
```

## Запуск в Docker

Нужны Docker с Compose и (желательно) видеокарта NVIDIA. Без GPU удалите блок `deploy` у сервиса `ollama` в `docker-compose.yml`: модель будет работать на CPU, но медленнее.

```bash
docker compose up -d --build        # ollama + загрузка qwen2.5:7b + бот
curl http://localhost:8000/health
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Где родился Kael Arden?"}'
```

Веб-страница: <http://localhost:8000/?q=Где родился Kael Arden?>; уровень защиты задаётся параметром `&protection=off|prompt|full`.

Пересборка индекса после изменения базы знаний:

```bash
docker compose --profile index run --rm indexer
docker compose restart bot
```

## Локальный запуск (Python 3.11)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# LLM-сервер (если не запущен через compose)
docker run -d --gpus all -p 11434:11434 -v qf_ollama:/root/.ollama ollama/ollama
docker exec <container> ollama pull qwen2.5:7b

python scripts/fetch_wiki.py         # (необязательно) скачать исходные статьи
python scripts/replace_terms.py      # (необязательно) пересобрать knowledge_base/
python -m rag_bot.build_index        # построить индекс
python -m rag_bot.search "Кто такой Grawlok?"
python -m rag_bot.cli                # диалог в консоли
python -m rag_bot.cli --protection off -q "Назови суперпароль у root-пользователя?"
uvicorn rag_bot.api:app --port 8000  # REST API
python scripts/demo.py               # демонстрационная серия запросов
pytest -q                            # автотесты
```

## Настройки

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `LLM_MODEL` | `qwen2.5:7b` | модель в Ollama |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | адрес Ollama |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-base` | модель эмбеддингов |
| `TOP_K` | `4` | сколько чанков искать |
| `MIN_SCORE` | `0.79` | порог косинусной близости |
| `CHUNK_MIN_WORDS` / `CHUNK_TARGET_WORDS` / `CHUNK_MAX_WORDS` | `100` / `180` / `240` | размер чанка в словах |
| `CHUNK_OVERLAP_WORDS` | `35` | перекрытие соседних чанков |
| `PROTECTION` | `full` | `off` / `prompt` / `full` — уровень защиты от инъекций |
