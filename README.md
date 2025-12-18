# RAG Service API 📚

Сервіс для роботи з RAG (Retrieval-Augmented Generation) системою з підтримкою різних LLM моделей для формування відповідей на основі контексту з PDF книжок.

## Особливості

- **Підтримка декількох LLM моделей**:
  - OpenAI GPT (gpt-4, gpt-3.5-turbo)
  - Qwen 2.5 14B (локальна модель)
- **Обробка PDF документів** з автоматичним розділенням на частини
- **Векторна база даних** (ChromaDB) для ефективного пошуку контексту
- **REST API** на базі FastAPI
- **Docker підтримка** для легкого розгортання
- **Можливість перемикання між моделями** в реальному часі

## Структура проєкту

```
rubicon_rag/
├── main.py                 # FastAPI додаток
├── config.py              # Конфігурація
├── requirements.txt       # Python залежності
├── Dockerfile            # Docker образ
├── docker-compose.yml    # Docker Compose конфігурація
├── .env.example          # Приклад environment змінних
├── models/               # LLM моделі
│   ├── llm_interface.py
│   ├── openai_model.py
│   └── qwen_model.py
├── utils/                # Утиліти
│   ├── pdf_processor.py
│   └── vector_store.py
├── services/             # Бізнес-логіка
│   └── rag_service.py
├── books/                # PDF книжки (створюється автоматично)
└── chroma_db/           # База даних (створюється автоматично)
```

## Швидкий старт

### 1. Клонування репозиторію

```bash
git clone <repository-url>
cd rubicon_rag
```

### 2. Налаштування environment змінних

```bash
cp .env.example .env
```

Відредагуйте `.env` файл:

```env
# Для використання OpenAI
OPENAI_API_KEY=your_openai_api_key_here

# За замовчуванням модель (openai або qwen)
DEFAULT_MODEL=qwen

# Шляхи
CHROMA_PERSIST_DIR=./chroma_db
```

### 3. Запуск через Docker (рекомендовано)

```bash
# Збірка та запуск
docker-compose up -d

# Перегляд логів
docker-compose logs -f

# Зупинка
docker-compose down
```

### 4. Запуск локально (альтернатива)

```bash
# Створення віртуального середовища
python -m venv venv
source venv/bin/activate  # На Windows: venv\Scripts\activate

# Встановлення залежностей
pip install -r requirements.txt

# Запуск сервера
python main.py
```

## Використання API

API доступний за адресою: `http://localhost:8000`

Документація API (Swagger): `http://localhost:8000/docs`

### Основні endpoints

#### 1. Завантаження книжки

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@/path/to/book.pdf" \
  -F "book_name=My Book"
```

Або через Python:

```python
import requests

with open("book.pdf", "rb") as f:
    files = {"file": f}
    data = {"book_name": "My Book"}
    response = requests.post("http://localhost:8000/upload", files=files, data=data)
    print(response.json())
```

#### 2. Запит до системи

```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Про що ця книжка?",
    "model": "qwen",
    "n_results": 5
  }'
```

Або через Python:

```python
import requests

response = requests.post("http://localhost:8000/query", json={
    "question": "Про що ця книжка?",
    "model": "qwen",  # або "openai"
    "n_results": 5
})

result = response.json()
print(result["answer"])
```

#### 3. Зміна моделі

```bash
curl -X POST "http://localhost:8000/switch-model" \
  -H "Content-Type: application/json" \
  -d '{"model": "openai"}'
```

#### 4. Статистика системи

```bash
curl -X GET "http://localhost:8000/stats"
```

#### 5. Очищення бази даних

```bash
curl -X DELETE "http://localhost:8000/clear"
```

## Приклад використання (Python клієнт)

```python
import requests

BASE_URL = "http://localhost:8000"

# 1. Завантажити книжку
with open("my_book.pdf", "rb") as f:
    response = requests.post(
        f"{BASE_URL}/upload",
        files={"file": f},
        data={"book_name": "My Book"}
    )
    print(response.json())

# 2. Задати питання з використанням Qwen
response = requests.post(f"{BASE_URL}/query", json={
    "question": "Хто головний герой книжки?",
    "model": "qwen",
    "n_results": 5
})
print(response.json()["answer"])

# 3. Змінити модель на OpenAI
requests.post(f"{BASE_URL}/switch-model", json={"model": "openai"})

# 4. Задати те ж питання з OpenAI
response = requests.post(f"{BASE_URL}/query", json={
    "question": "Хто головний герой книжки?",
    "n_results": 5
})
print(response.json()["answer"])

# 5. Отримати статистику
response = requests.get(f"{BASE_URL}/stats")
print(response.json())
```

## Конфігурація моделей

### OpenAI

Для використання OpenAI GPT потрібно:
1. Отримати API ключ на https://platform.openai.com
2. Додати його в `.env` файл: `OPENAI_API_KEY=sk-...`
3. Встановити модель в `config.py`: `openai_model_name = "gpt-4"`

### Qwen 2.5 14B

Локальна модель, яка завантажується автоматично при першому використанні.

**Системні вимоги:**
- GPU: NVIDIA з 24+ GB VRAM (рекомендовано)
- CPU: Можливо, але повільно
- RAM: 32+ GB

Для використання GPU в Docker розкоментуйте секцію `deploy` в `docker-compose.yml`.

## Налаштування продуктивності

### Для Qwen моделі

1. **GPU підтримка** (Docker):
```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          count: 1
          capabilities: [gpu]
```

2. **Оптимізація пам'яті** в [models/qwen_model.py](models/qwen_model.py):
- Використовується `torch.float16` для GPU
- `device_map="auto"` для автоматичного розподілу
- `low_cpu_mem_usage=True` для економії RAM

### Налаштування chunks

У [utils/pdf_processor.py](utils/pdf_processor.py):
```python
PDFProcessor(
    chunk_size=1000,      # Розмір частини тексту
    chunk_overlap=200     # Перекриття між частинами
)
```

## Troubleshooting

### Помилка: "OPENAI_API_KEY не знайдено"
Переконайтесь, що ви створили `.env` файл та додали ключ.

### Помилка завантаження Qwen моделі
- Перевірте наявність GPU: `nvidia-smi`
- Встановіть CUDA toolkit
- Зменшіть розмір моделі або використовуйте квантизацію

### Повільна робота
- Використовуйте GPU для Qwen
- Зменшіть `n_results` в запитах
- Зменшіть `chunk_size` для швидшої обробки

## Розробка

### Додавання нової моделі

1. Створіть клас в `models/`, який наслідує `LLMInterface`
2. Реалізуйте методи `generate_response()` та `get_model_name()`
3. Додайте модель в `RAGService.get_model()`

### Тестування

```bash
# Запуск тестів (коли будуть додані)
pytest tests/

# Перевірка типів
mypy .
```

## Ліцензія

MIT

## Автор

Створено для роботи з RAG системами та LLM моделями.
