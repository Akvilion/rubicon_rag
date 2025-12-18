"""
Приклад використання RAG API
"""
import requests
import time

BASE_URL = "http://localhost:8000"


def test_upload_book(pdf_path: str, book_name: str):
    """Тест завантаження книжки"""
    print(f"\n1. Завантаження книжки '{book_name}'...")

    with open(pdf_path, "rb") as f:
        response = requests.post(
            f"{BASE_URL}/upload",
            files={"file": f},
            data={"book_name": book_name}
        )

    print(f"Статус: {response.status_code}")
    print(f"Відповідь: {response.json()}")
    return response.json()


def test_query(question: str, model: str = None):
    """Тест запиту до системи"""
    print(f"\n2. Запит: '{question}'")
    if model:
        print(f"   Модель: {model}")

    response = requests.post(
        f"{BASE_URL}/query",
        json={
            "question": question,
            "model": model,
            "n_results": 5
        }
    )

    print(f"Статус: {response.status_code}")
    result = response.json()

    if result["status"] == "success":
        print(f"\nВідповідь ({result['model']}):")
        print(result["answer"])
        print(f"\nВикористано контекстних чанків: {result['context_chunks_used']}")
    else:
        print(f"Помилка: {result['message']}")

    return result


def test_switch_model(model: str):
    """Тест зміни моделі"""
    print(f"\n3. Зміна моделі на '{model}'...")

    response = requests.post(
        f"{BASE_URL}/switch-model",
        json={"model": model}
    )

    print(f"Статус: {response.status_code}")
    print(f"Відповідь: {response.json()}")
    return response.json()


def test_stats():
    """Тест отримання статистики"""
    print("\n4. Статистика системи...")

    response = requests.get(f"{BASE_URL}/stats")

    print(f"Статус: {response.status_code}")
    print(f"Відповідь: {response.json()}")
    return response.json()


def test_health():
    """Тест здоров'я сервісу"""
    print("\n0. Перевірка доступності API...")

    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Статус: {response.status_code}")
        print(f"Відповідь: {response.json()}")
        return True
    except Exception as e:
        print(f"Помилка з'єднання: {e}")
        return False


def main():
    """Головна функція тестування"""
    print("=" * 50)
    print("RAG API - Тестування")
    print("=" * 50)

    # Перевірка здоров'я API
    if not test_health():
        print("\nAPI недоступний. Переконайтесь, що сервер запущений.")
        return

    time.sleep(1)

    # Приклад 1: Завантаження книжки
    # ЗАМІНІТЬ 'example_book.pdf' на шлях до вашої PDF книжки
    pdf_path = "example_book.pdf"
    book_name = "Тестова книжка"

    # Розкоментуйте, якщо хочете завантажити книжку
    # try:
    #     test_upload_book(pdf_path, book_name)
    # except Exception as e:
    #     print(f"Помилка завантаження: {e}")

    time.sleep(1)

    # Приклад 2: Запити до системи
    questions = [
        "Про що ця книжка?",
        "Хто головні герої?",
        "Яка основна ідея твору?"
    ]

    # Тест з Qwen моделлю
    print("\n" + "=" * 50)
    print("Тестування з Qwen 2.5 14B")
    print("=" * 50)

    for question in questions:
        try:
            test_query(question, model="qwen")
            time.sleep(1)
        except Exception as e:
            print(f"Помилка запиту: {e}")

    # Тест зміни моделі на OpenAI
    print("\n" + "=" * 50)
    print("Тестування з OpenAI GPT")
    print("=" * 50)

    try:
        test_switch_model("openai")
        time.sleep(1)

        # Той самий запит з OpenAI
        test_query(questions[0], model="openai")
    except Exception as e:
        print(f"Помилка: {e}")

    time.sleep(1)

    # Статистика
    print("\n" + "=" * 50)
    try:
        test_stats()
    except Exception as e:
        print(f"Помилка отримання статистики: {e}")

    print("\n" + "=" * 50)
    print("Тестування завершено")
    print("=" * 50)


if __name__ == "__main__":
    main()
