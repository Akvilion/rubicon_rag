from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import os
import shutil
from services import RAGService
from config import settings

# Ініціалізація FastAPI
app = FastAPI(
    title="RAG Service API",
    description="API для роботи з RAG системою з підтримкою різних LLM моделей",
    version="1.0.0"
)

# Ініціалізація RAG сервісу
rag_service = RAGService()

# Створення директорії для книжок
os.makedirs(settings.books_dir, exist_ok=True)


# Pydantic моделі
class QueryRequest(BaseModel):
    question: str
    model: Optional[str] = None
    n_results: Optional[int] = 5


class ModelSwitchRequest(BaseModel):
    model: str


# Endpoints

@app.get("/")
async def root():
    """Головна сторінка API"""
    return {
        "message": "RAG Service API",
        "version": "1.0.0",
        "endpoints": {
            "POST /upload": "Завантажити PDF книжку",
            "POST /query": "Запит до RAG системи",
            "POST /switch-model": "Змінити модель",
            "GET /stats": "Статистика системи",
            "DELETE /clear": "Очистити базу даних"
        }
    }


@app.post("/upload")
async def upload_book(
    file: UploadFile = File(...),
    book_name: Optional[str] = Form(None)
):
    """
    Завантаження PDF книжки до RAG системи

    - **file**: PDF файл книжки
    - **book_name**: Назва книжки (опціонально, використовується ім'я файлу)
    """
    try:
        # Перевірка формату файлу
        if not file.filename.endswith('.pdf'):
            raise HTTPException(status_code=400, detail="Тільки PDF файли підтримуються")

        # Використання назви файлу, якщо book_name не вказано
        book_name = book_name or file.filename.replace('.pdf', '')

        # Збереження файлу
        file_path = os.path.join(settings.books_dir, file.filename)

        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Обробка книжки
        result = rag_service.upload_book(file_path, book_name)

        if result["status"] == "error":
            raise HTTPException(status_code=500, detail=result["message"])

        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка завантаження: {str(e)}")


@app.post("/query")
async def query(request: QueryRequest):
    """
    Запит до RAG системи

    - **question**: Запитання до системи
    - **model**: Модель для використання (openai або qwen, опціонально)
    - **n_results**: Кількість контекстних чанків для пошуку (за замовчуванням 5)
    """
    try:
        result = rag_service.query(
            question=request.question,
            model_name=request.model,
            n_results=request.n_results
        )

        if result["status"] == "error":
            raise HTTPException(status_code=400, detail=result["message"])

        return JSONResponse(content=result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка обробки запиту: {str(e)}")


@app.post("/switch-model")
async def switch_model(request: ModelSwitchRequest):
    """
    Зміна активної моделі

    - **model**: Назва моделі (openai або qwen)
    """
    try:
        rag_service.switch_model(request.model)
        return {
            "status": "success",
            "message": f"Модель змінено на {request.model}"
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка зміни моделі: {str(e)}")


@app.get("/stats")
async def get_stats():
    """
    Отримання статистики системи
    """
    try:
        stats = rag_service.get_stats()
        return JSONResponse(content=stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка отримання статистики: {str(e)}")


@app.delete("/clear")
async def clear_database():
    """
    Очищення векторної бази даних
    """
    try:
        rag_service.clear_database()
        return {
            "status": "success",
            "message": "База даних очищена"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка очищення бази: {str(e)}")


@app.get("/health")
async def health_check():
    """Перевірка стану сервісу"""
    return {
        "status": "healthy",
        "service": "RAG API"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )
