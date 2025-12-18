from typing import Dict, List, Optional
from utils import PDFProcessor, VectorStore
from models import OpenAIModel, QwenModel, LLMInterface
from config import settings
import os


class RAGService:
    """Сервіс для роботи з RAG системою"""

    def __init__(self):
        self.pdf_processor = PDFProcessor()
        self.vector_store = VectorStore(persist_directory=settings.chroma_persist_dir)
        self.vector_store.create_collection()

        # Словник моделей
        self.models: Dict[str, Optional[LLMInterface]] = {
            "openai": None,
            "qwen": None
        }

        self.current_model_name = settings.default_model

    def get_model(self, model_name: str) -> LLMInterface:
        """Отримання або ініціалізація моделі"""
        if model_name not in self.models:
            raise ValueError(f"Невідома модель: {model_name}. Доступні: openai, qwen")

        # Ініціалізація моделі, якщо вона ще не завантажена
        if self.models[model_name] is None:
            if model_name == "openai":
                self.models[model_name] = OpenAIModel()
            elif model_name == "qwen":
                self.models[model_name] = QwenModel()

        return self.models[model_name]

    def switch_model(self, model_name: str):
        """Зміна активної моделі"""
        if model_name not in self.models:
            raise ValueError(f"Невідома модель: {model_name}. Доступні: openai, qwen")

        self.current_model_name = model_name

    def upload_book(self, pdf_path: str, book_name: str) -> Dict:
        """Завантаження та обробка книжки"""
        try:
            # Обробка PDF
            chunks = self.pdf_processor.process_pdf(pdf_path)

            # Додавання до векторної бази
            self.vector_store.add_documents(
                documents=chunks,
                book_name=book_name
            )

            return {
                "status": "success",
                "message": f"Книжка '{book_name}' успішно завантажена",
                "chunks_count": len(chunks)
            }

        except Exception as e:
            return {
                "status": "error",
                "message": f"Помилка завантаження книжки: {str(e)}"
            }

    def query(
        self,
        question: str,
        model_name: Optional[str] = None,
        n_results: int = 5
    ) -> Dict:
        """Запит до RAG системи"""
        try:
            # Використання вказаної моделі або поточної
            active_model = model_name or self.current_model_name
            model = self.get_model(active_model)

            # Пошук релевантного контексту
            search_results = self.vector_store.search(question, n_results=n_results)

            if not search_results["documents"] or len(search_results["documents"][0]) == 0:
                return {
                    "status": "error",
                    "message": "Не знайдено релевантного контексту. Спочатку завантажте книжку."
                }

            # Отримання контекстних документів
            context_documents = search_results["documents"][0]

            # Генерація відповіді
            response = model.generate_response(question, context_documents)

            return {
                "status": "success",
                "question": question,
                "answer": response,
                "model": model.get_model_name(),
                "context_chunks_used": len(context_documents),
                "context": context_documents[:2]  # Перші 2 чанки для референсу
            }

        except Exception as e:
            return {
                "status": "error",
                "message": f"Помилка при обробці запиту: {str(e)}"
            }

    def get_stats(self) -> Dict:
        """Отримання статистики системи"""
        return {
            "documents_count": self.vector_store.get_collection_count(),
            "current_model": self.current_model_name,
            "available_models": list(self.models.keys())
        }

    def clear_database(self):
        """Очищення векторної бази даних"""
        self.vector_store.delete_collection()
        self.vector_store.create_collection()
