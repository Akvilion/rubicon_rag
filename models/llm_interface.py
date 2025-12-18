from abc import ABC, abstractmethod
from typing import List, Dict


class LLMInterface(ABC):
    """Базовий інтерфейс для всіх LLM моделей"""

    @abstractmethod
    def generate_response(self, query: str, context: List[str]) -> str:
        """Генерація відповіді на основі запиту та контексту"""
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Отримання назви моделі"""
        pass

    def format_prompt_with_context(self, query: str, context: List[str]) -> str:
        """Форматування промпту з контекстом з книжки"""
        context_text = "\n\n".join(context)

        prompt = f"""На основі наступного контексту з книжки, дай відповідь на запитання.
Використовуй тільки інформацію з наданого контексту. Якщо відповіді немає в контексті, скажи про це.

КОНТЕКСТ З КНИЖКИ:
{context_text}

ЗАПИТАННЯ: {query}

ВІДПОВІДЬ:"""

        return prompt
