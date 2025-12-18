from openai import OpenAI
from typing import List
from .llm_interface import LLMInterface
from config import settings


class OpenAIModel(LLMInterface):
    """OpenAI GPT модель"""

    def __init__(self, model_name: str = None, api_key: str = None):
        self.model_name = model_name or settings.openai_model_name
        api_key = api_key or settings.openai_api_key

        if not api_key:
            raise ValueError("OpenAI API key не знайдено. Встановіть OPENAI_API_KEY в .env")

        self.client = OpenAI(api_key=api_key)

    def generate_response(self, query: str, context: List[str]) -> str:
        """Генерація відповіді через OpenAI API"""
        try:
            prompt = self.format_prompt_with_context(query, context)

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "Ти помічник, який відповідає на запитання на основі контексту з книжки. Відповідай українською мовою."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.7,
                max_tokens=1500
            )

            return response.choices[0].message.content

        except Exception as e:
            return f"Помилка при генерації відповіді: {str(e)}"

    def get_model_name(self) -> str:
        return f"OpenAI: {self.model_name}"
