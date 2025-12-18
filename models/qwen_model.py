from typing import List
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from .llm_interface import LLMInterface
from config import settings


class QwenModel(LLMInterface):
    """Qwen 2.5 14B модель"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.qwen_model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Завантаження моделі {self.model_name}...")
        print(f"Використовується пристрій: {self.device}")

        # Завантаження токенізатора
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True
        )

        # Завантаження моделі з оптимізацією
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        )

        if self.device == "cpu":
            self.model = self.model.to(self.device)

        print("Модель завантажена успішно!")

    def generate_response(self, query: str, context: List[str]) -> str:
        """Генерація відповіді через Qwen модель"""
        try:
            prompt = self.format_prompt_with_context(query, context)

            # Форматування для Qwen
            messages = [
                {"role": "system", "content": "Ти помічник, який відповідає на запитання на основі контексту з книжки. Відповідай українською мовою."},
                {"role": "user", "content": prompt}
            ]

            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            # Токенізація
            model_inputs = self.tokenizer([text], return_tensors="pt").to(self.device)

            # Генерація
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **model_inputs,
                    max_new_tokens=1500,
                    temperature=0.7,
                    top_p=0.9,
                    do_sample=True
                )

            # Декодування
            generated_ids = [
                output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]

            response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

            return response

        except Exception as e:
            return f"Помилка при генерації відповіді: {str(e)}"

    def get_model_name(self) -> str:
        return f"Qwen: {self.model_name}"
