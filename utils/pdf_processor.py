from pypdf import PdfReader
from typing import List
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os


class PDFProcessor:
    """Обробник PDF файлів для екстракції та розділення тексту"""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
        )

    def extract_text_from_pdf(self, pdf_path: str) -> str:
        """Екстракція тексту з PDF файлу"""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF файл не знайдено: {pdf_path}")

        reader = PdfReader(pdf_path)
        text = ""

        for page in reader.pages:
            text += page.extract_text() + "\n"

        return text

    def split_text_into_chunks(self, text: str) -> List[str]:
        """Розділення тексту на частини (chunks)"""
        chunks = self.text_splitter.split_text(text)
        return chunks

    def process_pdf(self, pdf_path: str) -> List[str]:
        """Повна обробка PDF: екстракція та розділення"""
        text = self.extract_text_from_pdf(pdf_path)
        chunks = self.split_text_into_chunks(text)
        return chunks
