import chromadb
from chromadb.config import Settings as ChromaSettings
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import os


class VectorStore:
    """Векторна база даних для зберігання та пошуку документів"""

    def __init__(self, persist_directory: str = "./chroma_db"):
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)

        # Ініціалізація ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=ChromaSettings(
                anonymized_telemetry=False,
            )
        )

        # Модель для створення embeddings
        self.embedding_model = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')

        # Колекція для документів
        self.collection = None

    def create_collection(self, collection_name: str = "books"):
        """Створення або отримання колекції"""
        try:
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        except Exception as e:
            print(f"Помилка створення колекції: {e}")
            raise

    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        book_name: str = "unknown"
    ):
        """Додавання документів до векторної бази"""
        if not self.collection:
            self.create_collection()

        # Створення embeddings
        embeddings = self.embedding_model.encode(documents).tolist()

        # Якщо метадані не передані, створюємо їх
        if metadatas is None:
            metadatas = [{"book": book_name, "chunk_id": i} for i in range(len(documents))]

        # Генерація унікальних ID
        ids = [f"{book_name}_{i}" for i in range(len(documents))]

        # Додавання до бази
        self.collection.add(
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
            ids=ids
        )

    def search(self, query: str, n_results: int = 5) -> Dict:
        """Пошук релевантних документів"""
        if not self.collection:
            self.create_collection()

        # Створення embedding для запиту
        query_embedding = self.embedding_model.encode([query]).tolist()

        # Пошук
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results
        )

        return results

    def delete_collection(self, collection_name: str = "books"):
        """Видалення колекції"""
        try:
            self.client.delete_collection(name=collection_name)
        except Exception as e:
            print(f"Помилка видалення колекції: {e}")

    def get_collection_count(self) -> int:
        """Отримання кількості документів у колекції"""
        if not self.collection:
            return 0
        return self.collection.count()
