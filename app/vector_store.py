from langchain_chroma import Chroma
from app.embeddings import MultimodalEmbeddings
import os

class VectorStoreManager:
    def __init__(self):
        self.embeddings = MultimodalEmbeddings()
        self.collection_name = os.getenv("COLLECTION_NAME", "multimodal_kb")
        self.persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        self.vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_dir
        )
    
    def add_texts(self, texts, metadatas=None):
        return self.vectorstore.add_texts(texts, metadatas)
    
    def similarity_search(self, query, k=4):
        return self.vectorstore.similarity_search(query, k=k)