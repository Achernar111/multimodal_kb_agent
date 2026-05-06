from langchain.tools import tool
from app.vector_store import VectorStoreManager
from typing import List, Dict

vs_manager = VectorStoreManager()

@tool
def search_multimodal_knowledge(query: str) -> str:
    """
    在多模态知识库中搜索与 query 最相关的内容。
    query 可以是文本描述或图像相关问题。
    返回最相关的知识片段（文本或图像描述）。
    """
    docs = vs_manager.similarity_search(query, k=3)
    if not docs:
        return "未找到相关结果。"
    return "\n\n".join([f"[来源: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}" for doc in docs])