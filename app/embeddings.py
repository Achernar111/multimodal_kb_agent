from langchain_openai import OpenAIEmbeddings
from langchain_core.embeddings import Embeddings
import base64
from io import BytesIO
from PIL import Image
import os

class MultimodalEmbeddings(Embeddings):
    """同时支持文本和图像（图像转标准描述后嵌入）"""
    def __init__(self, model: str = "text-embedding-3-small"):
        self.text_embedder = OpenAIEmbeddings(model=model)
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.text_embedder.embed_documents(texts)
    
    def embed_query(self, text: str) -> list[float]:
        return self.text_embedder.embed_query(text)
    
    def embed_image(self, image_bytes: bytes) -> list[float]:
        """简单方案：调用多模态模型生成图像描述，再嵌入"""
        # 生产环境可用 CLIP 直接编码，此处为保持轻量使用 GPT-4V
        import openai
        base64_image = base64.b64encode(image_bytes).decode('utf-8')
        response = openai.ChatCompletion.create(
            model="gpt-4-vision-preview",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image in detail for retrieval."},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
                ]
            }],
            max_tokens=300
        )
        description = response.choices[0].message.content
        return self.text_embedder.embed_query(description)