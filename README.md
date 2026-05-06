# 多模态知识库 Agent（基于 LangChain）

**高频调用、生产就绪**的智能体，支持文本与图像混合检索，基于 LangChain + Chroma + OpenAI 构建。

## 核心特性

- 🔍 **多模态检索** – 文本与图像（通过 GPT‑4V 生成描述或接入 CLIP）
- ⚡ **高频友好** – FastAPI 异步接口、连接复用、延迟日志
- 🧠 **LangChain Agent** – 使用 `create_openai_tools_agent` + 自定义工具
- 📦 **持久化存储** – Chroma 向量库，重启不丢失
- 🐳 **一键部署** – Docker Compose 快速启动

## 快速开始

### 1. 克隆仓库并配置

```bash
git clone https://github.com/YOUR_USERNAME/multimodal_kb_agent.git
cd multimodal_kb_agent
cp .env.example .env
```



### 2. 安装依赖

```bash
pip install -r requirements.txt
```



### 3. 导入知识数据

导入文本文件（支持 txt，自动分块）：

bash

```
python scripts/ingest_text.py --dir ./data/texts
```



导入图片（自动调用 GPT‑4V 生成描述并索引）：

bash

```
python scripts/ingest_images.py --dir ./data/images
```



### 4. 启动 Agent 服务

bash

```
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```



### 5. 发起查询

bash

```
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "产品架构图中包含了哪些模块？"}'
```



返回示例：

json

```
{
  "answer": "根据知识库中的架构图描述，产品包含数据接入层、计算引擎和 API 网关三个模块……",
  "latency_ms": 156.32
}
```



## Docker 部署（推荐）

bash

```
docker-compose up --build
```



服务将运行在 `http://localhost:8000`，向量数据持久化在 `./chroma_db` 目录。

## API 文档

启动服务后访问 `http://localhost:8000/docs` 查看自动生成的 OpenAPI 文档。

### 主要端点

| 方法 | 路径      | 说明                          |
| :--- | :-------- | :---------------------------- |
| POST | `/query`  | 向 Agent 提问，返回答案与耗时 |
| GET  | `/health` | 健康检查                      |

### 请求体格式

json

```
{
  "question": "你的问题"
}
```



## 性能参考

- **平均延迟**：< 200 ms（不含 LLM 流式输出）
- **并发能力**：≥ 100 req/s（测试工具 Locust）
- **检索方式**：Chroma HNSW 索引，近似最近邻搜索

## 扩展建议

- **本地化 Embedding**：替换为 `sentence-transformers/clip-ViT-B-32`，无需 API 调用
- **增强工具链**：添加联网搜索、SQL 查询、企业内部 API 等工具
- **大规模向量库**：改用 Qdrant、Weaviate 或 Milvus

## 项目结构

text

```
multimodal_kb_agent/
├── README.md
├── requirements.txt
├── .env.example
├── docker-compose.yml
├── Dockerfile
├── app/
│   ├── __init__.py
│   ├── main.py              # FastAPI 入口
│   ├── agent.py             # LangChain Agent 定义
│   ├── tools.py             # 自定义检索工具
│   ├── vector_store.py      # Chroma 管理
│   ├── embeddings.py        # 多模态嵌入封装
│   └── models.py            # Pydantic 模型
├── scripts/
│   ├── ingest_text.py       # 文本批量导入
│   └── ingest_images.py     # 图片批量导入
└── tests/
    └── test_api.py
```