from fastapi import FastAPI, HTTPException
from app.agent import create_agent
from app.models import QueryRequest, QueryResponse
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Multimodal KB Agent", description="High-frequency LangChain Agent")

# 单例 Agent（复用 pool）
agent_executor = create_agent()

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    start = time.perf_counter()
    try:
        result = agent_executor.invoke({"input": req.question})
        answer = result["output"]
    except Exception as e:
        logger.error(f"Agent error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    latency_ms = (time.perf_counter() - start) * 1000
    logger.info(f"Request processed in {latency_ms:.2f} ms | question: {req.question[:50]}")
    return QueryResponse(answer=answer, latency_ms=latency_ms)

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)