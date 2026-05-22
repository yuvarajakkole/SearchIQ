from fastapi import APIRouter
from pydantic import BaseModel
from app.services import faiss_store, reranker

router = APIRouter()

class SearchRequest(BaseModel):
    query: str
    top_k: int = 10
    candidate_k: int = 50
    rerank: bool = True

@router.post("/search")
async def search(request: SearchRequest):
    candidates = faiss_store.search(request.query, top_k=request.candidate_k)
    if request.rerank and candidates:
        results = reranker.rerank(request.query, candidates, top_n=request.top_k)
    else:
        results = candidates[:request.top_k]
    return {"query": request.query, "results": results, "total": len(results)}
