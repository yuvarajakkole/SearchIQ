from fastapi import APIRouter
from pydantic import BaseModel
from typing import List, Optional
from app.services import faiss_store

router = APIRouter()

class IndexRequest(BaseModel):
    documents: List[str]
    metadatas: Optional[List[dict]] = None

@router.post("/index")
async def index_documents(request: IndexRequest):
    count = faiss_store.add_documents(request.documents, request.metadatas)
    return {"indexed": count, "status": "success"}

@router.get("/stats")
async def stats():
    return faiss_store.get_stats()
