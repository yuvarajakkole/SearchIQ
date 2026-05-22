from openai import OpenAI
from app.core.config import settings
import json

client = OpenAI(api_key=settings.openai_api_key)

RERANK_PROMPT = """You are a search relevance expert. Given a query and a list of candidate documents, 
score each document's relevance to the query from 0.0 to 1.0.
Return ONLY a JSON array of scores in the same order as the documents.
Example: [0.95, 0.43, 0.12]

Query: {query}

Documents:
{docs}

Scores:"""

def rerank(query: str, candidates: list[dict], top_n: int = 10) -> list[dict]:
    if not candidates:
        return []
    docs_text = "\n".join(
        f"{i+1}. {c['text'][:300]}" for i, c in enumerate(candidates)
    )
    try:
        response = client.chat.completions.create(
            model=settings.rerank_model,
            messages=[
                {"role": "user", "content": RERANK_PROMPT.format(query=query, docs=docs_text)}
            ],
            temperature=0,
            max_tokens=512,
        )
        scores = json.loads(response.choices[0].message.content.strip())
        for i, candidate in enumerate(candidates):
            candidate["rerank_score"] = scores[i] if i < len(scores) else 0.0
        reranked = sorted(candidates, key=lambda x: x.get("rerank_score", 0), reverse=True)
        return reranked[:top_n]
    except Exception:
        return candidates[:top_n]
