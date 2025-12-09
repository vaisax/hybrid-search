from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import subprocess
import json
from sentence_transformers import SentenceTransformer
import re

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cuda")

def clean_markdown(text):
    """Remove markdown/HTML tags from text"""
    text = re.sub(r'<[^>]+>', '', text)
    text = re.sub(r'\|', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'&[a-z]+;', '', text)
    return text.strip()

def hybrid_search(query_text, limit=10, type_filter=None):
    """Hybrid search combining BM25 + semantic"""
    
    # BM25 search
    words = query_text.split()
    contains_parts = [f'ocr_text contains "{word}"' for word in words]
    where_clause = " or ".join(contains_parts)
    
    if type_filter is not None:
        where_clause = f'({where_clause}) and type={type_filter}'
    
    query_json_bm25 = {
        "yql": f"select * from doc where {where_clause}",
        "ranking": "bm25",
        "hits": limit
    }
    
    cmd_bm25 = [
        "docker", "exec", "medicalsearch",
        "curl", "-s", "-X", "POST",
        "http://localhost:8080/search/",
        "-H", "Content-Type: application/json",
        "-d", json.dumps(query_json_bm25)
    ]
    
    result_bm25 = subprocess.run(cmd_bm25, capture_output=True, text=True)
    bm25_results = json.loads(result_bm25.stdout)['root'].get('children', [])
    
    # Semantic search
    embedding = model.encode(query_text, convert_to_numpy=True).tolist()
    
    where_semantic = "true"
    if type_filter is not None:
        where_semantic = f"type={type_filter}"
    
    query_json_semantic = {
        "yql": f"select * from doc where {where_semantic} and ({{{{'targetHits': {limit}}}}}nearestNeighbor(embedding, q))",
        "ranking": "semantic",
        "hits": limit,
        "input.query(q)": json.dumps({"values": embedding})
    }
    
    cmd_semantic = [
        "docker", "exec", "medicalsearch",
        "curl", "-s", "-X", "POST",
        "http://localhost:8080/search/",
        "-H", "Content-Type: application/json",
        "-d", json.dumps(query_json_semantic)
    ]
    
    result_semantic = subprocess.run(cmd_semantic, capture_output=True, text=True)
    semantic_results = json.loads(result_semantic.stdout)['root'].get('children', [])
    
    # Merge results
    seen = set()
    combined = []
    
    for hit in bm25_results:
        doc_id = hit['fields']['id']
        if doc_id not in seen:
            seen.add(doc_id)
            combined.append({
                'text': clean_markdown(hit['fields']['ocr_text']),
                'filename': hit['fields']['filename'],
                'type': hit['fields']['type'],
                'score': hit['relevance'],
                'id': doc_id
            })
    
    for hit in semantic_results:
        doc_id = hit['fields']['id']
        if doc_id not in seen:
            seen.add(doc_id)
            combined.append({
                'text': clean_markdown(hit['fields']['ocr_text']),
                'filename': hit['fields']['filename'],
                'type': hit['fields']['type'],
                'score': hit['relevance'],
                'id': doc_id
            })
    
    return combined[:limit]

class SearchRequest(BaseModel):
    query: str
    limit: int = 10
    type_filter: int = None

@app.post("/api/search")
async def search(request: SearchRequest):
    """Hybrid search endpoint"""
    # Allow up to 1000 results
    limit = min(request.limit, 1000)
    results = hybrid_search(request.query, limit, request.type_filter)
    return {"results": results, "count": len(results)}

@app.post("/api/rag")
async def rag_search(request: SearchRequest):
    """RAG search - returns combined context for LLM"""
    results = hybrid_search(request.query, limit=20, type_filter=request.type_filter)
    
    context = "\n\n---\n\n".join([
        f"[Source: {r['filename']}]\n{r['text'][:800]}"
        for r in results[:10]
    ])
    
    return {
        "context": context,
        "sources": results[:10],
        "count": len(results)
    }

@app.get("/api/health")
async def health():
    return {"status": "ok"}