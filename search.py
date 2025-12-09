import subprocess
import json
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cuda")

def hybrid_search(query_text, limit=10, type_filter=None):
    """
    Hybrid search: Combines keyword matching (BM25) + semantic understanding
    
    Args:
        query_text: Your search query (Swedish or English)
        limit: Number of results to return
        type_filter: Optional - filter by document type (e.g., 10)
    
    Returns:
        List of matching documents with text, filename, type, and score
    """
    
    # BM25 search - keyword matching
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
    
    # Semantic search - meaning-based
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
    
    # Merge results (BM25 first, then semantic for broader coverage)
    seen = set()
    combined = []
    
    for hit in bm25_results:
        doc_id = hit['fields']['id']
        if doc_id not in seen:
            seen.add(doc_id)
            combined.append({
                'text': hit['fields']['ocr_text'],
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
                'text': hit['fields']['ocr_text'],
                'filename': hit['fields']['filename'],
                'type': hit['fields']['type'],
                'score': hit['relevance'],
                'id': doc_id
            })
    
    return combined[:limit]


if __name__ == "__main__":
    # Example searches
    
    print("\n🔍 Search: diabetes patient medication")
    print("="*80)
    results = hybrid_search("diabetes patient läkemedel", limit=10)
    print(f"Found {len(results)} results\n")
    
    for i, doc in enumerate(results, 1):
        print(f"{i}. {doc['filename'][:70]}")
        print(f"   Type: {doc['type']} | Score: {doc['score']:.3f}")
        print(f"   {doc['text'][:200]}...")
        print()
    
    print("\n🔍 Search with type filter: Sahlgrenska records (type=10)")
    print("="*80)
    results = hybrid_search("Sahlgrenska patient", limit=5, type_filter=10)
    print(f"Found {len(results)} results\n")
    
    for i, doc in enumerate(results, 1):
        print(f"{i}. Type {doc['type']}: {doc['filename'][:70]}")
        print(f"   {doc['text'][:200]}...")
        print()