# Medical Document Search System

A hybrid search system for medical documents using Vespa, combining BM25 keyword matching with semantic search for Swedish, Danish, Norwegian, and English medical records.

## Overview

This system processes medical documents (insurance claims, medical journals, disability records) and provides:
- **Hybrid Search**: Combines BM25 (keyword) + semantic (meaning-based) search
- **Multilingual Support**: Works with Swedish, Danish, Norwegian, and English
- **RAG-Ready**: Provides context for LLM summarization
- **FastAPI Backend**: Production-ready API with CORS support
- **Document Classification**: Filters by document type (e.g., Sahlgrenska records, disability claims)

## Architecture

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────┐
│  Medical PDFs   │────▶│  OCR + CLF   │────▶│   Vespa DB  │
└─────────────────┘     └──────────────┘     └─────────────┘
                                                     │
                                                     ▼
┌─────────────────┐     ┌──────────────┐     ┌─────────────┐
│   React UI      │────▶│  FastAPI     │────▶│  Hybrid     │
│                 │◀────│  /api/search │◀────│  Search     │
└─────────────────┘     └──────────────┘     └─────────────┘
                                                     │
                                                     ▼
                                              ┌─────────────┐
                                              │ SentenceTr. │
                                              │   Encoder   │
                                              └─────────────┘
```

## Prerequisites

- **Docker**: For running Vespa
- **Python**: 3.10 or higher
- **CUDA-capable GPU**: Recommended for embedding generation
- **8GB+ RAM**: For Vespa container

## Installation

### 1. Clone and Setup

```bash
git clone <your-repo>
cd medical-search
```

### 2. Install Dependencies

Using `uv` (recommended):
```bash
uv pip install -e .
```

Or using pip:
```bash
pip install pyvespa sentence-transformers tqdm fastapi uvicorn
```

### 3. Prepare Your Data

Organize your medical documents in folders:
```
DATA/
├── disability_data_with_clf/
│   ├── document1.json
│   └── document2.json
├── ocr_data_all_customers_with_clf/
│   └── ...
└── protector_ocr_with_classifier/
    └── ...
```

Each JSON file should contain:
```json
[
  {
    "filename": "patient_record_001.pdf",
    "Type": 10,
    "ocr_text": "Patient har diabetes typ 2..."
  }
]
```

## Running the System

### Step 1: Start Vespa and Index Documents

```bash
python feed.py
```

This will:
1. Start Vespa Docker container (8GB memory)
2. Deploy the search schema
3. Process all JSON files from your data folders
4. Generate embeddings using `paraphrase-multilingual-MiniLM-L12-v2`
5. Index documents into Vespa

**Expected output:**
```
Starting Vespa...
Deploying application package...

Processing 1523 files from disability_data_with_clf
100%|████████████| 1523/1523 [05:32<00:00, 4.58it/s]

✅ Done! Success: 45,234, Errors: 0
Vespa running at http://localhost:8080
```

**Note**: First run downloads the embedding model (~500MB). Keep the process running or Vespa will stop.

### Step 2: Test Search Functionality

```bash
python search.py
```

This runs example searches:
- "diabetes patient läkemedel" (multilingual search)
- "Sahlgrenska patient" with type filter

**Expected output:**
```
🔍 Search: diabetes patient medication
================================================================================
Found 10 results

1. patient_diabetes_record.pdf
   Type: 10 | Score: 0.892
   Patienten har diabetes typ 2 sedan 2018. Behandlas med Metformin 1000mg...

2. medication_history.pdf
   Type: 15 | Score: 0.845
   ...
```

### Step 3: Start the FastAPI Server

```bash
python api.py
```

Or with uvicorn:
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

**API is now available at:** `http://localhost:8000`

### Step 4: Test API Endpoints

#### Health Check
```bash
curl http://localhost:8000/api/health
```

#### Search Documents
```bash
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{
    "query": "diabetes patient medication",
    "limit": 10,
    "type_filter": null
  }'
```

#### RAG Context (for LLM)
```bash
curl -X POST http://localhost:8000/api/rag \
  -H "Content-Type: application/json" \
  -d '{
    "query": "patient with hypertension and diabetes",
    "limit": 20
  }'
```

Response:
```json
{
  "context": "[Source: patient_001.pdf]\nPatient history shows...\n\n---\n\n[Source: record_002.pdf]\n...",
  "sources": [...],
  "count": 20
}
```

### Step 5: Use RAG for Summarization

```python
from search import hybrid_search

# Get relevant context
query = "patienten med diabetes och högt blodtryck"
contexts = hybrid_search(query, limit=20)

# Prepare for LLM
combined_text = "\n\n---\n\n".join([
    f"[Source: {ctx['filename']}]\n{ctx['text'][:1000]}"
    for ctx in contexts[:10]
])

# Send to your LLM (Qwen, GPT, Claude, etc.)
print("CONTEXT FOR LLM:")
print(combined_text)
```

## API Reference

### POST `/api/search`
Hybrid search for documents.

**Request:**
```json
{
  "query": "diabetes patient",
  "limit": 10,
  "type_filter": null  // Optional: filter by document type
}
```

**Response:**
```json
{
  "results": [
    {
      "text": "Cleaned document text...",
      "filename": "patient_001.pdf",
      "type": 10,
      "score": 0.892,
      "id": "12345"
    }
  ],
  "count": 10
}
```

### POST `/api/rag`
Get combined context for RAG/LLM summarization.

**Request:**
```json
{
  "query": "patient medical history",
  "limit": 20,
  "type_filter": 10  // Optional
}
```

**Response:**
```json
{
  "context": "Combined text from top 10 results...",
  "sources": [...],
  "count": 20
}
```

## Document Types

Common type filters:
- `10`: Sahlgrenska hospital records
- `15`: Disability insurance claims
- `20`: Protector insurance documents
- `null`: No filter (search all types)

## Project Structure

```
medical-search/
├── schema.py          # Vespa schema definition
├── feed.py            # Index documents into Vespa
├── search.py          # Hybrid search logic
├── api.py             # FastAPI server
├── pyproject.toml     # Dependencies
├── DATA/              # Your medical documents
└── README.md
```

## Configuration

### Memory Settings
Edit `feed.py` to adjust Vespa memory:
```python
vespa = VespaDocker(container_memory=8 * (1024**3))  # 8GB
```

### Embedding Model
Change model in `search.py` and `feed.py`:
```python
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cuda")
```

Alternatives:
- `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (larger, better quality)
- `intfloat/multilingual-e5-small` (smaller, faster)

### Search Limits
Maximum 1000 results per query (configurable in `api.py`):
```python
limit = min(request.limit, 1000)
```

## Troubleshooting

### Vespa won't start
```bash
# Check if port 8080 is in use
docker ps

# Stop existing Vespa containers
docker stop medicalsearch
docker rm medicalsearch
```

### Out of memory errors
Reduce batch size or worker count in `feed.py`:
```python
max_workers=4,  # Reduce from 8
max_connections=4,
```

### Embedding model fails
Check GPU availability:
```python
import torch
print(torch.cuda.is_available())  # Should be True
```

Fall back to CPU:
```python
model = SentenceTransformer("...", device="cpu")
```

### Search returns no results
Check if documents were indexed:
```bash
curl http://localhost:8080/document/v1/medicalsearch/doc/docid/0
```

## Performance

- **Indexing**: ~5-10 docs/sec (GPU) or ~1-2 docs/sec (CPU)
- **Search**: <100ms for typical queries
- **Embedding**: 384 dimensions, ~1.5KB per document

## Next Steps

1. **Add authentication** to FastAPI
2. **Implement caching** for frequent queries
3. **Build React frontend** for search UI
4. **Add query logging** and analytics
5. **Fine-tune embeddings** on medical domain data
6. **Deploy to production** (Docker Compose, K8s)

## License

dont care

