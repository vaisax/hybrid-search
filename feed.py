import json
from pathlib import Path
from vespa.deployment import VespaDocker
from vespa.io import VespaResponse
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
from schema import package

# Load embedding model
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2", device="cuda")

# Your data folders
folders = [
    "/home/administrator/Desktop/hybrid-search/DATA/disability_data_with_clf",
    "/home/administrator/Desktop/hybrid-search/DATA/ocr_data_all_customers_with_clf",
    "/home/administrator/Desktop/hybrid-search/DATA/protector_ocr_with_classifier",
]


def load_data(folders, limit=None):
    """Load and process JSON files"""
    doc_id = 0
    
    for folder in folders:
        json_files = list(Path(folder).glob("*.json"))
        if limit:
            json_files = json_files[:limit]
        
        print(f"\nProcessing {len(json_files)} files from {Path(folder).name}")
        
        for json_file in tqdm(json_files):
            try:
                with open(json_file) as f:
                    pages = json.load(f)
                
                for page in pages:
                    text = page.get("ocr_text", "").strip()
                    if not text:
                        continue
                    
                    embedding = model.encode(text, convert_to_numpy=True).tolist()
                    
                    yield {
                        "id": str(doc_id),
                        "fields": {
                            "id": str(doc_id),
                            "filename": page.get("filename", ""),
                            "type": page.get("Type", page.get("type", -1)),
                            "ocr_text": text,
                            "embedding": embedding,
                        }
                    }
                    doc_id += 1
            except Exception as e:
                print(f"Error: {json_file.name}: {e}")

if __name__ == "__main__":
    print("Starting Vespa...")
    vespa = VespaDocker(container_memory=8 * (1024**3))
    app = vespa.deploy(application_package=package)
    
    print("\nFeeding documents...")
    
    # Use a dict to track counts
    counts = {"success": 0, "error": 0}
    errors = []
    
    def callback(response: VespaResponse, id: str):
        if response.is_successful():
            counts["success"] += 1
        else:
            counts["error"] += 1
            error_msg = response.get_json()
            errors.append((id, error_msg))
            if len(errors) <= 5:  # Print first 5 errors
                print(f"\nError feeding doc {id}:")
                print(f"  {error_msg}")
    
    # REMOVED LIMIT - Process ALL files
    app.feed_iterable(
        load_data(folders),  # No limit parameter
        schema="doc",
        callback=callback,
        max_workers=8,  # Increased workers for faster processing
        max_connections=8,
    )
    
    print(f"\n✅ Done! Success: {counts['success']}, Errors: {counts['error']}")
    
    if errors:
        print(f"\nShowing first error details:")
        print(errors[0])
    
    print("Vespa running at http://localhost:8080")