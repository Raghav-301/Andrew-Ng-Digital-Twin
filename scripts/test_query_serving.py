import json
import urllib.request
import urllib.error
import sys
import torch
from transformers import AutoTokenizer, AutoModel

def test_query():
    query = "Tell me about the recent letter"
    print(f"=== TESTING QUERY: '{query}' ===\n")
    
    # 1. Generate BGE embedding for the query with true mean pooling
    print("Vectorizing query with BGE (mean pooling + L2 normalization)...")
    model_name = "BAAI/bge-base-en-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    
    # Following Section 4.1 BGE instruction prefix
    prompt = f"Represent this sentence for searching relevant passages: {query}"
    inputs = tokenizer(prompt, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        # Exact Mean Pooling with attention mask
        token_embeddings = outputs.last_hidden_state
        input_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask, 1)
        sum_mask = torch.clamp(input_mask.sum(1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        embeddings = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
        query_vector = embeddings[0].tolist()
        
    print(f"Generated 768-dim vector (sample: {query_vector[:4]}...)")
    
    # 2. Call /api/search
    print("\nCalling POST http://localhost:3000/api/search...")
    search_payload = {
        "query": query,
        "vectors": [query_vector],
        "keywords": ["recent", "letter", "Batch", "AI"],
        "metadata_filter": {
            "doc_type": "editorial_letter"
        },
        "limit": 10
    }
    
    req = urllib.request.Request(
        "http://localhost:3000/api/search",
        data=json.dumps(search_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    
    try:
        with urllib.request.urlopen(req) as resp:
            search_res = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as e:
        print(f"\n[Notice] Cannot connect to http://localhost:3000/api/search: {e}")
        print("  To test the serving API live, start the Next.js server first:")
        print("  cd frontend && npm run dev")
        return
        
    chunks = search_res.get("chunks", [])
    max_score = search_res.get("max_score", 0)
    insufficient = search_res.get("insufficient_grounding", False)
    
    print(f"Search Results: {len(chunks)} chunks retrieved (Max Score: {max_score:.4f}, Insufficient Grounding: {insufficient})")
    for idx, c in enumerate(chunks, 1):
        print(f"  [{idx}] Title: {c.get('title')}")
        print(f"      Doc: {c.get('doc_name')}")
        print(f"      URL: {c.get('source_url')}")
        print(f"      Content: {c.get('content', '')[:120]}...\n")
        
    # 3. Call /api/chat with the retrieved chunks
    print("\nCalling POST http://localhost:3000/api/chat with streaming response...")
    chat_payload = {
        "query": query,
        "retrievedChunks": chunks,
        "history": [],
        "mode": "text"
    }
    
    chat_req = urllib.request.Request(
        "http://localhost:3000/api/chat",
        data=json.dumps(chat_payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    
    try:
        with urllib.request.urlopen(chat_req) as resp:
            response_text = resp.read().decode("utf-8")
    except urllib.error.URLError as e:
        print(f"[Notice] Cannot connect to http://localhost:3000/api/chat: {e}")
        return
        
    print("\n" + "="*40 + " ANDREW NG TWIN RESPONSE " + "="*40)
    print(response_text)
    print("="*105)

if __name__ == "__main__":
    test_query()

