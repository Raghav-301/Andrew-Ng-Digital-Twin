import os
import sys
import json
import urllib.request
import torch
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from transformers import AutoTokenizer, AutoModel

if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

load_dotenv('frontend/.env.local', override=True)
gemini_key = os.getenv("GEMINI_API_KEY")
groq_key = os.getenv("GROQ_API_KEY")
qdrant_url = os.getenv("QDRANT_URL")
qdrant_key = os.getenv("QDRANT_API_KEY")

COLLECTION_NAME = "research_papers_multimodal"
client = QdrantClient(url=qdrant_url, api_key=qdrant_key)

# Manifest lookup
manifest_path = "data/document_metadata_manifest.json"
manifest = {}
if os.path.exists(manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

user_query = "How do gradient descent, backpropagation, and the Adam optimizer work together to train a deep neural network, and why is each one necessary?"

# Pre-computed rewritten query envelope (from Section 2.2 rewriter)
canonical_query = "Explain the roles and synergy of gradient descent, backpropagation, and the Adam optimizer in training deep neural networks and why each component is necessary"
expanded_queries = [
    "How does backpropagation compute gradients and how does gradient descent use them to update network weights?",
    "What are the limitations of standard gradient descent that the Adam optimizer addresses during deep learning training?",
    "Why are backpropagation, gradient descent, and adaptive optimizers like Adam all essential for successful deep neural network optimization?"
]
keywords = [
    "gradient descent",
    "backpropagation",
    "Adam optimizer",
    "neural network training",
    "weights update",
    "optimization"
]

print("=" * 80)
print("  RETRIEVING TOP 10 CHUNKS FOR LLM RELEVANCE EVALUATION")
print("=" * 80)

# 1. BGE Embedding
print("[1/4] Vectorizing 3 expanded queries with BGE-base-en-v1.5...")
model_name = "BAAI/bge-base-en-v1.5"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

vectors = []
for q in expanded_queries:
    prompt = f"Represent this sentence for searching relevant passages: {q}"
    inputs = tokenizer(prompt, padding=True, truncation=True, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
        token_embeddings = outputs.last_hidden_state
        input_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
        sum_embeddings = torch.sum(token_embeddings * input_mask, 1)
        sum_mask = torch.clamp(input_mask.sum(1), min=1e-9)
        mean_pooled = sum_embeddings / sum_mask
        normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
        vectors.append(normalized[0].tolist())

# 2. Route A: Multi-Query Dense Retrieval
print("[2/4] Executing Route A: Multi-Query Dense Search & Recurrence Voting...")
query_results = []
for i, vec in enumerate(vectors, 1):
    res = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec,
        limit=30,
        with_payload=True
    )
    query_results.append(res.points)

recurrence_map = {}
for q_idx, points in enumerate(query_results):
    for pt in points:
        if pt.id not in recurrence_map:
            recurrence_map[pt.id] = {
                "count": 1,
                "total_score": pt.score,
                "max_score": pt.score,
                "point": pt,
                "queries_matched": [q_idx + 1]
            }
        else:
            recurrence_map[pt.id]["count"] += 1
            recurrence_map[pt.id]["total_score"] += pt.score
            recurrence_map[pt.id]["max_score"] = max(recurrence_map[pt.id]["max_score"], pt.score)
            recurrence_map[pt.id]["queries_matched"].append(q_idx + 1)

sorted_dense = sorted(
    recurrence_map.values(),
    key=lambda x: (x["count"], x["total_score"] / x["count"]),
    reverse=True
)

dense_candidates = {}
for rank, item in enumerate(sorted_dense[:30], 1):
    dense_candidates[item["point"].id] = {
        "score": item["total_score"] / item["count"],
        "max_score": item["max_score"],
        "recurrence": item["count"],
        "queries_matched": item["queries_matched"],
        "payload": item["point"].payload,
        "rank": rank
    }

# 3. Route B: BM25 Lexical Keyword Search
print("[3/4] Executing Route B: BM25 Lexical Keyword Search...")
kw_candidates = {}
try:
    should_clauses = [{"key": "content", "match": {"text": kw}} for kw in keywords]
    kw_res, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter={"should": should_clauses},
        limit=30,
        with_payload=True
    )
    for rank, pt in enumerate(kw_res, 1):
        kw_candidates[pt.id] = {
            "score": 1.0,
            "payload": pt.payload,
            "rank": rank
        }
except Exception as e:
    print(f"BM25 Error: {e}")

# 4. Weighted RRF Fusion (0.7 / 0.3, k=60)
print("[4/4] Executing Weighted RRF Fusion (k=60) -> Selecting Top 10 Chunks...")
k = 60
all_ids = set(dense_candidates.keys()).union(set(kw_candidates.keys()))
fused = []

for cid in all_ids:
    dense = dense_candidates.get(cid)
    kw = kw_candidates.get(cid)
    r_dense = 0.7 / (k + dense["rank"]) if dense else 0.0
    r_kw = 0.3 / (k + kw["rank"]) if kw else 0.0
    fused.append({
        "id": cid,
        "rrf_score": r_dense + r_kw,
        "cosine_score": dense["score"] if dense else 0.0,
        "recurrence": dense["recurrence"] if dense else 0,
        "in_bm25": kw is not None,
        "payload": dense["payload"] if dense else kw["payload"]
    })

fused.sort(key=lambda x: x["rrf_score"], reverse=True)
top_10 = fused[:10]
print(f"  [OK] Successfully retrieved Top {len(top_10)} Grounded Chunks.")

# 5. Fetch all chunks for the top documents to attach (+1 / -1) Small-to-Big context
unique_docs = list(set([c["payload"].get("doc_name") for c in top_10 if c["payload"].get("doc_name")]))
doc_chunks_cache = {}
for d in unique_docs:
    pts, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter={"must": [{"key": "doc_name", "match": {"value": d}}]},
        limit=100,
        with_payload=True
    )
    doc_chunks_cache[d] = pts

chunks_with_context = []
for rank, c in enumerate(top_10, 1):
    doc_name = c["payload"].get("doc_name", "Unknown Document")
    base_key = doc_name.replace(".pdf", "").replace("_", "").lower()
    meta = manifest.get(base_key, {})
    
    all_d_chunks = doc_chunks_cache.get(doc_name, [])
    # Find match in document chunk list
    match_idx = -1
    for idx, dpt in enumerate(all_d_chunks):
        if dpt.id == c["id"]:
            match_idx = idx
            break
            
    prev_c = all_d_chunks[match_idx - 1] if match_idx > 0 else None
    next_c = all_d_chunks[match_idx + 1] if match_idx >= 0 and match_idx < len(all_d_chunks) - 1 else None
    
    chunks_with_context.append({
        "rank": rank,
        "doc_name": doc_name,
        "title": meta.get("title", doc_name.replace(".pdf", "").replace("_", " ")),
        "year": meta.get("year", "N/A"),
        "url": meta.get("url", "https://scholar.google.com/citations?user=mG4imMEAAAAJ"),
        "heading": c["payload"].get("heading", "N/A"),
        "page": c["payload"].get("page_number", "N/A"),
        "rrf_score": c["rrf_score"],
        "cosine_score": c["cosine_score"],
        "recurrence": c["recurrence"],
        "in_bm25": c["in_bm25"],
        "content": c["payload"].get("content", ""),
        "prev_content": prev_c.payload.get("content", "") if prev_c else None,
        "next_content": next_c.payload.get("content", "") if next_c else None,
    })

# 6. LLM Evaluation
print("\n" + "=" * 80)
print("  RUNNING LLM EVALUATION ON ALL 10 CHUNKS")
print("=" * 80)

eval_input = f"""You are a Principal AI Retrieval Evaluator. Evaluate the quality and relevance of the following 10 retrieved chunks for this user question:
USER QUESTION: "{user_query}"

For each of the 10 chunks, provide:
1. Relevance Score (0-10)
2. Classification: [HIGHLY RELEVANT | PARTIALLY RELEVANT | MARGINAL / PERIPHERAL | OFF-TOPIC]
3. Core Technical Value: What factual concept does this chunk ground regarding gradient descent, backpropagation, or the Adam optimizer?
4. Small-to-Big Window Contribution (+1 / -1 chunks): Does the expanded context provide the missing math, algorithmic pseudocode, or definitions?
5. Grounding Quality: How should the final response use or omit this chunk?

Finally, provide an Executive Synthesis:
- Summary of coverage across the 3 pillars (Gradient Descent, Backpropagation, Adam Optimizer).
- Identification of any knowledge gaps in Andrew Ng's retrieved corpus.
"""

for item in chunks_with_context:
    prev_snippet = item['prev_content'][:200] if item['prev_content'] else "(None)"
    next_snippet = item['next_content'][:200] if item['next_content'] else "(None)"
    eval_input += f"""
--------------------------------------------------------------------------------
CHUNK #{item['rank']}:
Document: {item['doc_name']} ({item['year']})
Title: "{item['title']}"
Heading: [{item['heading']}] (Page {item['page']})
RRF Score: {item['rrf_score']:.5f} | Cosine: {item['cosine_score']:.4f} | Recurrence: {item['recurrence']}/3 | BM25: {item['in_bm25']}

[PREVIOUS CHUNK (-1)]:
{prev_snippet}...

[MAIN CHUNK]:
{item['content'][:600]}...

[NEXT CHUNK (+1)]:
{next_snippet}...
"""

def call_gemini(prompt):
    if gemini_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent?key={gemini_key}"
            payload = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
            req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            print("[Notice] Gemini call failed, falling back to Groq:", e)
            
    if groq_key:
        url = "https://api.groq.com/openai/v1/chat/completions"
        payload = json.dumps({
            "model": "qwen/qwen3.8-27b",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2
        }).encode("utf-8")
        req = urllib.request.Request(url, data=payload, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {groq_key}",
            "User-Agent": "Mozilla/5.0"
        })
        with urllib.request.urlopen(req, timeout=25) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
            
    return "Error: No API key available"

eval_report = call_gemini(eval_input)

# Save report and dump output
output_data = {
    "query": user_query,
    "top_10_chunks": chunks_with_context,
    "evaluation_report": eval_report
}

with open("data/top10_retrieval_evaluation.json", "w", encoding="utf-8") as f:
    json.dump(output_data, f, indent=2, ensure_ascii=False)

print("\nEvaluation successfully generated and saved to data/top10_retrieval_evaluation.json")
print("\n" + eval_report)

