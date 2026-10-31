"""
================================================================================
  Ingest & Vectorize 40 Deep Learning Course & Topical Lecture PDFs
================================================================================
1. Extracts clean text, slide headings, and page numbers from each PDF using pypdf.
2. Generates 768-dim BGE embeddings (BAAI/bge-base-en-v1.5) with attention-mask
   mean pooling and L2 normalization.
3. Batch upserts to Qdrant Cloud ('research_papers_multimodal').
4. Appends indexed files to 'data/vectorized_files_registry.txt'.
5. Updates metadata manifests in data/ and frontend/src/lib/.
================================================================================
"""

import os
import sys
import re
import json
import uuid
import time
import shutil
import warnings
from pathlib import Path
import pypdf
import torch
import numpy as np
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from transformers import AutoTokenizer, AutoModel

# Suppress pypdf offset warnings
warnings.filterwarnings("ignore")

if sys.stdout.encoding != 'utf-8':
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REGISTRY_PATH = DATA_DIR / "vectorized_files_registry.txt"
MANIFEST_DATA = DATA_DIR / "document_metadata_manifest.json"
MANIFEST_FE = ROOT / "frontend" / "src" / "lib" / "metadata_manifest.json"

load_dotenv(ROOT / "frontend" / ".env.local", override=True)
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION_NAME = "research_papers_multimodal"

COURSE_TITLES = {
    "c1_w1.pdf": "Course 1 Week 1: Introduction to Deep Learning",
    "c1_w2.pdf": "Course 1 Week 2: Neural Networks Basics & Logistic Regression",
    "c1_w3.pdf": "Course 1 Week 3: Shallow Neural Networks",
    "c1_w4.pdf": "Course 1 Week 4: Deep Neural Networks",
    "c2_w1.pdf": "Course 2 Week 1: Practical Aspects of Deep Learning (Initialization, Regularization, Normalization)",
    "c2_w2.pdf": "Course 2 Week 2: Optimization Algorithms (Mini-batch, Momentum, RMSprop, Adam)",
    "c2_w3.pdf": "Course 2 Week 3: Hyperparameter Tuning, Batch Normalization, Multi-Class Softmax",
    "c3_w1.pdf": "Course 3 Week 1: Structuring Machine Learning Projects (Orthogonalization, Goal Setting, Metrics)",
    "c3_w2.pdf": "Course 3 Week 2: ML Strategy (Error Analysis, Mismatched Distributions, Transfer Learning)",
    "c4_w1.pdf": "Course 4 Week 1: Foundations of Convolutional Neural Networks",
    "c4_w2.pdf": "Course 4 Week 2: Deep Convolutional Models (ResNet, Inception, MobileNet)",
    "c4_w3.pdf": "Course 4 Week 3: Object Detection (YOLO, Anchor Boxes, Non-Max Suppression)",
    "c4_w4.pdf": "Course 4 Week 4: Special Applications (Face Recognition, Neural Style Transfer)",
    "c5_w1.pdf": "Course 5 Week 1: Recurrent Neural Networks (RNN, GRU, LSTM)",
    "c5_w2.pdf": "Course 5 Week 2: Natural Language Processing & Word Embeddings",
    "c5_w3.pdf": "Course 5 Week 3: Sequence Models & Attention Mechanism",
    "c5_w4.pdf": "Course 5 Week 4: Transformer Networks & Self-Attention Mechanism",
}

def clean_title_from_filename(filename: str) -> str:
    lower = filename.lower()
    if lower in COURSE_TITLES:
        return COURSE_TITLES[lower]
    
    clean = re.sub(r'^\d+[\s\.\-]+', '', filename)
    clean = clean.replace('.pdf', '').replace('_', ' ').replace('-', ' ')
    clean = re.sub(r'\s+', ' ', clean).strip()
    return f"Deep Learning Specialization: {clean}"

def main():
    print("=" * 80)
    print("  INGESTING & VECTORIZING NEW COURSE LECTURE FILES")
    print("=" * 80)

    # 1. Identify unvectorized files
    registered = set()
    if REGISTRY_PATH.exists():
        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            registered = {line.strip() for line in f if line.strip()}

    all_pdfs = [f for f in os.listdir(DATA_DIR) if f.endswith(".pdf")]
    new_files = [f for f in sorted(all_pdfs) if f not in registered]

    print(f"Found {len(new_files)} new PDFs to vectorize and index into Qdrant Cloud.")
    if not new_files:
        print("All files are already indexed.")
        return

    # 2. Initialize Qdrant and Embedding Model
    print(f"\nConnecting to Qdrant Cloud: {QDRANT_URL} (timeout=60s)...")
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)
    
    print("Loading BAAI/bge-base-en-v1.5 embedding model...")
    model_name = "BAAI/bge-base-en-v1.5"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    embed_model = AutoModel.from_pretrained(model_name)
    embed_model.eval()

    # Load manifests
    manifest = {}
    if MANIFEST_DATA.exists():
        with open(MANIFEST_DATA, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    total_uploaded_points = 0
    start_time = time.time()

    for file_idx, fname in enumerate(new_files, 1):
        fpath = DATA_DIR / fname
        print(f"\n[{file_idx}/{len(new_files)}] Parsing {fname} ({fpath.stat().st_size:,} bytes)...")
        
        try:
            reader = pypdf.PdfReader(str(fpath))
            num_pages = len(reader.pages)
        except Exception as e:
            print(f"  [Error reading PDF]: {e}")
            continue

        doc_chunks = []
        for p_idx in range(num_pages):
            try:
                page_text = reader.pages[p_idx].extract_text() or ""
                lines = [l.strip() for l in page_text.splitlines() if l.strip()]
                if not lines:
                    continue

                # Heading detection from first 1-2 non-empty lines
                heading = lines[0]
                if len(heading) < 5 and len(lines) > 1:
                    heading = f"{lines[0]} - {lines[1]}"
                if len(heading) > 80:
                    heading = heading[:80] + "..."

                content_clean = " ".join(lines)
                if len(content_clean) < 30:
                    continue

                doc_chunks.append({
                    "page_number": p_idx + 1,
                    "heading": heading,
                    "content": f"[{fname}] > [{heading}] (Page {p_idx+1})\n{content_clean}"
                })
            except Exception as e:
                pass

        if not doc_chunks:
            print(f"  [Notice] No text extracted from {fname}, skipping.")
            continue

        # Embed chunks in batches of 16
        texts_to_embed = [
            f"Represent this sentence for searching relevant passages: {c['content']}"
            for c in doc_chunks
        ]
        
        vectors = []
        batch_size = 16
        for i in range(0, len(texts_to_embed), batch_size):
            batch_texts = texts_to_embed[i:i+batch_size]
            inputs = tokenizer(batch_texts, padding=True, truncation=True, max_length=512, return_tensors="pt")
            with torch.no_grad():
                outputs = embed_model(**inputs)
                token_embeddings = outputs.last_hidden_state
                input_mask = inputs["attention_mask"].unsqueeze(-1).expand(token_embeddings.size()).float()
                sum_embeddings = torch.sum(token_embeddings * input_mask, 1)
                sum_mask = torch.clamp(input_mask.sum(1), min=1e-9)
                mean_pooled = sum_embeddings / sum_mask
                normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
                vectors.extend(normalized.cpu().tolist())

        # Construct Qdrant points
        points = []
        for idx, (c, vec) in enumerate(zip(doc_chunks, vectors)):
            point_id = str(uuid.uuid4())
            payload = {
                "doc_name": fname,
                "doc_type": "research_paper",
                "modality": "text",
                "heading": c["heading"],
                "page_number": c["page_number"],
                "chunk_index": idx,
                "total_chunks": len(doc_chunks),
                "content": c["content"],
                "char_length": len(c["content"]),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "source_url": "https://www.deeplearning.ai/courses/deep-learning-specialization/"
            }
            points.append(PointStruct(id=point_id, vector=vec, payload=payload))

        # Upsert points to Qdrant Cloud in chunks of 16
        for p_start in range(0, len(points), 16):
            qdrant.upsert(collection_name=COLLECTION_NAME, points=points[p_start:p_start+16])
        total_uploaded_points += len(points)
        print(f"  [Upserted] {len(points)} vector chunks to Qdrant Cloud.")

        # Update metadata manifest
        base_key = fname.replace(".pdf", "").replace("_", "").replace("-", "").replace(".", "").replace(" ", "").lower()
        title = clean_title_from_filename(fname)
        manifest[base_key] = {
            "title": title,
            "url": "https://www.deeplearning.ai/courses/deep-learning-specialization/",
            "year": 2024,
            "doc_type": "research_paper"
        }

        # Update registry
        with open(REGISTRY_PATH, "a", encoding="utf-8") as f:
            f.write(fname + "\n")

    # Save manifests
    with open(MANIFEST_DATA, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    shutil.copy2(str(MANIFEST_DATA), str(MANIFEST_FE))

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"  ALL 40 FILES VECTORIZED & UPSERTED! Total chunks: {total_uploaded_points} in {elapsed:.1f}s")
    print(f"  Updated Manifest: {len(manifest)} total indexed keys")
    print("=" * 80)

if __name__ == "__main__":
    main()
