# Citation & Production UI Payload Schema Specification

## 1. Overview & Objective
This specification defines the citation verification, metadata enrichment, and frontend data contract for the multimodal Retrieval-Augmented Generation (RAG) platform. 

While the core indexing pipeline in [Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md](file:///c:/Users/RAGHAV%20SINGLA/Desktop/RAG%20project/temporary/Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md) handles structural document layout analysis and 768-dimensional vector embeddings, this document specifies:
1. **Academic Citation Integrity**: Displaying clean publication titles and direct verified external URLs (arXiv, DBLP, DeepLearning.AI) instead of raw PDF filenames.
2. **Context Window Expansion**: Enabling small-to-big context expansion (`chunk_index` and `total_chunks`) so users can read surrounding paragraphs with a single click.
3. **Interactive Tabular Artifacts**: Storing structured JSON matrices (`table_json`) alongside Markdown tables so the web frontend can render sortable, interactive table widgets with CSV exports.
4. **Zero-GPU In-Place Cloud Migration**: Updating metadata across all existing 8,420 points on Qdrant Cloud using the `set_payload` API without re-computing embeddings or burning GPU quota.

---

## 2. Upstream Metadata Sources & Manifest Generation

To populate clean publication titles and canonical URLs without scraping or re-downloading PDFs, the pipeline leverages existing upstream metadata registries:

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               Upstream Metadata Sources                                │
│                                                                                        │
│   1. Academic Research Papers (263 Documents):                                         │
│      - Source: AndrewYNg.xml (Official DBLP bibliographic export)                      │
│      - Extracted Fields: <title>, <ee> (electronic edition URL), <year>, <doi>         │
│                                                                                        │
│   2. Andrew Ng Editorial Letters (361 Documents):                                      │
│      - Source: firecrawl_cache.json / ingest_andrew_letters.py                         │
│      - Extracted Fields: article title, canonical DeepLearning.AI web URL, issue date  │
└───────────────────────────────────────────┬────────────────────────────────────────────┘
                                            │ Compiled into unified lookup map
                                            ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│              Unified Metadata Manifest (data/document_metadata_manifest.json)          │
│                                                                                        │
│  "Make3D_Learning_3D_Scene_Structure_from_a_Single_Still_Image.pdf": {                 │
│      "title": "Make3D: Learning 3D Scene Structure from a Single Still Image",         │
│      "source_url": "https://doi.org/10.1109/TPAMI.2008.132",                          │
│      "doc_type": "research_paper",                                                     │
│      "year": 2009                                                                      │
│  },                                                                                    │
│  "Andrew_Ng_Letter_2024_03_A_Leadership_Framework_How_To_Manage_An_AI_Native...pdf": { │
│      "title": "A Leadership Framework: How to Manage an AI-Native Engineering Team",   │
│      "source_url": "https://www.deeplearning.ai/the-batch/issue-241/",                │
│      "doc_type": "editorial_letter",                                                   │
│      "year": 2024                                                                      │
│  }                                                                                     │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Enriched Universal Payload Schema

Each vector point in the `research_papers_multimodal` Qdrant collection stores the following payload schema:

| Payload Field | Type | Required | Description | Example |
| :--- | :--- | :---: | :--- | :--- |
| **`doc_name`** | String (Keyword) | Yes | Canonical filename of the PDF in the corpus. | `Make3D_Learning_3D_Scene_Structure...pdf` |
| **`title`** | String (Text) | Yes | Human-readable publication title for UI citation cards. | `Make3D: Learning 3D Scene Structure from a Single Still Image` |
| **`source_url`** | String (Keyword) | Yes | Direct external link to arXiv, DOI, DBLP, or DeepLearning.AI. | `https://doi.org/10.1109/TPAMI.2008.132` |
| **`doc_type`** | String (Keyword) | Yes | Document category: `research_paper` or `editorial_letter`. | `research_paper` |
| **`modality`** | String (Keyword) | Yes | Modality type: `text`, `table`, or `figure`. | `table` |
| **`heading`** | String | Yes | Section title, table caption, or figure caption. | `Table 2: Quantitative depth error comparisons` |
| **`page_number`** | Integer | Yes | 1-indexed document page where the element appeared. | `7` |
| **`chunk_index`** | Integer | Yes | 0-indexed sequential position of the chunk within the document. | `4` |
| **`total_chunks`** | Integer | Yes | Total chunks generated for the source document. | `18` |
| **`table_json`** | JSON String / Map | No | Structured tabular cell matrix *(populated for `table` modality only)*. | `{"headers": ["Method", "Error"], "rows": [["Ours", "0.214"]]}` |
| **`content`** | String | Yes | Embedded text representation (used by LLM for answer synthesis). | `[Make3D...] > [Table: Depth Error] \n | Method | Error | ...` |
| **`char_length`** | Integer | Yes | Character length of the embedded content block. | `482` |
| **`timestamp`** | String (ISO 8601) | Yes | Ingestion timestamp. | `2026-10-25T02:00:00Z` |

---

## 4. Field Implementation Details

### 4.1 Publication Title (`title`)
* **Purpose**: Avoids exposing raw filenames, CamelCase strings, or `.pdf` extensions to end users.
* **Extraction Logic**:
  1. Primary: Lookup `doc_name` in `document_metadata_manifest.json`.
  2. Fallback A: Extract Docling AST `H1` root element from document page 1.
  3. Fallback B: Strip `.pdf`, replace underscores with spaces, and apply Title Case.

### 4.2 Citation Link (`source_url`)
* **Purpose**: Provides 1-click external source verification.
* **Link Target Rules**:
  * **Research Papers**: Prioritizes open-access arXiv links (`https://arxiv.org/abs/...`). If published in a closed journal/conference, links to the official DOI resolver (`https://doi.org/...`) or DBLP publication record.
  * **Editorial Letters**: Links directly to the canonical issue on DeepLearning.AI (`https://www.deeplearning.ai/the-batch/...`).

### 4.3 Context Window Expansion (`chunk_index` & `total_chunks`)
* **Purpose**: Solves the "fragmented context" problem in RAG without storing bloated chunk sizes.
* **Architectural Decision (Zero Re-Vectorization Guarantee)**:
  > [!IMPORTANT]
  > **Query-Time Window Expansion vs. Index-Time Overlap**:
  > To preserve the existing 8,420 vectors on Qdrant Cloud without re-embedding, index-time chunk overlap is replaced by **Query-Time Context Window Expansion**:
  > When a chunk matches the user query (e.g., `chunk_index = 4`), the retrieval engine automatically pulls adjacent chunks (`chunk_index = 3` and `chunk_index = 5`) via Qdrant's sub-10ms metadata filter. The LLM receives the full unified surrounding window for response synthesis without any re-vectorization overhead.
* **Navigation Pattern (Small-to-Big Retrieval & LLM Context Assembly)**:
  ```python
  # Fast sub-10ms neighboring chunk fetch via Qdrant filter
  surrounding_chunks = qdrant_client.scroll(
      collection_name="research_papers_multimodal",
      scroll_filter=models.Filter(
          must=[
              models.FieldCondition(key="doc_name", match=models.MatchValue(value=active_doc_name)),
              models.FieldCondition(key="chunk_index", match=models.MatchAny(any=[current_index - 1, current_index + 1]))
          ]
      ),
      with_payload=True
  )
  ```

### 4.4 Interactive Table Matrix (`table_json`)
* **Purpose**: Markdown tables are optimal for LLM prompt context, but cannot be sorted, filtered, or downloaded by browser users.
* **Extraction via Docling**:
  ```python
  # Docling Table Extraction Logic
  if item_type == "table":
      try:
          df = table.export_to_dataframe()
          table_json = json.dumps({
              "headers": list(df.columns),
              "rows": df.values.tolist(),
              "num_rows": len(df),
              "num_cols": len(df.columns)
          })
      except Exception:
          table_json = None
  else:
      table_json = None
  ```
* **Frontend Component Behavior**:
  * If `payload.table_json` is present, the frontend renders a dynamic table component (e.g., TanStack Table) with column sorting, live search filter, and an **"Export to CSV"** button.
  * If absent, standard Markdown text rendering is used.

---

## 5. Zero-GPU In-Place Cloud Migration Strategy

Because all 8,420 vectors are already computed and hosted on Qdrant Cloud (AWS `us-east-1`), re-embedding documents to add these metadata fields is completely unnecessary.

Qdrant supports **in-place payload mutation** via the `set_payload` endpoint:
- **Compute Cost**: 0 GPU hours.
- **Runtime**: Approximately 15–25 seconds over HTTPS.
- **Integrity Guarantee**: Vector coordinates, Cosine distances, and HNSW graph indexes remain 100% untouched.

### In-Place Backfill Script Specification (`backfill_qdrant_citation_payloads.py`)
```python
import os
import json
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
COLLECTION = "research_papers_multimodal"

client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
manifest = json.load(open("data/document_metadata_manifest.json", "r", encoding="utf-8"))

# 1. Scroll through all points in batches of 250
next_offset = None
while True:
    records, next_offset = client.scroll(
        collection_name=COLLECTION,
        limit=250,
        offset=next_offset,
        with_payload=["doc_name", "page_number", "modality"]
    )
    
    # 2. Group point IDs by document
    for record in records:
        doc_name = record.payload.get("doc_name")
        meta = manifest.get(doc_name, {})
        
        # 3. Update point payload in-place
        client.set_payload(
            collection_name=COLLECTION,
            payload={
                "title": meta.get("title", doc_name.replace("_", " ").removesuffix(".pdf")),
                "source_url": meta.get("source_url", "")
            },
            points=[record.id]
        )
        
    if next_offset is None:
        break

print("All points successfully updated with citation metadata.")
```

---

## 6. Frontend UI Citation Contract (Mockup Specification)

When the retrieval engine returns matched chunks to the web application, the frontend renders citation cards with the following component layout:

```
┌────────────────────────────────────────────────────────────────────────┐
│  CITATION [1] · RESEARCH PAPER                                        │
│  "Make3D: Learning 3D Scene Structure from a Single Still Image"       │
│  Section: 5. Quantitative Experiments · Page 7 · Chunk 4 of 18         │
├────────────────────────────────────────────────────────────────────────┤
│  "... quantitative depth error comparisons indicate that the MRF      │
│  model achieves a 0.214 relative error on the laser test dataset..."   │
├────────────────────────────────────────────────────────────────────────┤
│  [ ↗ View Original Source (IEEE DOI) ]    [ ⊞ Expand Surrounding Text ]│
│  [ 📊 View Interactive Table (2x4) ]                                   │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 7. Status & Readiness
* **Core Ingestion Pipeline**: 100% aligned with [Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md](file:///c:/Users/RAGHAV%20SINGLA/Desktop/RAG%20project/temporary/Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md).
* **Execution Timing**: This citation specification is scheduled for implementation during the upcoming **Production Serving & Web Application** phase, requiring zero disruption to current vector database operations.
