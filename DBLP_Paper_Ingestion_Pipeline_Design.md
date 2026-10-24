# Automated DBLP Research Paper Ingestion & PDF Acquisition Specification

## 1. Executive Summary & Scope

This specification defines the complete end-to-end architecture, data contracts, and operational execution flow for discovering, acquiring, verifying, and registering academic research papers into the centralized `data/` knowledge repository via `run_pipeline.py`.

The system implements a **clean 3-ledger cloud architecture**:
1. **Master Bibliography Source (`AndrewYNg.xml`)**: The comprehensive DBLP author feed, continuously synchronized in the cloud via GitHub Actions from `https://dblp.org/pid/n/AndrewYNg.xml`.
2. **Master Success Ledger (`data/downloaded_files_registry.txt`)**: A single centralized registry tracking every successfully downloaded and verified document (spanning research papers and editorial letters).
3. **Paywall / Exception Ledger (`unreachable_papers.txt`)**: A dedicated ledger documenting publications behind strict commercial paywalls, preventing infinite retry loops and permanently safeguarding the ₹0 free search quota.

### Scope & System Boundary
* **Included in this Specification**:
  1. DBLP XML publication parsing directly from `AndrewYNg.xml` (or live HTTP fallback).
  2. Symmetrical title sanitization into Kaggle-compliant **CamelCase ASCII** filenames ($\le 100$ characters total including `.pdf`).
  3. Pre-flight dual-ledger check against `data/downloaded_files_registry.txt` and `unreachable_papers.txt`.
  4. Route A deterministic direct URL transformation (arXiv, NeurIPS, PMLR, ACL Anthology, Nature, RSS, CVF).
  5. Route B Firecrawl Cloud Search engine with arXiv API pre-search, local caching (`firecrawl_cache.json`), strict ₹0 zero-cost guardrails, and adaptive two-tier depth escalation (top 5 $\rightarrow$ top 10 links).
  6. Pure HTTP chunked binary streaming (32 KB chunks) and `%PDF` magic byte integrity verification.
  7. Atomic state updates to the appropriate ledger and final physical staging in `data/`.

* **Downstream Handoff Boundary**:
  > [!NOTE]
  > Once a research paper PDF is acquired, verified with `%PDF` magic bytes, saved into `data/`, and registered in `data/downloaded_files_registry.txt`, the acquisition pipeline's responsibility finishes. All subsequent steps—including transmitting the PDF to remote Kaggle GPU workers, structural parsing with IBM Docling, Qwen2-VL visual figure extraction, BGE embedding generation, and vector database indexing—are strictly covered in:
  > **Docling Multimodal RAG & On-Demand Kaggle GPU Pipeline Specification (`Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md`)**.

---

## 2. Current Ingestion Status & Metrics

| Metric Dimension | Current Verified State | Operational Meaning |
| :--- | :---: | :--- |
| **Total Academic Research Papers Acquired** | **263 PDFs** | Complete research bibliography (excluding redundant clones). |
| **Total Editorial Letters Acquired** | **361 PDFs** | Andrew Ng essays and *The Batch* editorial archive. |
| **Combined Corpus Size in `data/`** | **624 Documents** | Centralized staging directory containing all acquired PDFs. |
| **Naming Standard** | **Pure CamelCase ASCII** | 100% compliant with Kaggle platform rules and POSIX standards. |
| **Maximum Filename Length** | **100 characters** | 100% of corpus titles complete within Kaggle's 100-character ceiling. |
| **File Extension** | **Strictly `.pdf`** | Preserved across 100% of documents for PDF reader compatibility. |
| **Central Master Ledger** | `data/downloaded_files_registry.txt` | Single master registry tracking all 624 acquired documents. |
| **Confirmed Paywalled Ledger** | `unreachable_papers.txt` | 7 commercial paywalled papers documented to prevent retry loops. |
| **Local Compute Footprint** | **Zero Local CPU / GPU** | Pure HTTP requests; all heavy workloads offloaded to Kaggle / Cloud. |

---

## 3. Kaggle Platform Filename Compliance Standard

To guarantee that research papers seamlessly upload to Kaggle Datasets and execute inside remote Linux GPU environments without path or encoding errors, every ingested academic paper strictly follows this standard:

| Rule Category | Kaggle Requirement | Pipeline Implementation Standard |
| :--- | :--- | :--- |
| **Character Set** | Strict ASCII Alphanumeric | Whitelist: `[a-zA-Z0-9]` in CamelCase (PascalCase) + `.pdf`. |
| **Word Delimitation** | CamelCase (PascalCase) | Capitalizes first letter of each word; preserves uppercase technical acronyms (`AI`, `LLM`, `GPU`, `US`, `3D`, `3KG`, `DNN`, `CNN`, `MRI`, `NLP`, `ML`, `OCR`, `RAG`, `RGB`, `SOTA`). |
| **Whitespace & Underscores** | Zero spaces or underscores | All separators removed; words delimited cleanly by uppercase transitions. |
| **Punctuation & Symbols** | Shell-special characters forbidden | Strips `\`, `/`, `:`, `*`, `?`, `"`, `<`, `>`, `\|`, `;`, `!`, `,`, `'`, `(`, `)`, `[`, `]`, `{`, `}`, `$`, `&`, `+`, `=`, `@`, `#`, `%`, `^`, `~`. |
| **Unicode Typography** | Rejects non-ASCII bytes | Transliterates diacritics via Unicode NFKD (e.g. `Möbius` $\rightarrow$ `Mobius`), strips smart quotes (`’`, `“`, `”`). |
| **Filename Prefix** | Clean title naming | No artificial prefix; papers are saved directly as `{SanitizedCamelCaseTitle}.pdf`. |
| **Length Ceiling** | Kaggle 100-character limit | Capped at **100 characters total** (slug max 96 chars + 4-char `.pdf`), leaving 100% of corpus titles complete with zero truncation. |
| **File Extension** | Lowercase standard | Strictly `.pdf`. |

### Example Paper Title-to-Filename Transformations

| Original Publication Title | Kaggle-Compliant Target Filename | Total Length |
| :--- | :--- | :---: |
| *3-D Depth Reconstruction from a Single Still Image* | `3DDepthReconstructionFromASingleStillImage.pdf` | 46 chars |
| *3KG: Contrastive Learning of 12-Lead Electrocardiograms using Physiologically-Inspired Augmentations* | `3KGContrastiveLearningOf12LeadElectrocardiogramsUsingPhysiologicallyInspiredAugmentations.pdf` | 93 chars |
| *Data augmentation with Möbius transformations* | `DataAugmentationWithMobiusTransformations.pdf` | 46 chars |
| *CheXpedition: Investigating generalization challenges for translation of chest X-ray algorithms to clinical practice* | `ChexpeditionInvestigatingGeneralizationChallengesForTranslationOfChestXRayAlgorithmsToClinical.pdf` | 94 chars |
| *Building DNN acoustic models for large vocabulary speech recognition* | `BuildingDNNAcousticModelsForLargeVocabularySpeechRecognition.pdf` | 65 chars |
| *Stanford CS229 Machine Learning Course Notes* | `MainNotes.pdf` | 13 chars |

---

## 4. End-to-End Academic Paper Acquisition Architecture

The following flowchart details the complete operational lifecycle of discovering, downloading, verifying, and registering research papers:

```mermaid
flowchart TD
    XML["Master Bibliography: AndrewYNg.xml\n(DBLP XML - Synced via GitHub Actions)"] --> PARSE["Parse Publication Records:\nTitle + <ee> Electronic Edition Links"]
    
    PARSE --> NORM["Generate Canonical Filename:\n{CamelCaseTitle}.pdf (max 100 chars)"]
    
    NORM --> CHECK1{"Check Master Registry:\nIs filename in data/downloaded_files_registry.txt\nor data/{filename} exists on disk?"}
    
    CHECK1 -- "Yes (Already Acquired)" --> SKIP1["SKIP DOWNLOAD\n0 network requests, 0 API credits"]
    
    CHECK1 -- "No" --> CHECK2{"Check Paywall Ledger:\nIs filename in unreachable_papers.txt?"}
    
    CHECK2 -- "Yes (Known Paywall)" --> SKIP2["SKIP DOWNLOAD\nProtects ₹0 free search credits from retry loops"]
    
    CHECK2 -- "No (Genuinely New Paper!)" --> ROUTE{"Determine Acquisition Route"}
    
    ROUTE -- "Route A: Direct Format Available\n(arXiv, NeurIPS, PMLR, ACL, Nature, RSS, CVF, .pdf)" --> RA["Route A Direct URL Rewriter\nTransform landing page to direct PDF endpoint"]
    
    RA --> STREAM_A["Stream Direct PDF via HTTP"]
    STREAM_A --> CHECK_A{"Verify Magic Bytes:\nHeader == b'%PDF' & Size > 1 KB"}
    
    CHECK_A -- Valid PDF --> SAVE["Save Physical PDF:\ndata/{CamelCaseFilename}.pdf"]
    CHECK_A -- "Failed / Non-PDF / 404" --> RB_FALLBACK["Fallback to Route B"]
    
    ROUTE -- "Route B: Paywalled / Unconverted Venues\n(IEEE, Springer, SAGE, Elsevier, UAI, ACM CFM)" --> RB_START["Route B: Autonomous Discovery Engine"]
    RB_FALLBACK --> RB_START
    
    RB_START --> ARX_CHECK{"arXiv API Pre-Search\n(Zero Credit Cost)"}
    ARX_CHECK -- Found --> STREAM_ARX["Stream arXiv Preprint via HTTP"]
    STREAM_ARX --> CHECK_ARX{"Verify b'%PDF' & Size > 1 KB"}
    CHECK_ARX -- Valid PDF --> SAVE
    CHECK_ARX -- Invalid --> CACHE_CHECK
    ARX_CHECK -- Not Found --> CACHE_CHECK
    
    CACHE_CHECK{"Query in Local Cache?\n(firecrawl_cache.json)"}
    CACHE_CHECK -- Cache Hit --> CANDIDATES_5["Retrieve Cached Top 5 URLs\n(0 API Credits Consumed)"]
    CACHE_CHECK -- Cache Miss --> CREDIT_CHECK{"Verify Free Credits > 0?\n(Strict ₹0 Guarantee)"}
    
    CREDIT_CHECK -- "Credits <= 0" --> HALT_FC["Halt Firecrawl Calls\n(Protect Zero-Cost Guarantee)"]
    CREDIT_CHECK -- "Credits > 0" --> FC_5["Firecrawl Search API (limit=5)\nQuery: title + site:edu OR filetype:pdf\n(3-second rate limit spacing)"]
    FC_5 --> CACHE_SAVE_5["Update firecrawl_cache.json"] --> CANDIDATES_5
    
    CANDIDATES_5 --> SORT_5["Prioritize Tier 1 Candidates:\n1. Direct .pdf / /pdf/ URLs\n2. Author Lab Mirrors (stanford.edu, cornell.edu)\n3. Citation Meta Tags"]
    SORT_5 --> STREAM_5["Pure HTTP Chunked Binary Stream (32 KB chunks)"]
    
    STREAM_5 --> VALID_5{"Verify b'%PDF' & Size > 1 KB"}
    VALID_5 -- Valid PDF --> SAVE
    VALID_5 -- "All 5 Candidates Failed" --> ESCALATE["Adaptive Tier-2 Escalation:\nExpand search to Top 10 Links\n(Fetch 5 Fresh Candidates 6-10)"]
    
    ESCALATE --> FC_10["Firecrawl Search API (limit=10)\nRetrieve links 6 through 10"]
    FC_10 --> STREAM_10["Stream New Candidates via HTTP"]
    STREAM_10 --> VALID_10{"Verify b'%PDF' & Size > 1 KB"}
    VALID_10 -- Valid PDF --> SAVE
    VALID_10 -- "All 10 Failed" --> UNREACHABLE["Append to unreachable_papers.txt\n(Records commercial paywall)"]
    
    SAVE --> REG_UPDATE["Append to data/downloaded_files_registry.txt"]
    
    REG_UPDATE --> HANDOFF["Handoff to Remote Kaggle Engine:\nPDF is queued for Docling layout parsing,\nQwen2-VL figure extraction, and vectorization\n(Covered in Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md)"]
    
    SKIP1 --> NEXT_PUB{"More publications?"}
    SKIP2 --> NEXT_PUB
    UNREACHABLE --> NEXT_PUB
    HALT_FC --> NEXT_PUB
    
    NEXT_PUB -- Yes --> NORM
    NEXT_PUB -- No --> FINISH["Pipeline Execution Complete\nSystem 100% Up-to-Date"]
```

---

## 5. Detailed Step-by-Step Operational Phases

### Phase 1: Source Bibliography Loading
1. **XML Feed Resolution**:
   - Checks for local `AndrewYNg.xml`. If missing, fetches live from `https://dblp.org/pid/n/AndrewYNg.xml` with standard desktop browser User-Agent headers.
2. **Structured Record Parsing**:
   - Uses `xml.etree.ElementTree` to parse publication tags (`<r/*>`).
   - Extracts the canonical publication title from `<title>` and all Electronic Edition (`<ee>`) links.
   - Decodes XML escape entities to guarantee valid URLs.

---

### Phase 2: Dual-Ledger Pre-Flight Check
Before issuing any network requests or consuming API credits, the pipeline loads two ledgers into memory:
1. **Success Ledger (`data/downloaded_files_registry.txt`)**:
   - Contains all 624 acquired documents.
   - If `{CamelCaseTitle}.pdf` is present, the publication is skipped immediately.
2. **Paywall Ledger (`unreachable_papers.txt`)**:
   - Contains the 7 confirmed commercial paywalls.
   - If `{CamelCaseTitle}.pdf` is present, it is recognized as paywalled and skipped immediately, preventing endless search retries.
3. **Early Exit**:
   - If every publication in `AndrewYNg.xml` is present in either ledger, the pipeline prints the status summary and terminates in $\sim 0.2$ seconds with zero network overhead.

---

### Phase 3: Route A - Deterministic Direct URL Rewriting
For open-access conference and journal platforms with predictable URL schemas:
* **arXiv Preprints**:
  - `https://doi.org/10.48550/arXiv.<id>` $\rightarrow$ `https://arxiv.org/pdf/<id>`
  - `https://arxiv.org/abs/<id>` $\rightarrow$ `https://arxiv.org/pdf/<id>.pdf`
* **NeurIPS / NIPS Proceedings**:
  - `.../hash/<id>-Abstract.html` $\rightarrow$ `.../file/<id>-Paper.pdf`
  - `.../paper_files/paper/...-Abstract...` $\rightarrow$ `https://proceedings.neurips.cc/paper_files/.../file/...-Paper.pdf`
* **PMLR / MLR Press**:
  - `http://proceedings.mlr.press/<vol>/<id>.html` $\rightarrow$ `https://proceedings.mlr.press/<vol>/<id>/<id>.pdf`
* **ACL Anthology**:
  - `https://aclanthology.org/<id>/` $\rightarrow$ `https://aclanthology.org/<id>.pdf`
  - `https://doi.org/10.18653/v1/<id>` $\rightarrow$ `https://aclanthology.org/<id>.pdf`
* **Nature Portfolio**:
  - `https://doi.org/10.1038/<id>` $\rightarrow$ `https://www.nature.com/articles/<id>.pdf`
* **Robotics: Science and Systems (RSS)**:
  - `http://roboticsproceedings.org/<vol>/<id>.html` $\rightarrow$ `http://www.roboticsproceedings.org/<vol>/<id>.pdf`
* **Computer Vision Foundation (CVF)**:
  - `http://openaccess.thecvf.com/content_<conf>/html/<id>_paper.html` $\rightarrow$ `https://openaccess.thecvf.com/content_<conf>/papers/<id>_paper.pdf`
* **Direct Conference PDFs**:
  - Endpoints ending directly in `.pdf` (ICML, IJCAI, JMLR) are streamed directly.

If Route A yields a payload verified as valid `%PDF` ($> 1,000$ bytes), acquisition succeeds. If it fails or returns HTML, execution seamlessly falls back to **Route B**.

---

### Phase 4: Route B - Autonomous Firecrawl Discovery & Preprint Recovery
Designed for venues behind commercial paywalls or dynamic session barriers (IEEE Xplore, Springer, SAGE IJRR, Elsevier, UAI, ACM CFM):

1. **Step 1: arXiv API Pre-Search (Zero Credit Cost)**:
   - Queries `https://export.arxiv.org/api/query?search_query=ti:"{title}"&max_results=1`.
   - If a title match is verified, streams the preprint directly, consuming 0 Firecrawl credits.
2. **Step 2: Persistent Local Caching (`firecrawl_cache.json`)**:
   - Queries disk cache first. If candidate URLs exist, retrieves them with 0 API calls.
3. **Step 3: Strict ₹0 Zero-Cost Protection Guardrails**:
   - **Credit Verification**: Verifies free credit balance before making any API request. If credits are exhausted, halts gracefully without billing.
   - **Metadata Search Only**: Calls `app.search` without full-page scraping (1 credit per query).
   - **Rate-Limit Spacing**: Enforces 3.0-second pauses between search calls; catches HTTP 429 rate limits with automatic 12-second backoff pauses.
4. **Step 4: Candidate Prioritization Queue**:
   - Priority 1: Direct PDF endpoints (`.pdf` or `/pdf/`).
   - Priority 2: arXiv abstract pages (`arxiv.org/abs/{id}` transformed to `.pdf`).
   - Priority 3: Author university lab mirrors (`stanford.edu`, `cornell.edu`, `mit.edu`, `upenn.edu`).
   - Priority 4: Open institutional repository pages.
5. **Step 5: Adaptive Two-Tier Depth Escalation**:
   - **Tier 1 (Initial Search - Top 5 Links)**: Streams and validates the first 5 candidates.
   - **Tier 2 (Deep Escalation - Top 10 Links)**: If Tier 1 fails, requests 10 candidates, isolates the 5 fresh candidates (links 6 through 10), and evaluates them before concluding.
6. **Step 6: Paywall Ledger Logging**:
   - If all candidates fail across both tiers, the paper is appended to `unreachable_papers.txt` to prevent future retries.

---

### Phase 5: Pure HTTP Chunked Binary Streaming & Validation
To eliminate the overhead, timeouts, and CAPTCHA vulnerabilities of headless browser scrapers:
1. **Academic Desktop Headers**:
   - Standard desktop User-Agent and academic accept headers (`application/pdf,text/html;q=0.9`).
2. **Chunked Stream Ingestion**:
   - Reads binary data in 32 KB chunks (`iter_content(chunk_size=32768)`).
   - 60 MB safety cap to protect against unbounded file downloads.
3. **Integrity Validation Criteria**:
   - **Magic Byte Check**: Binary stream must begin with `b"%PDF"`.
   - **Minimum Size Threshold**: File size must exceed 1,000 bytes (prevents saving 403/404 HTML error landing pages as PDF files).
4. **Physical Disk Write**:
   - Verified binary data is written directly to `data/{SanitizedCamelCaseFilename}.pdf`.

---

### Phase 6: Atomic Ledger Updating
Immediately following successful acquisition:
1. **Master Registry Update**:
   - The newly acquired filename is appended to `data/downloaded_files_registry.txt`.
2. **In-Memory Cache Synchronization**:
   - Adds the filename to the active runtime set, preventing duplicate processing during the same session.

---

### Phase 7: Handoff to Remote Kaggle Vectorization
Once physical saving and registry updates are complete, the academic paper ingestion pipeline's responsibility finishes:
* The PDF resides in `data/` under its Kaggle-compliant CamelCase filename.
* Its entry in `data/downloaded_files_registry.txt` certifies that acquisition was successful.
* The document is now ready to be picked up by the **Remote Kaggle GPU Ingestion Pipeline**, where it is parsed with IBM Docling, embedded with BGE-base-en-v1.5, and indexed in the vector database.
* Full specifications for this downstream stage are documented in:
  **Docling Multimodal RAG & On-Demand Kaggle GPU Pipeline Specification (`Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md`)**.

---

## 6. Summary of Deduplication Guarantees

```mermaid
flowchart LR
    subgraph ARCHITECTURE ["3-Ledger Cloud Architecture"]
        direction TB
        L1["Master Bibliography\n(AndrewYNg.xml - GitHub Actions Auto-Synced)"]
        L2["Master Success Registry\n(data/downloaded_files_registry.txt - 624 Files)"]
        L3["Paywall Exception Ledger\n(unreachable_papers.txt - 7 Files)"]
        L1 --> L2
        L1 --> L3
    end
    
    ARCHITECTURE --> OUT["Clean Centralized Repository\n(data/ - 624 Total Unique PDFs)"]
    OUT --> HANDOFF["Handoff to Stage 2\nDocling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md"]
```

1. **Exact 1-to-1 Title Mapping**:
   - Every publication in `AndrewYNg.xml` converts deterministically to its Kaggle-compliant filename via `sanitize_filename(title)`.
   - Exactly matches the physical filename on disk and the entry in `downloaded_files_registry.txt`.
2. **Protection Against Retry Loops**:
   - Paywalled publications are recorded once in `unreachable_papers.txt`.
   - Subsequent pipeline runs skip them in microseconds, protecting your ₹0 free search quota.
3. **Clean Downstream Boundary**:
   - `run_pipeline.py` is solely responsible for acquiring the PDF and recording it in `data/downloaded_files_registry.txt`.
   - All layout parsing, figure extraction, and vectorization logic is strictly decoupled and defined in `Docling_Multimodal_RAG_and_Kaggle_GPU_Pipeline_Specification.md`.

---

## 7. Execution CLI Commands

| Command | Operational Purpose |
| :--- | :--- |
| `python run_pipeline.py` | **Full Production Execution**: Parses `AndrewYNg.xml`, verifies dual ledgers, acquires pending papers, validates `%PDF` binaries, updates registries, and exits cleanly. |
| `python -c "from run_pipeline import main; main()"` | Programmatic invocation of the pipeline entrypoint. |
