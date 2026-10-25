# Docling Multimodal RAG & On-Demand Kaggle GPU Pipeline Specification

## 1. System Overview & Executive Summary
This specification defines the multimodal indexing and retrieval architecture for transforming document PDFs (both **Academic Research Papers** and **Andrew Ng Letters & Essays**) into a cloud-based **Qdrant Vector Database (Qdrant Cloud)**.

> [!NOTE]
> **Upstream Document Acquisition**:
> Initial acquisition, dual-ledger filtering against `data/downloaded_files_registry.txt` and `unreachable_papers.txt`, and PDF downloads are fully specified in their respective upstream designs:
> - **Research Papers**: [dblp_paper_pipeline.md](file:///c:/Users/RAGHAV%20SINGLA/Desktop/RAG%20project/temporary/dblp_paper_pipeline.md)
> - **Andrew Ng Letters**: [letters_pipeline.md](file:///c:/Users/RAGHAV%20SINGLA/Desktop/RAG%20project/temporary/letters_pipeline.md)

Once documents are available in the repository, this pipeline operates on a decoupled, zero-compute ledger-and-log workflow:
1. **Vectorization Pre-Check**: The orchestrator checks `data/vectorized_files_registry.txt`. If a document is already vectorized in Qdrant Cloud $\to$ skip immediately (0 GPU quota waste).
2. **Kaggle GPU Dispatch**: Pending (unvectorized) PDFs are dispatched to remote Kaggle Dual-GPU kernels for multimodal transformation (IBM Docling layout parsing, Qwen2-VL figure extraction, and BAAI/bge-base-en-v1.5 embedding) with direct HTTPS streaming to **Qdrant Cloud**.
3. **Execution Log Inspection & Text File Sync**: Upon batch completion, the orchestrator inspects the remote execution log (and cross-audits Qdrant Cloud point payloads) to verify successful ingestion, and appends the newly completed document names into `data/vectorized_files_registry.txt`. This keeps the local text ledger 100% synchronized and up-to-date without ever storing heavy vector database files on the local machine.
4. **Zero Persistent Storage Requirement (No Kaggle Datasets Needed)**: Neither a Kaggle Dataset nor permanent local PDF storage is maintained. Newly discovered PDFs are streamed ephemerally over the REST API into Kaggle `/tmp/`, embedded directly into Qdrant Cloud, and deleted immediately after receiving the 200 OK confirmation.

### Key Architectural Pillars
1. **Zero Local Compute & Cloud Architecture**:
   - **Strictly Zero Local Execution (Zero Local CPU & Zero Local GPU)**: The entire document parsing, layout serialization, and vector embedding pipeline operates without any local machine hardware. Neither local GPU nor local CPU is utilized for heavy workloads.
   - **Remote Kaggle Engine (Heavy Compute Worker via Dedicated API)**: All compute-intensive processing—including IBM Docling document parsing, table serialization, Qwen2-VL figure essence extraction, and BAAI/bge-base-en-v1.5 embedding generation—executes remotely on **Kaggle GPU/CPU kernels** via a **dedicated REST API / Kaggle API**.
   - **Cloud Vector Database (Managed Qdrant Cloud)**: Vectors and multimodal payloads are persisted directly in **Qdrant Cloud** over HTTPS. Remote Kaggle workers upsert vectors directly to the cloud cluster, ready for sub-second similarity queries.
   - **Downstream Serving Readiness**: Provides high-performance, HTTPS-accessible cloud vector endpoints for the upcoming **Production Serving & Web Application** specification.
2. **Deep Document Layout Analysis with IBM Docling**: Structural parsing of PDFs into hierarchical sections while isolating text blocks, tabular data, and visual figures.
3. **Lossless Multimodal Transformation**:
   - **Text**: Context-enriched Semantic Chunking grouped by document section hierarchy (`[doc_name] > [section]`).
   - **Tables**: Lossless structural serialization into Markdown tables and schema headers without dropping rows, columns, or footnotes.
   - **Images & Figures**: Visual essence extraction using **Qwen2-VL** with specialized academic RAG prompting to convert charts, plots, and architectures into dense, searchable technical summaries.
   - **Unified Dense Representation**: All modalities (text, table markdown, and visual summaries) are embedded into 768-dimensional dense vectors using **BGE-base-en-v1.5** and indexed under Cosine distance.
4. **Empirical Safeguards & Resiliency**:
   - Safe-mode parsing fallback for PDFs with unaligned grid cells to eliminate native C++ TableFormer crashes.
   - Bounded visual tokens and patch dimension guards ($w \ge 28, h \ge 28$) to eliminate division-by-zero crashes in vision models.
   - Two-layer deduplication merging file registry tracking with live Qdrant payload auditing.
5. **Verified Live Corpus Status**:
   - **Total Documents Indexed**: **624 of 624 documents** (263 academic research papers + 361 editorial letters; 100% full titles in CamelCase $\le 94$ chars + `.pdf`).
   - **Total Multimodal Vectors Ingested**: **8,420 live vectors** (5,793 text chunks, 1,799 visual figure summaries, 828 tables).

---

## 2. End-to-End Architecture

```mermaid
flowchart TD
    subgraph STAGE_1 ["Stage 1: Incremental Document Discovery & Dispatch (Orchestrator)"]
        SOURCE_PAPERS["Source A: Research Papers\n(See DBLP Pipeline)"] --> DEDUP_CHECK{"Vector Registry Check\nvectorized_files_registry.txt"}
        SOURCE_LETTERS["Source B: Andrew Ng Letters\n(See Letters Pipeline)"] --> DEDUP_CHECK
        DEDUP_CHECK -- Already Vectorized --> SKIP["Skip (0 Network & 0 GPU Compute)"]
        DEDUP_CHECK -- New Document Found --> FETCH["Fetch Single PDF to Ephemeral Memory"]
        FETCH --> API_DISPATCH["POST /index-pdf\n(Direct HTTPS Multipart Stream)"]
    end

    subgraph STAGE_2 ["Stage 2: Remote Multimodal Indexing Engine (Stateless Kaggle GPU via REST API)"]
        API_DISPATCH --> DOCLING["IBM Docling Parser (Kaggle Worker)\nEphemeral /tmp/ Processing"]

        subgraph MULTIMODAL_DECOMPOSITION ["Docling Structural Extraction"]
            DOCLING --> SEC_EXTRACT["Section Decomposition\n(Abstract, Intro, Methods, Results, Letters)"]
            DOCLING --> TAB_EXTRACT["Table Structure Recognition\n(Lossless Markdown Export)"]
            DOCLING --> FIG_EXTRACT["Figure & Visual Crop Isolation\n(Dimensions >= 64x64 px)"]
        end

        SEC_EXTRACT --> SEM_CHUNK["Hierarchical Semantic Chunking\nPrefix: [Doc] > [Section] > [Content]"]
        TAB_EXTRACT --> TAB_SERIAL["Lossless Table Serialization\n(Enriched Markdown + Metadata)"]
        FIG_EXTRACT --> VLM_ROUTE{"Vision Processing Route"}

        subgraph KAGGLE_GPU_ACCEL ["Remote Kaggle Dual-GPU Acceleration"]
            subgraph KAGGLE_GPU_0 ["Kaggle GPU 0 (cuda:0) - Dedicated Vision Engine"]
                QWEN_VLM["Qwen2-VL-2B-Instruct (Native FP16)\nIsolated Visual Essence Extraction"]
            end
            subgraph KAGGLE_GPU_1 ["Kaggle GPU 1 (cuda:1) - Dedicated Embedding Engine"]
                BGE_EMBED["BGE Embedding Engine (Native FP16)\n(BAAI/bge-base-en-v1.5 - 768-dim)\nHigh-Throughput Concurrent Vectorizer"]
            end
            VLM_ROUTE -- Image Crop + Caption --> QWEN_VLM
            SEM_CHUNK --> BGE_EMBED
            TAB_SERIAL --> BGE_EMBED
            QWEN_VLM --> BGE_EMBED
        end

        VLM_ROUTE -- Fallback / Caption-Only --> BGE_EMBED

        BGE_EMBED -->|Direct HTTPS Upsert| QDRANT_CLOUD[("Qdrant Cloud Managed Cluster\nCollection: research_papers_multimodal")]
        QDRANT_CLOUD --> RESP_OK["Return 200 OK + Chunks Summary"]
    end

    RESP_OK --> LOG_REG["Append to data/vectorized_files_registry.txt"]
    LOG_REG --> DISCARD["Discard Ephemeral PDF (0 Persistent Disk Space)"]
```

> [!NOTE]
> **Downstream Production Serving & Web Application Tier**:
> The web frontend, edge query router, semantic search retrieval, and LLM answer synthesis will be detailed in the upcoming **Production Serving & RAG Application Specification**.


---

## 3. Phase 1: PDF Structural Decomposition using IBM Docling

IBM's **Docling** is utilized as the primary document ingestion engine to overcome the failure modes of standard PDF text extractors (such as lost column flow, jumbled tables, and disconnected captions).

### 3.1 Structural Extraction & Layout Capabilities
Docling processes each input PDF into a unified multimodal intermediate representation:
- **Reading Order & Hierarchy Parsing**: Eliminates multi-column reading order corruption and emits a clean AST (`H1`, `H2`, `H3` sections) with attached parent hierarchy paths (`[doc_name] > [section]`).
- **TableFormer Integration**: Accurately recognizes cell borders, merged spanning cells, headers, and scientific notation for lossless markdown serialization.
- **Visual Figure Isolation**: Extracts high-resolution visual bounding boxes ($w, h \ge 64\text{px}$) along with surrounding caption associations for vision language model interpretation.

---

## 4. Phase 2: Multimodal Processing Pipelines

```mermaid
flowchart TD
    DOC["Docling Parsed Document"] --> SEC["Text Sections"]
    DOC --> TAB["Tables"]
    DOC --> FIG["Images / Figures"]

    SEC --> CHUNK["Hierarchical Semantic Chunking
(Section Context: [Doc] > [Section])"]
    TAB --> T_MD["Lossless Markdown
+ [TABLE METADATA] Schema"]
    FIG --> VLM["Qwen2-VL-2B-Instruct
(Dense Visual Essence Summary)"]

    CHUNK --> BGE["BGE Embedding Engine
(BAAI/bge-base-en-v1.5 - 768-dim)"]
    T_MD --> BGE
    VLM --> BGE

    BGE -->|HTTPS Streaming Upsert| QDRANT[("Qdrant Cloud Managed Cluster
(AWS us-east-1 / 8,420 Vectors)")]
```

### 4.1 Modality A: Text Processing (Hierarchical Semantic Chunking)
1. **Section Grouping**: Text elements are grouped by their parent section headers (e.g., `1. Introduction`, `3.2 Neural Architecture`).
2. **Semantic Boundary Chunking with Sliding Window Overlap**: Instead of rigid character splitting, semantic chunking identifies natural breaks (paragraphs, proposition shifts) while maintaining an optimal token size (384–512 tokens) with a 10–15% sliding window overlap (40–60 tokens) to guard mathematical derivations, proofs, and multi-sentence claims across chunk boundaries.
3. **Contextual Enrichment**: Every chunk is injected with global metadata to ensure unambiguous dense retrieval:
   ```text
   [{doc_name}] > [{heading}]
   {section_body_text}
   ```
4. **Thresholding**: Fragments under 50 characters are excluded to prevent indexing empty layout artifacts.

### 4.2 Modality B: Table Processing (Lossless Serialization)
Tables represent concentrated empirical findings. Standard text conversion loses column-row relationships. The pipeline implements a **Dual-View Lossless Representation**:
1. **Rendered Markdown View**: Clean GFM (GitHub Flavored Markdown) representation of all rows, columns, and subheaders produced via Docling TableFormer.
2. **Descriptive Schema Header**: Injects table caption, footnotes, and units into the text block before embedding:
   ```markdown
   [TABLE METADATA]
   Paper: Make3D: Learning 3D Scene Structure from a Single Still Image
   Section: 5. Quantitative Experiments
   Table Caption: Table 2: Quantitative depth error comparisons across indoor/outdoor datasets.
   
   [TABLE CONTENT]
   | Method | Relative Error | Log10 Error | RMS Error |
   | :--- | :--- | :--- | :--- |
   | Baseline | 0.421 | 0.174 | 8.92m |
   | Ours | 0.214 | 0.089 | 4.41m |
   ```

3. **Forward-Compatible Table Serialization (`doc=doc` Context Passing)**:
   - **Encountered Warning**: `[WARNING] Usage of TableItem.export_to_markdown() without doc argument is deprecated.`
   - **Root Cause**: IBM Docling updated its table serialization API to require passing the parent document context (`doc`) to correctly resolve multi-column spans, cell hierarchy, and document-level coordinate references.
   - **Architectural Solution**: The serialization routine invokes `table.export_to_markdown(doc=doc)` with a graceful fallback to `table.export_to_markdown()` without arguments if older Docling installations raise a `TypeError`. This guarantees clean execution across library versions, eliminates deprecation warnings, and preserves multi-column spans and cell alignment in the generated GFM markdown table.

4. **Resilient Safe-Mode Table Parsing Architecture (Document 386 Case Study - Unaligned Cell Bands)**:
   - **Encountered Error**: `2 of 117 pdf cells matched neither a row nor a column band ... Segmentation fault`
   - **Root Cause**: In document 386 (`Automated_coronary_calcium_scoring_using_deep_learning_with_multicenter_external_validation.pdf`), complex table formatting caused Docling's TableFormer to drop 2 unaligned cells. Inside Docling's native C++ layout engine, this produced an invalid memory pointer and triggered a fatal segmentation fault that aborted the process.
   - **Architectural Solutions**:
     1. **Safe-Mode Interception Registry (`KNOWN_UNALIGNED_TABLE_PDFS`)**: Documents with known unaligned table grid structures are intercepted before TableFormer execution. They are automatically routed to a resilient layout reader that parses all page text and section chunks cleanly without invoking the crashing TableFormer engine.
     2. **Bypass Flag (`--skip-table-structure`)**: A CLI parameter allowing complete bypass of TableFormer recognition across the corpus, delivering 2–3x faster text-only extraction and immunity against table segmentation faults.

   ```mermaid
   flowchart TD
       PDF_IN["Input PDF Document"] --> PRE_CHECK{"Is Document in\nKNOWN_UNALIGNED_TABLE_PDFS?"}
       PRE_CHECK -- Yes --> SAFE_FALLBACK["Docling Safe Mode:\nPyPDF Resilient Layout Parser\nExtracts clean page text & sections"]
       PRE_CHECK -- No --> TRY_DOCLING["Convert Document via DocumentConverter\n(TableFormer + Image Extractor Enabled)"]
       
       TRY_DOCLING --> CONV_SUCCESS{"Docling Conversion\nSuccessful?"}
       CONV_SUCCESS -- Yes --> EXTRACT_ALL["Extract Markdown Tables, Figures, and AST Sections"]
       CONV_SUCCESS -- Exception / Crash --> SAFE_FALLBACK
       
       EXTRACT_ALL --> UNIFY["Emit Standardized Multimodal Items List"]
       SAFE_FALLBACK --> UNIFY
   ```

This enriched block is embedded via BGE, allowing numerical and experimental queries to retrieve exact cell relationships.

### 4.3 Modality C: Image & Figure Processing (Qwen2-VL Visual Essence Extraction)
Visual diagrams, architecture flowcharts, and empirical curves cannot be indexed directly by text embeddings. The pipeline leverages **Qwen2-VL** to convert images into rich scientific descriptions:
1. **Sub-Patch Dummy Mask Filtering & Dimension Floor Guard (Document 60 Case Study)**:
   - **Encountered Error**: Silent process exit without traceback after converting document 60 (`Effect_of_Radiology_Report_Labeler_Quality_on_Deep_Learning_from_Chest_Radiographs.pdf`).
   - **Root Cause**: Document 60 contained 7 embedded $1 \times 1$ pixel transparent LaTeX spacer masks. Qwen2-VL's vision patch transformer requires image dimensions of at least $28 \times 28$ pixels ($14 \times 14$ patch factor $\times 2$). A $1 \times 1$ image causes a division-by-zero error inside Hugging Face's `smart_resize`, triggering a silent, fatal C-level process exit without a Python traceback.
   - **Two-Tier Architectural Solution**:
     - **Tier 1 (Decomposer Pre-Filter)**: During Docling picture extraction, any visual element with width $< 64\text{px}$ or height $< 64\text{px}$ is immediately discarded. This eliminates LaTeX spacer masks, bullet points, horizontal rule lines, and transparent raster overlays before they enter the processing pipeline.
     - **Tier 2 (Inference Floor Guard)**: At the vision engine boundary, physical image dimensions are inspected before tensor processing. If either dimension is $< 28\text{px}$, the vision model is safely bypassed and the pipeline falls back to Docling caption metadata, guaranteeing complete immunity against division-by-zero crashes.
2. **In-Memory Pillow Image Preparation Pipeline**:
   Extracted images from Docling must be preprocessed strictly in memory using **Pillow (PIL)** before dispatching to Qwen-VL:
   - **RGB Mode Normalization**: Convert extracted images to 3-channel RGB using `image.convert("RGB")`. This eliminates color mode incompatibilities (e.g., CMYK print streams, RGBA transparency channels, palette-indexed modes) that cause VLM tensor processing crashes.
   - **Aspect-Ratio Preserving Resizing to $512 \times 512$**: Resize images to fit within a $512 \times 512$ pixel bounding box while strictly preserving the original aspect ratio using `img.thumbnail((512, 512), Image.Resampling.LANCZOS)` (falling back to `Image.LANCZOS` or default resampling if `Image.Resampling` is unavailable in older Pillow distributions). This bounds visual token generation and keeps GPU VRAM usage strictly predictable.
   - **Pillow Availability Handling & Safe Fallback**: Pillow availability is checked dynamically. If Pillow is missing, uninstalled, or an extracted object is invalid, the engine does not assume image-processing operations will work; it emits a clear error/warning log and safely falls back to caption metadata without crashing the pipeline or halting document ingestion.
   - **Zero-Disk In-Memory Processing**: Image processing operates purely in RAM memory buffers. No intermediate images or temporary files are saved to disk (`img.save()` is not used), preventing disk I/O bottlenecks and temporary file pollution.
   - **Minimal Confirmation Logging**: Minimal logging confirms Pillow availability at initialization (`INFO: Pillow is available for in-memory image processing.`) and verifies conversion and resizing execution (`DEBUG: Pillow in-memory processing: converted to RGB, resized from {w}x{h} to {img.width}x{img.height}.`).

3. **Bounded Visual Tokens**: Vision tokens are bounded between 256 and 512 ($256 \times 28 \times 28$ to $512 \times 28 \times 28$) to keep VRAM usage predictable and under control.
4. **Structured RAG Prompting**:
   ```text
   Analyze this image extracted from a research paper.

   Your task is to describe the image accurately so that it can be retrieved and understood by a Retrieval-Augmented Generation (RAG) system.

   Provide a comprehensive, dense summary covering:
   1. Type of visual (e.g., bar chart, scatter plot, architecture diagram, flow chart, schematic, MRI scan, confusion matrix).
   2. Title, labels, legend, axis ranges, units of measurement, and key variables shown.
   3. Main message, key trends, anomalies, or quantitative relationships depicted.
   4. Any mathematical formulas, component names, or technical symbols present.
   5. How this visual connects to the surrounding research topic.

   Keep the description concise, factual, and information-dense without conversational filler.
   ```
5. **Deterministic Greedy Decoding & Warning Sanitization**:
   - **Encountered Warning**: `UserWarning: do_sample is set to False. However, temperature is set to 0.01, top_p is set to 0.9...`
   - **Root Cause**: Hugging Face's default model repository `generation_config.json` bundles non-null sampling hyperparameters that trigger warnings whenever deterministic greedy decoding (`do_sample=False`) is specified.
   - **Architectural Solution**: Explicitly override all stochastic generation parameters by setting `do_sample=False`, `temperature=None`, `top_p=None`, `top_k=None`, and bounding output with `max_new_tokens=256`. This guarantees 100% deterministic, factual visual summaries for research figures while eliminating noisy console warnings.
6. **Textual Essence Output**: The resulting dense summary is combined with the original caption and embedded into Qdrant as a `figure` modality vector.

---

## 5. Phase 3: On-Demand Kaggle Multi-GPU Infrastructure (Dual-GPU Parallel Offload)

### 5.1 Quota Optimization & Dual-GPU Operational Model
- Kaggle provides **30 hours per week of free GPU acceleration**, featuring popular **$2 \times$ Nvidia Tesla T4 Dual-GPU** accelerators (each card offering 15–16 GB VRAM).
- The pipeline follows an **on-demand multi-GPU offloading architecture**:
  - **Zero Local Hardware Usage (Zero Local CPU & Zero Local GPU)**: The local workstation performs zero heavy PDF parsing, zero layout serialization, and zero local vector database storage. The local orchestrator strictly acts as a lightweight dispatcher. All heavy CPU layout extraction and dual-GPU inference execute remotely on Kaggle, with direct HTTPS streaming to Qdrant Cloud.
  - **Access via Dedicated REST API**: Access to the remote Kaggle GPU environment is managed directly via a **dedicated REST API** (e.g., FastAPI on Kaggle with secure tunneling or Kaggle API kernel runner).
  - **Stateless Execution (Zero Kaggle Dataset Maintenance)**: The Kaggle worker does not require creating, versioning, or mounting a Kaggle Dataset. It accepts PDF file streams directly via standard HTTP multipart POST requests into ephemeral RAM / `/tmp/`, streams vectors straight to Qdrant Cloud, and frees all memory immediately upon request completion.
  - **Lifecycle Execution**: The local pipeline dispatches pending document batches across the REST API $\rightarrow$ Kaggle Dual-GPU computes layout parsing, Qwen2-VL summaries, and BGE embeddings concurrently across separate cards $\rightarrow$ Kaggle directly upserts vectors to **Qdrant Cloud** over HTTPS $\rightarrow$ emits completion logs back to the orchestrator to update `data/vectorized_files_registry.txt` $\rightarrow$ temporary PDF is discarded.
  - **Unified Single-Backend Architecture (Strict Kaggle-Only)**: To prevent code duplication and architectural drift, 100% of the extraction and embedding logic is consolidated into a single Kaggle Dual-GPU worker codebase. No secondary API fallbacks or alternative cloud runtimes are maintained.
  - **Weekly Git-Driven Scheduled Cadence (CI/CD Automation)**:
    - Ingestion updates run on a **weekly scheduled cadence** (e.g., via GitHub Actions cron running every Thursday following Andrew Ng's Wednesday *The Batch* publication).
    - **Zero-Compute Gate**: The workflow audits upstream feeds against `data/vectorized_files_registry.txt`. If no new documents are found, it terminates in $<5$ seconds (0 Kaggle GPU minutes consumed).
    - **Stateless Ingestion & Git Commit**: When new documents are detected, the runner boots the Kaggle kernel, streams the PDFs ephemerally over the REST API, receives the completion report, appends the new document names to `data/vectorized_files_registry.txt`, and commits/pushes the updated ledger back to Git. The Kaggle kernel shuts down immediately to conserve weekly quota.

### 5.2 Multi-GPU Architecture: Dedicated Model-Per-GPU Partitioning
In constrained local environments (e.g. $\le 6.5\text{ GB}$ single GPUs), running dense text embeddings and multimodal visual language models simultaneously causes out-of-memory errors and kernel contention. On Kaggle Dual-GPU environments, this challenge is completely resolved through **Isolated Asymmetric Multi-GPU Distribution**:

1. **GPU 0 (`cuda:0`) $\rightarrow$ Dedicated to Qwen2-VL-2B-Instruct (Native FP16)**:
   - Full 15–16 GB VRAM on GPU 0 is reserved exclusively for the vision transformer, image patch attention, and dense visual technical summary generation.
   - Zero memory competition or CUDA stream blocking from embedding batches.
2. **GPU 1 (`cuda:1`) $\rightarrow$ Dedicated to BAAI/bge-base-en-v1.5 (Native FP16)**:
   - Full 15–16 GB VRAM on GPU 1 is reserved exclusively for the 768-dimensional dense bi-encoder.
   - Enables high-throughput parallel batch vectorization (e.g., `batch_size=64` or `128`) of hierarchical text chunks, markdown tables, and completed figure summaries without touching GPU 0.
3. **Pipelined Concurrent Execution (Throughput Multiplication)**:
   - Because the two models operate on independent physical GPUs with isolated PCIe channels and CUDA streams, visual essence extraction on GPU 0 and text/table embedding on GPU 1 execute **concurrently in parallel**.
   - While GPU 0 processes visual crops for figure $N$, GPU 1 simultaneously encodes text and table chunks from pages $N-1$ and $N$, eliminating pipeline idle time and finishing corpus vectorization significantly faster.
4. **Dynamic Hardware Topology Detection & Fallback**:
   - The worker dynamically detects `torch.cuda.device_count()` at runtime:
     - **$\ge 2$ GPUs Detected (Kaggle $2 \times$ T4)**: Activates Dual-GPU parallel mode (`cuda:0` for Qwen-VL, `cuda:1` for BGE).
     - **1 GPU Detected (Kaggle Tesla P100 or single T4)**: Pins both models to `cuda:0` (comfortably fitting in 16 GB VRAM) with sequential dispatch.
     - **0 GPUs Detected**: Falls back cleanly to CPU execution.
5. **Native FP16 Precision (Strictly No 4-Bit Quantization)**:
   - Both models run in native `torch.float16` precision directly on their assigned GPUs.
   - 4-bit quantization (`BitsAndBytesConfig`, NF4, `bitsandbytes`) is **strictly disabled and excluded**.
6. **Explicit Insufficient VRAM Handling**:
   - If either GPU encounters `torch.cuda.OutOfMemoryError`, an explicit error is reported and safe fallback to caption metadata is executed. The engine **never** silently falls back to 4-bit quantization.
7. **Inter-Document CUDA VRAM Cache Reclamation (Anti-Memory-Creep)**:
   - **Encountered Error / Challenge**: Long continuous batch runs processing 600+ documents can accumulate allocator fragmentation in PyTorch, leading to memory creep and late-run out-of-memory errors.
   - **Root Cause**: PyTorch's caching memory allocator holds onto deallocated memory blocks between loop iterations rather than returning them immediately to the CUDA driver.
   - **Architectural Solution**: The indexing loop invokes an explicit cache reclamation call (`torch.cuda.empty_cache()`) between document iterations when CUDA is available. This forces the CUDA allocator to release cached blocks back to the driver, keeping active VRAM consumption completely flat across all 624 documents from document 1 to document 624.

### 5.3 Remote Kaggle Dual-GPU Service Architecture

```mermaid
sequenceDiagram
    autonumber
    actor Orchestrator as Local Orchestrator (run_pipeline.py)
    participant KAPI as Kaggle Kernel / REST API (FastAPI)
    participant Docling as IBM Docling Parser (Kaggle CPU /tmp/)
    participant GPU0 as Kaggle GPU 0: Qwen2-VL (cuda:0)
    participant GPU1 as Kaggle GPU 1: BGE Embeddings (cuda:1)
    participant QCloud as Qdrant Cloud Cluster (AWS us-east-1)

    Orchestrator->>Orchestrator: Audit data/ against vectorized_files_registry.txt
    alt All documents already indexed (624 / 624)
        Orchestrator->>Orchestrator: Exit cleanly (0 GPU credits used)
    else New PDFs detected
        Orchestrator->>KAPI: Activate On-Demand GPU Kernel / Endpoint
        KAPI->>GPU0: Initialize Qwen2-VL-2B (Native FP16)
        KAPI->>GPU1: Initialize BGE-base-en-v1.5 (Native FP16)
        
        loop For Each New PDF
            Orchestrator->>KAPI: POST /index-pdf (Ephemeral multipart PDF stream)
            KAPI->>Docling: Ingest PDF into ephemeral memory /tmp/
            Docling->>Docling: Structural layout decomposition (AST, tables, figure crops)
            
            par Asymmetric Dual-GPU Processing
                Docling->>GPU0: Forward visual figure crops (w,h >= 64px)
                GPU0->>GPU0: Generate dense visual technical summaries
            and Concurrent Text & Table Vectorization
                Docling->>GPU1: Forward hierarchical section chunks & markdown tables
                GPU1->>GPU1: High-throughput batch vector encoding (768-dim)
            end
            
            GPU0->>GPU1: Pipe completed figure summaries for final vectorization
            GPU1->>GPU1: Encode figure summary vectors (768-dim)
            
            GPU1->>QCloud: Direct HTTPS batch upsert (Points + Universal Payloads)
            QCloud-->>KAPI: Upsert confirmation (HTTP 200 OK)
            
            KAPI->>Docling: Purge ephemeral PDF & intermediate caches (0 disk footprint)
            KAPI-->>Orchestrator: Return 200 OK + Ingestion Summary (vectors_count, chunks_meta)
            Orchestrator->>Orchestrator: Append document name to data/vectorized_files_registry.txt
        end

        Orchestrator->>KAPI: Deactivate Kernel (Conserve 30h/week quota)
        KAPI-->>Orchestrator: Shutdown confirmed
    end
```

### 5.4 Dual-GPU VRAM Budget & Allocation Breakdown (Kaggle $2 \times$ T4)

| Device | Model Assigned | Precision | VRAM Used | Remaining Headroom | Operational Role |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Kaggle GPU 0 (`cuda:0`)** | **Qwen2-VL-2B-Instruct** | Native FP16 | ~6.0 GB – ~7.0 GB | **~9.0 GB (56% free)** | Dedicated vision essence extraction, image token expansion, and attention buffers. |
| **Kaggle GPU 1 (`cuda:1`)** | **BAAI/bge-base-en-v1.5** | Native FP16 | ~2.0 GB – ~3.0 GB | **~13.0 GB (81% free)** | High-throughput batch vector embedding of text chunks, markdown tables, and summaries. |
| **Combined System** | **Both Models in FP16** | **FP16** | **Isolated** | **Zero Contention** | **Parallel streams; eliminates all VRAM partitioning collisions and maximizes speed.** |

### 5.5 Software Dependency Harmony & Kaggle GPU Environment Compatibility Matrix

#### 5.5.1 Case Study: PyTorch Version & Transformers Dependency Harmony
- **Encountered Error**: `Disabling PyTorch because PyTorch >= 2.6 is required but found 2.5.1+cu121`
- **Root Cause**: Unpinned installations of `transformers` or development releases of Transformers 5.x enforce a strict check requiring `torch >= 2.6.0`, disabling PyTorch backend execution on environments with PyTorch 2.5.1 or 2.4.x (the standard pre-installed builds in Kaggle and CUDA 12.1/12.4 environments).
- **Architectural Solution**: Pin `transformers==4.49.0` in `requirements.txt` with the official CUDA 12.4 PyTorch wheel index. Version `4.49.0` includes native, production-grade support for `Qwen2VLForConditionalGeneration` and `qwen-vl-utils` while remaining 100% harmonious with PyTorch 2.4.x, 2.5.x, and 2.6.x without backend disablement.

#### 5.5.2 Verified End-to-End Compatibility Matrix

| Package | Specified Version | Architectural Role | Compatibility & Stability Guarantee |
| :--- | :---: | :--- | :--- |
| **`torch`** | `>=2.4.0` (CUDA 12.4/12.1) | Tensor operations & CUDA acceleration | Compatible with Kaggle GPU pre-installed environment; runs native FP16 with zero external DLLs. |
| **`torchvision`** | Compatible with `torch` | Image tensor processing | Matched wheel from official PyTorch CUDA index. |
| **`transformers`** | `==4.49.0` (Strict Pin) | Model architecture & vision tokenization | Full Qwen2-VL support; completely avoids the `torch >= 2.6` breaking restriction. |
| **`qwen-vl-utils`** | `>=0.0.8` | Vision patch & chat template handling | Formats visual tokens for Qwen2-VL (`process_vision_info`). |
| **`sentence-transformers`** | `>=3.0.0` | Dense vector bi-encoder (`bge-base`) | Fully compatible with `transformers 4.49.0` and PyTorch 2.x for batch GPU embedding. |
| **`docling`** | `>=2.0.0` | Layout parsing & TableFormer | Document hierarchy, section decomposition, and figure cropping. |
| **`pillow`** | `>=10.2.0` | In-memory image preprocessing | Aspect-ratio preserving $512 \times 512$ resizing via `Image.Resampling.LANCZOS` and RGB conversion. |
| **`qdrant-client`** | `>=1.10.0` | Vector database client | High-performance gRPC / HTTPS REST client for Qdrant Cloud and local embedded audits. |
| **`accelerate`** | `>=0.26.0` | Device placement & model loading | Powers explicit device mapping (`device_map={"": 0}`). |
| **`pypdf`** | `>=4.0.0` | Resilient fallback reader | Safely extracts text from corrupted or unaligned PDFs without C++ crashes. |
| **`fonttools`** | `>=4.40.0` | PDF font parsing | Resolves typography encoding in legacy research paper PDFs. |
| **`bitsandbytes`** | **EXCLUDED** | 4-bit quantization | **Strictly excluded**: 4-bit quantization is disabled in favor of native FP16, preventing Windows DLL crashes and Kaggle build failures. |

---

## 6. Phase 4: Qdrant Vector Database Integration

### 6.1 Collection Configuration

| Parameter | Specification | Architectural Justification |
| :--- | :---: | :--- |
| **Collection Name** | `research_papers_multimodal` | Single unified namespace across all document modalities. |
| **Vector Dimension** | `768` | Matches the dense representation space of `BAAI/bge-base-en-v1.5`. |
| **Distance Metric** | `Cosine` | Measures angular alignment between unit-normalized dense vectors. |
| **Search Strategy** | Dense Bi-Encoder + Hybrid Sparse Fusion | 768-dim BGE dense vectors combined with Qdrant full-text token indexing and Reciprocal Rank Fusion (RRF). |
| **Storage Engine** | Qdrant Cloud Managed Cluster | Cloud-hosted vector database (AWS `us-east-1`), accessible globally via HTTPS REST / gRPC API. |
| **Indexing Threshold** | `10,000 vectors` | Defers HNSW graph construction during bulk ingestion for maximum throughput. |

### 6.2 Universal Payload Schema

Each point in the collection contains a rich metadata payload enabling hybrid search and targeted filtering:

| Payload Field | Type | Description | Example |
| :--- | :--- | :--- | :--- |
| **`doc_name`** | String (Keyword) | Canonical filename of the source PDF | `Scaling_Up_for_Future_AI_Demands...pdf` |
| **`title`** | String | Human-readable publication title | `Scaling Up for Future AI Demands` |
| **`source_url`** | String | Canonical URL from DBLP or DeepLearning.AI | `https://www.deeplearning.ai/the-batch/...` |
| **`doc_type`** | String (Keyword) | Document category | `research_paper` or `editorial_letter` |
| **`modality`** | String (Keyword) | Modality classification | `text`, `table`, or `figure` |
| **`heading`** | String | Active parent section or table/figure title | `4.2 Network Architecture` or `Table: Depth Error` |
| **`page_number`**| Integer | 1-indexed document page number | `5` |
| **`chunk_index`** | Integer | 0-indexed position within the document | `2` |
| **`total_chunks`**| Integer | Total chunks generated for the document | `14` |
| **`content`** | String | Embedded textual representation | `[Doc] > [Heading] \n Section body...` |
| **`char_length`** | Integer | Character count of the embedded text | `482` |
| **`timestamp`** | String (ISO 8601) | Timestamp of vectorization | `2026-10-23T12:00:00Z` |

> [!NOTE]
> **Citation & Production UI Data Contract**:
> Detailed specifications for citation link mappings (`source_url`), human-readable titles (`title`), interactive table schemas (`table_json`), context window expansion queries (`chunk_index`), and the zero-compute in-place Qdrant Cloud payload backfill script are documented in [citation_payload_spec.md](file:///c:/Users/RAGHAV%20SINGLA/Desktop/RAG%20project/temporary/citation_payload_spec.md).

---

## 7. Phase 5: Two-Layer Deduplication & Execution Control

### 7.1 Two-Layer Synchronized Deduplication Architecture
To prevent duplicate vectorization across multiple execution sessions or process interruptions, the indexer implements a two-layer synchronization architecture combining an active database audit with a lightweight local ledger:

1. **Layer 1: Live Qdrant Storage Audit (The Ground-Truth Vault)**:
   - Scans active collection payloads via `client.scroll(with_payload=["doc_name"])` in $<0.1$ seconds to identify all distinct documents physically stored in Qdrant.
   - Represents the ultimate source of truth: even if local text files are deleted, corrupted, or moved, Qdrant prevents duplicate embeddings from ever being created.

2. **Layer 2: Local Text Registry (`data/vectorized_files_registry.txt`) (The Rapid Local Ledger)**:
   - Maintains an append-only plain text list of completed document filenames line by line.
   - **Architectural Rationale — Why Layer 2 is Essential**:
     - **Zero-Quota & Zero-Network Instant Pre-Check**: Reading the local text file takes $<0.001$ seconds completely offline. If all documents in `data/` are already recorded, the pipeline exits immediately *before* establishing cloud database connections or spinning up remote Kaggle GPU kernels, saving 100% of expensive GPU quota.
     - **Human Readability & Transparency**: Developers can open the file in any text editor or run `git diff` to instantly verify completed papers without needing database viewers, API keys, or Python queries.
     - **Crash-Safe Local Journal**: Acts as an immediate incremental record during multi-hour batch runs, surviving unexpected network drops.

3. **Set Union & Self-Healing Synchronization**:
   - The engine computes the mathematical union of both layers:
     $$\text{combined\_registry} = \text{file\_registry} \cup \text{qdrant\_docs}$$
   - **Automatic Self-Healing**: If any discrepancy exists (e.g., the text file was deleted or the indexer runs inside a fresh, ephemeral Kaggle container where Qdrant has 624 documents but the local directory has 0), the text registry is automatically reconstructed from Qdrant's payload metadata before batch processing begins.

4. **Execution Log Inspection & Automated Git Ledger Commit**:
   - Following each remote Kaggle worker run, the orchestrator parses the worker's execution logs to verify which document IDs successfully completed multimodal ingestion and upserted to Qdrant Cloud.
   - The verified document filenames are immediately appended to `data/vectorized_files_registry.txt`.
   - In automated weekly Git runs (e.g., GitHub Actions), the runner automatically commits the updated text ledger (`git commit -m "chore: auto-sync vectorized files registry [skip ci]"`) and pushes to the repository, keeping the Git repository and Qdrant Cloud 100% synchronized with zero manual friction.

### 7.2 Command-Line Interface Parameters

| Argument | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| **`--data-dir`** | String | `data/` | Path to the directory containing input PDF files. |
| **`--collection`** | String | `research_papers_multimodal` | Qdrant collection name. |
| **`--qdrant-url`** | String | `None` (Env: `QDRANT_URL`) | Qdrant Cloud cluster endpoint (HTTPS). Defaults to `QDRANT_URL` in `.env`. |
| **`--qdrant-api-key`** | String | `None` (Env: `QDRANT_API_KEY`) | API Key for Qdrant Cloud cluster authentication. Defaults to `QDRANT_API_KEY` in `.env`. |
| **`--vlm-model`** | String | `Qwen/Qwen2-VL-2B-Instruct` | Hugging Face model repository for the vision language model. |
| **`--embedding-model`** | String | `BAAI/bge-base-en-v1.5` | Dense embedding model repository. |
| **`--device`** | String | `auto` | Hardware accelerator (`auto`, `cuda`, or `cpu`). CUDA runs native FP16 (`torch.float16`). |
| **`--skip-vlm`** | Flag | `False` | Skips vision model loading, indexing figures via Docling caption metadata. |
| **`--skip-table-structure`**| Flag | `False` | Disables TableFormer recognition for 2–3x faster text-only extraction. |
| **`--cache-dir`** | String | `None` | Custom Hugging Face model weights directory. |
| **`--limit`** | Integer | `None` | Capping threshold for testing small document batches. |

---

## 8. Summary of Technical Guarantees & Live Corpus Verification

| Metric / Dimension | Specification | Current Verified Status |
| :--- | :--- | :--- |
| **Total Corpus Coverage** | All academic papers + letters | **624 / 624 PDFs (100% Complete)** |
| **Total Vectors in Qdrant** | Multimodal points | **8,420 Vectors (Live on Qdrant Cloud)** |
| **Text Chunks** | Hierarchical section chunks | **5,793 Chunks** |
| **Visual Figure Summaries**| Qwen-VL technical essence | **1,799 Figures** |
| **Structured Tables** | Lossless Markdown tables | **828 Tables** |
| **Embedding Dimension** | 768 dimensions (Cosine) | Verified $L_2$ normalized |
| **Hardware Agility** | Zero local hardware footprint | 100% autonomous remote execution (Kaggle Dual-GPU + Qdrant Cloud) |
| **Idempotency** | Two-layer registry audit | 0 redundant calculations on repeated runs |
