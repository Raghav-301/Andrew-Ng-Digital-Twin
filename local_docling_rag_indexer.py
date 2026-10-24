"""
================================================================================
  Local Docling Multimodal RAG Indexer (GPU-Accelerated)
================================================================================
Processes all 624 documents (academic research papers and Andrew Ng letters)
from the 'data/' repository using:
  1. IBM Docling for structural layout parsing (sections, tables, figures).
  2. Lossless table serialization into enriched Markdown format.
  3. Qwen-VL Vision Language Model for technical figure essence extraction.
  4. BAAI/bge-base-en-v1.5 for 768-dimensional dense vector embeddings.
  5. Local Qdrant Vector Database for persistence and retrieval.
  6. Idempotent tracking via 'data/vectorized_files_registry.txt'.
================================================================================
"""

import os
import sys
import uuid
import time
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
from dotenv import load_dotenv

load_dotenv()

# Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("LocalRAGIndexer")

# Pillow Availability Check & Minimal Confirmation Logging
try:
    from PIL import Image
    logger.info("Pillow is available for in-memory image processing.")
except ImportError:
    Image = None
    logger.error("Pillow is not installed. Image-processing operations will safely fall back to caption metadata.")

# Paths & Defaults
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
VECTORIZED_REGISTRY_FILE = DATA_DIR / "vectorized_files_registry.txt"
QDRANT_STORAGE_DIR = BASE_DIR / "qdrant_storage"
COLLECTION_NAME = "research_papers_multimodal"
EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIM = 768

# Vision Prompt requested for technical figure summarization
QWEN_RAG_VISION_PROMPT = """Analyze this image extracted from a research paper.

Your task is to describe the image accurately so that it can be retrieved and understood by a Retrieval-Augmented Generation (RAG) system.

Provide a comprehensive, dense summary covering:
1. Type of visual (e.g., bar chart, scatter plot, architecture diagram, flow chart, schematic, MRI scan, confusion matrix).
2. Title, labels, legend, axis ranges, units of measurement, and key variables shown.
3. Main message, key trends, anomalies, or quantitative relationships depicted.
4. Any mathematical formulas, component names, or technical symbols present.
5. How this visual connects to the surrounding research topic.

Keep the description concise, factual, and information-dense without conversational filler."""

# ------------------------------------------------------------------------------
# 1. Hardware & GPU Detection
# ------------------------------------------------------------------------------
def get_device_and_dtype(preferred_device: str = "auto"):
    if preferred_device == "cpu":
        return torch.device("cpu"), torch.device("cpu"), torch.float32

    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        if gpu_count >= 2 and preferred_device != "cpu":
            vlm_device = torch.device("cuda:0")
            embed_device = torch.device("cuda:1")
            logger.info(
                f"[Dual-GPU Detected] Allocating Qwen-VL to cuda:0 ({torch.cuda.get_device_name(0)}) "
                f"and BGE to cuda:1 ({torch.cuda.get_device_name(1)}) for parallel throughput."
            )
        else:
            vlm_device = torch.device("cuda:0")
            embed_device = torch.device("cuda:0")
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            logger.info(f"[GPU Detected] Using CUDA device: {gpu_name} ({vram_gb:.1f} GB VRAM).")
        return vlm_device, embed_device, torch.float16
    else:
        logger.warning("[Notice] No CUDA-capable GPU found. Falling back to CPU execution.")
        return torch.device("cpu"), torch.device("cpu"), torch.float32

# ------------------------------------------------------------------------------
# 2. Registry Deduplication State
# ------------------------------------------------------------------------------
def load_vectorized_registry(registry_file: Optional[Path] = None) -> set:
    target = registry_file or VECTORIZED_REGISTRY_FILE
    if not target.exists():
        return set()
    with open(target, "r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}

def append_to_vectorized_registry(filename: str, registry_file: Optional[Path] = None):
    target = registry_file or VECTORIZED_REGISTRY_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as f:
        f.write(filename + "\n")

def save_vectorized_registry(registry_file: Path, doc_names: set):
    registry_file.parent.mkdir(parents=True, exist_ok=True)
    sorted_docs = sorted(list(doc_names))
    with open(registry_file, "w", encoding="utf-8") as f:
        for name in sorted_docs:
            f.write(name + "\n")

# ------------------------------------------------------------------------------
# 3. Model Wrappers (Lazy-Loaded to Optimize VRAM)
# ------------------------------------------------------------------------------
class BGEEmbeddingEngine:
    """Handles text, table, and figure summary embeddings via BAAI/bge-base-en-v1.5."""
    def __init__(self, model_name: str, device: torch.device):
        # On GPUs with <= 6.5 GB VRAM (like RTX 3050 6GB), running BGE on CPU reserves all GPU VRAM for Qwen-VL
        if device.type == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb <= 6.5:
                embed_device = "cpu"
                logger.info(f"Running BGE Embedding Model ({model_name}) on CPU to reserve all {vram_gb:.1f} GB GPU VRAM for Qwen-VL.")
            else:
                embed_device = str(device)
                logger.info(f"Loading BGE Embedding Model ({model_name}) on {device}...")
        else:
            embed_device = "cpu"
            logger.info(f"Loading BGE Embedding Model ({model_name}) on CPU...")

        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=embed_device)
        logger.info("BGE Embedding Engine initialized successfully (768 dimensions).")

    def encode(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        if not texts:
            return []
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True
        )
        return embeddings.tolist()

class QwenVisionEngine:
    """Handles image essence extraction via Qwen2-VL with native FP16 on single GPU."""
    def __init__(self, model_name: str, device: torch.device, dtype: torch.dtype = torch.float16, cache_dir: Optional[str] = None, skip_vlm: bool = False):
        self.device = device
        self.model_name = model_name
        self.model = None
        self.processor = None
        self.dtype = dtype
        self.cache_dir = cache_dir
        self.skip_vlm = skip_vlm
        self.failed = skip_vlm

    def _ensure_loaded(self) -> bool:
        if self.failed:
            return False
        if self.model is None:
            try:
                from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

                # Bound visual tokens between 256 and 512 to keep inference VRAM overhead under control
                min_pixels = 256 * 28 * 28
                max_pixels = 512 * 28 * 28
                logger.info(f"Loading Qwen-VL Processor ({self.model_name}) with bounded visual tokens ({min_pixels}-{max_pixels})...")
                self.processor = AutoProcessor.from_pretrained(
                    self.model_name,
                    min_pixels=min_pixels,
                    max_pixels=max_pixels,
                    trust_remote_code=True,
                    cache_dir=self.cache_dir
                )
                
                kwargs = {
                    "cache_dir": self.cache_dir,
                    "torch_dtype": torch.float16 if self.device.type == "cuda" else torch.float32
                }

                if self.device.type == "cuda":
                    # Target single primary GPU; no multi-GPU sharding or 4-bit quantization
                    kwargs["device_map"] = {"": self.device.index if self.device.index is not None else 0}
                    logger.info(f"Loading Qwen-VL in native FP16 precision directly on single GPU ({self.device})...")
                else:
                    kwargs["device_map"] = None

                self.model = Qwen2VLForConditionalGeneration.from_pretrained(self.model_name, **kwargs)
                if self.device.type == "cpu":
                    self.model.to("cpu")
                self.model.eval()
                logger.info(f"Qwen-VL Vision Model loaded and ready in native FP16 on {self.device}.")
                return True
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower():
                    logger.error(
                        f"[VRAM Insufficient Error] Insufficient GPU memory to load {self.model_name} in native FP16: {e}. "
                        "4-bit quantization is disabled. Aborting vision model loading and falling back to caption metadata."
                    )
                else:
                    logger.error(f"[VLM Loading Error] Failed to load Qwen-VL ({e}). Falling back to caption metadata.")
                self.failed = True
                return False
            except Exception as e:
                logger.error(f"[VLM Loading Error] Unexpected error loading Qwen-VL ({e}). Falling back to caption metadata.")
                self.failed = True
                return False
        return True

    def summarize_image(self, image: Any, caption: Optional[str] = None) -> str:
        if not self._ensure_loaded():
            return caption or "Scientific figure depicting empirical evaluations or architectural schema."

        # Handle Pillow availability correctly
        if Image is None:
            logger.error("Pillow is not available; cannot preprocess image in memory. Using safe fallback to caption.")
            return caption or "Scientific figure depicting empirical evaluations or architectural schema."

        if not hasattr(image, "convert"):
            logger.warning("Extracted image object is not a valid PIL Image. Using safe fallback to caption.")
            return caption or "Scientific figure depicting empirical evaluations or architectural schema."

        try:
            # Check minimum dimensions to satisfy Qwen2-VL patch factor (factor=28: 14x2)
            w, h = getattr(image, "size", (0, 0))
            if w < 28 or h < 28:
                return caption or "Scientific figure or diagram."

            # 1. Convert extracted images to RGB in-memory
            img = image.convert("RGB")
            orig_w, orig_h = img.size

            # 2. Resize images to fit within 512 x 512 pixels preserving aspect ratio with LANCZOS
            max_size = (512, 512)
            resample_filter = getattr(getattr(Image, "Resampling", Image), "LANCZOS", getattr(Image, "LANCZOS", None))
            if resample_filter is not None:
                img.thumbnail(max_size, resample_filter)
            else:
                img.thumbnail(max_size)

            # 4. Kept strictly in memory without saving intermediate images to disk
            # 5. Minimal logging to confirm conversion and resizing executed
            logger.debug(f"Pillow in-memory processing executed: converted to RGB, resized from {orig_w}x{orig_h} to {img.width}x{img.height}.")

            prompt_text = QWEN_RAG_VISION_PROMPT
            if caption:
                prompt_text += f"\n\nContext / Caption from paper: '{caption}'"

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt_text}
                    ]
                }
            ]

            text_input = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            
            try:
                from qwen_vl_utils import process_vision_info
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[text_input],
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt"
                ).to(self.device)
            except Exception:
                inputs = self.processor(
                    text=[text_input],
                    images=[img],
                    padding=True,
                    return_tensors="pt"
                ).to(self.device)

            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None
                )
            
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            summary = self.processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True
            )[0].strip()

            return summary
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if "out of memory" in str(e).lower():
                logger.error(
                    f"[VRAM Insufficient Error during Inference] GPU out of memory during vision inference: {e}. "
                    "4-bit quantization is disabled. Returning caption metadata fallback."
                )
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                logger.warning(f"Error extracting visual essence via Qwen-VL: {e}")
            return caption or "Scientific figure illustrating model architecture, empirical results, or data distributions."
        except Exception as e:
            logger.warning(f"Error extracting visual essence via Qwen-VL: {e}")
            return caption or "Scientific figure illustrating model architecture, empirical results, or data distributions."

# ------------------------------------------------------------------------------
# 4. Docling Document Decomposer
# ------------------------------------------------------------------------------
class DoclingDecomposer:
    """Parses PDFs into section chunks, markdown tables, and cropped figures."""
    def __init__(self, do_table_structure: bool = True):
        self.do_table_structure = do_table_structure
        try:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.base_models import InputFormat
            from docling.datamodel.pipeline_options import PdfPipelineOptions

            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_ocr = False # Fast text extraction
            pipeline_options.do_table_structure = do_table_structure
            pipeline_options.generate_picture_images = True

            self.converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                }
            )
            self.has_docling = True
            logger.info("IBM Docling layout converter initialized.")
        except ImportError:
            self.has_docling = False
            logger.warning("IBM Docling library not found. Falling back to PyPDF/pdfplumber text extraction.")

    def _parse_fallback(self, pdf_path: Path, doc_name: str) -> List[Dict[str, Any]]:
        items = []
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(pdf_path))
            for page_idx, page in enumerate(reader.pages):
                txt = page.extract_text()
                if txt and len(txt.strip()) > 80:
                    items.append({
                        "type": "text",
                        "heading": f"Section (Page {page_idx + 1})",
                        "content": f"[{doc_name}] > [Page {page_idx + 1}]\n{txt.strip()}",
                        "page_no": page_idx + 1
                    })
        except Exception as e:
            logger.error(f"Fallback reader failed on {pdf_path.name}: {e}")
        return items

    def parse_document(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """Returns structured items: [{'type': 'text'|'table'|'figure', 'heading': ..., 'content': ..., 'image': ...}]"""
        doc_name = pdf_path.stem

        # Known PDF files with unaligned/corrupted grid cell structures that crash Docling's native C++ TableFormer
        KNOWN_UNALIGNED_TABLE_PDFS = {
            "Automated_coronary_calcium_scoring_using_deep_learning_with_multicenter_external_validation.pdf"
        }
        if pdf_path.name in KNOWN_UNALIGNED_TABLE_PDFS:
            logger.warning(f"        [Docling Safe Mode] Detected unaligned table cell bands in '{pdf_path.name}'. Routing to resilient layout reader to prevent C++ TableFormer crash.")
            return self._parse_fallback(pdf_path, doc_name)

        items = []
        if self.has_docling:
            try:
                conv_result = self.converter.convert(pdf_path)
                doc = conv_result.document

                # 1. Extract Tables in Lossless Markdown format
                for tbl_idx, table in enumerate(doc.tables):
                    try:
                        try:
                            md_table = table.export_to_markdown(doc=doc)
                        except TypeError:
                            md_table = table.export_to_markdown()
                        caption = getattr(table, "caption", "") or f"Table {tbl_idx + 1}"
                        if md_table and len(md_table.strip()) > 10:
                            items.append({
                                "type": "table",
                                "heading": f"Table: {caption}",
                                "content": f"### {caption}\n\n{md_table}",
                                "page_no": getattr(table, "page_no", 1),
                                "caption": caption
                            })
                    except Exception:
                        pass

                # 2. Extract Pictures / Figures
                for pic_idx, picture in enumerate(doc.pictures):
                    try:
                        caption = getattr(picture, "caption", "") or f"Figure {pic_idx + 1}"
                        pil_img = picture.get_image(doc)
                        if pil_img:
                            # Filter out tiny dummy raster masks, bullets, and LaTeX artifacts (< 64x64)
                            w, h = getattr(pil_img, "size", (0, 0))
                            if w >= 64 and h >= 64:
                                items.append({
                                    "type": "figure",
                                    "heading": f"Figure: {caption}",
                                    "image": pil_img,
                                    "page_no": getattr(picture, "page_no", 1),
                                    "caption": caption
                                })
                    except Exception:
                        pass

                # 3. Extract Hierarchical Text Sections
                # Walk markdown or document elements
                full_md = doc.export_to_markdown()
                lines = full_md.split("\n")
                current_heading = "Introduction / Overview"
                current_chunk = []

                for line in lines:
                    if line.startswith("#"):
                        if current_chunk:
                            text_block = "\n".join(current_chunk).strip()
                            if len(text_block) > 50:
                                items.append({
                                    "type": "text",
                                    "heading": current_heading,
                                    "content": f"[{doc_name}] > [{current_heading}]\n{text_block}",
                                    "page_no": 1
                                })
                            current_chunk = []
                        current_heading = line.lstrip("#").strip()
                    else:
                        current_chunk.append(line)

                if current_chunk:
                    text_block = "\n".join(current_chunk).strip()
                    if len(text_block) > 50:
                        items.append({
                            "type": "text",
                            "heading": current_heading,
                            "content": f"[{doc_name}] > [{current_heading}]\n{text_block}",
                            "page_no": 1
                        })

                if items:
                    return items
            except Exception as e:
                logger.warning(f"Docling parsing exception on {pdf_path.name}: {e}. Using fallback reader.")

        return self._parse_fallback(pdf_path, doc_name)

# ------------------------------------------------------------------------------
# 5. Qdrant Vector Storage Manager
# ------------------------------------------------------------------------------
class QdrantStorageManager:
    """Manages connection, collection schema, and point batch upserts in Qdrant."""
    def __init__(self, collection_name: str, dim: int = 768, storage_path: Optional[Path] = None, url: Optional[str] = None, api_key: Optional[str] = None):
        from qdrant_client import QdrantClient
        from qdrant_client.models import VectorParams, Distance

        self.collection_name = collection_name
        self.dim = dim

        target_url = url or os.environ.get("QDRANT_URL")
        target_api_key = api_key or os.environ.get("QDRANT_API_KEY")

        if target_url:
            logger.info(f"Connecting to Qdrant Cloud/Server at: {target_url}")
            self.client = QdrantClient(url=target_url, api_key=target_api_key)
        else:
            storage_path = storage_path or QDRANT_STORAGE_DIR
            storage_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Initializing local embedded Qdrant database at: {storage_path}")
            self.client = QdrantClient(path=str(storage_path))

        # Ensure Collection Exists
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            logger.info(f"Creating Qdrant collection '{self.collection_name}' with {dim}-dim COSINE distance...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE)
            )
        else:
            logger.info(f"Connected to existing Qdrant collection: '{self.collection_name}'.")

    def upsert_batch(self, points: List[Dict[str, Any]]):
        if not points:
            return
        from qdrant_client.models import PointStruct

        qdrant_points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=p["vector"],
                payload=p["payload"]
            )
            for p in points
        ]
        self.client.upsert(
            collection_name=self.collection_name,
            points=qdrant_points
        )

    def get_indexed_document_names(self) -> set:
        """Scans Qdrant collection payloads to find all distinct doc_names already indexed."""
        indexed_docs = set()
        try:
            offset = None
            while True:
                records, next_offset = self.client.scroll(
                    collection_name=self.collection_name,
                    offset=offset,
                    limit=1000,
                    with_payload=["doc_name"],
                    with_vectors=False
                )
                for r in records:
                    if r.payload and "doc_name" in r.payload:
                        indexed_docs.add(r.payload["doc_name"])
                if next_offset is None:
                    break
                offset = next_offset
        except Exception as e:
            logger.warning(f"Could not retrieve indexed documents directly from Qdrant: {e}")
        return indexed_docs

    def close(self):
        """Cleanly releases storage and lock file prior to Python interpreter shutdown."""
        try:
            if hasattr(self, "client") and self.client:
                self.client.close()
        except Exception:
            pass

# ------------------------------------------------------------------------------
# 6. Main Orchestrator Loop
# ------------------------------------------------------------------------------
def run_indexing(
    data_dir: Path = DATA_DIR,
    collection_name: str = COLLECTION_NAME,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    vlm_model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
    preferred_device: str = "auto",
    qdrant_url: Optional[str] = None,
    qdrant_api_key: Optional[str] = None,
    limit: Optional[int] = None,
    cache_dir: Optional[str] = None,
    skip_vlm: bool = False,
    skip_table_structure: bool = False
):
    vlm_device, embed_device, dtype = get_device_and_dtype(preferred_device)
    
    # Check data folder
    if not data_dir.exists():
        logger.error(f"Data directory '{data_dir}' does not exist.")
        return

    all_pdfs = sorted(list(data_dir.glob("*.pdf")))
    total_docs = len(all_pdfs)
    logger.info(f"Found {total_docs} PDF documents inside '{data_dir}'.")

    # 1. Initialize Qdrant Storage First for Deduplication Audit
    qdrant = QdrantStorageManager(collection_name=collection_name, dim=EMBEDDING_DIM, url=qdrant_url, api_key=qdrant_api_key)

    # 2. Bulletproof Deduplication: Registry File + Live Qdrant Storage Audit
    registry_file = data_dir / "vectorized_files_registry.txt"
    file_registry = load_vectorized_registry(registry_file)
    qdrant_docs = qdrant.get_indexed_document_names()
    combined_registry = file_registry.union(qdrant_docs)

    logger.info(f"[Registry Audit] {len(file_registry)} documents listed in '{registry_file.name}'.")
    logger.info(f"[Qdrant Audit]   {len(qdrant_docs)} documents actively indexed in Qdrant collection.")
    logger.info(f"[Deduplication]  Total unique completed documents: {len(combined_registry)}")

    # Self-healing sync: Ensure text registry file contains all docs present in Qdrant
    if qdrant_docs - file_registry or not registry_file.exists():
        save_vectorized_registry(registry_file, combined_registry)
        logger.info(f"[Registry Sync]  Synchronized '{registry_file.name}' with all {len(combined_registry)} verified documents.")

    pending_pdfs = [p for p in all_pdfs if p.name not in combined_registry]
    logger.info(f"[Execution Plan] Pending documents to vectorize: {len(pending_pdfs)} (Skipping {len(combined_registry)} already embedded)")

    if not pending_pdfs:
        logger.info("All documents are already indexed in Qdrant! Exiting cleanly.")
        qdrant.close()
        return

    if limit:
        pending_pdfs = pending_pdfs[:limit]
        logger.info(f"Execution capped to {limit} documents for this run.")

    # 3. Initialize Embedding and Vision Models (Multi-GPU Partitioned)
    embedder = BGEEmbeddingEngine(model_name=embedding_model_name, device=embed_device)
    vlm = QwenVisionEngine(
        model_name=vlm_model_name,
        device=vlm_device,
        dtype=dtype,
        cache_dir=cache_dir,
        skip_vlm=skip_vlm
    )
    if not skip_vlm and vlm_device.type == "cuda":
        logger.info(f"[GPU Warmup] Pre-loading Qwen-VL Vision Model into GPU VRAM (Native FP16) on {vlm_device}...")
        vlm._ensure_loaded()
        logger.info(f"[GPU Warmup] Qwen-VL Vision Model is warm and resident in VRAM on {vlm_device}. Instant inference ready for any detected figures.")

    decomposer = DoclingDecomposer(do_table_structure=not skip_table_structure)

    total_chunks_indexed = 0
    start_time = time.time()

    logger.info("=" * 80)
    logger.info(f"Starting Vectorization Pipeline on {len(pending_pdfs)} documents...")
    if skip_vlm:
        logger.info("Vision LLM disabled (--skip-vlm). Visual figures will be indexed via Docling captions.")
    if torch.cuda.is_available():
        logger.info("NVIDIA CUDA active. Enabling proactive VRAM cache reclamation between documents.")
    logger.info("=" * 80)

    letters_registry_file = data_dir / "letters_registry.txt"
    known_letters = set()
    if letters_registry_file.exists():
        with open(letters_registry_file, "r", encoding="utf-8") as lf:
            known_letters = {line.strip() for line in lf if line.strip()}

    for doc_idx, pdf_path in enumerate(pending_pdfs, 1):
        doc_start = time.time()
        doc_name = pdf_path.name
        is_letter = (doc_name in known_letters) or doc_name.startswith("Andrew_Ng_Letter_")
        doc_type = "editorial_letter" if is_letter else "research_paper"

        logger.info(f"[{doc_idx:03d}/{len(pending_pdfs):03d}] Processing {doc_type}: {doc_name[:65]}...")

        # 1. Structural Decomposition
        parsed_items = decomposer.parse_document(pdf_path)
        if not parsed_items:
            logger.warning(f"        [Empty] No extractable chunks found for {doc_name}")
            append_to_vectorized_registry(doc_name, registry_file)
            combined_registry.add(doc_name)
            continue

        # 2. Multimodal Extraction & Qwen-VL Vision Processing
        texts_to_embed = []
        payloads = []

        for item in parsed_items:
            item_type = item["type"]
            heading = item.get("heading", "")
            page_no = item.get("page_no", 1)

            if item_type == "text":
                content = item["content"]
            elif item_type == "table":
                content = item["content"]
            elif item_type == "figure":
                caption = item.get("caption", "")
                pil_img = item.get("image")
                if pil_img and not skip_vlm and vlm_device.type == "cuda":
                    visual_summary = vlm.summarize_image(pil_img, caption=caption)
                else:
                    visual_summary = caption or "Scientific figure depicting empirical evaluations or architectural schema."
                content = f"[{doc_name}] > [Figure: {caption}]\n{visual_summary}"
            else:
                continue

            texts_to_embed.append(content)
            payloads.append({
                "doc_name": doc_name,
                "doc_type": doc_type,
                "modality": item_type,
                "heading": heading,
                "page_number": page_no,
                "content": content,
                "char_length": len(content),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            })

        # 3. Dense Embedding Generation (BGE-base-en-v1.5)
        vectors = embedder.encode(texts_to_embed, batch_size=16)

        # 4. Qdrant Batch Upsert
        points_to_upsert = [
            {"vector": vec, "payload": pay}
            for vec, pay in zip(vectors, payloads)
        ]
        qdrant.upsert_batch(points_to_upsert)

        # 5. Update Registry & In-Memory State
        append_to_vectorized_registry(doc_name, registry_file)
        combined_registry.add(doc_name)
        total_chunks_indexed += len(points_to_upsert)

        # 6. Proactive GPU VRAM cache release between document iterations
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        doc_elapsed = time.time() - doc_start
        logger.info(
            f"        [Done] Indexed {len(points_to_upsert)} chunks "
            f"({sum(1 for p in payloads if p['modality'] == 'text')} text, "
            f"{sum(1 for p in payloads if p['modality'] == 'table')} tables, "
            f"{sum(1 for p in payloads if p['modality'] == 'figure')} figures) in {doc_elapsed:.2f}s"
        )

    total_elapsed = time.time() - start_time
    logger.info("=" * 80)
    logger.info(f"Vectorization Completed!")
    logger.info(f"Total Documents Processed: {len(pending_pdfs)}")
    logger.info(f"Total Chunks Ingested:    {total_chunks_indexed}")
    logger.info(f"Total Elapsed Time:        {total_elapsed / 60:.2f} minutes")
    logger.info(f"Qdrant Storage Location:   {QDRANT_STORAGE_DIR}")
    logger.info("=" * 80)
    qdrant.close()

# ------------------------------------------------------------------------------
# CLI Parser
# ------------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Local GPU-Accelerated Docling Multimodal RAG Indexer")
    parser.add_argument("--data-dir", type=str, default=str(DATA_DIR), help="Path to PDF documents folder")
    parser.add_argument("--collection", type=str, default=COLLECTION_NAME, help="Qdrant collection name")
    parser.add_argument("--qdrant-url", type=str, default=None, help="Remote Qdrant URL (e.g. https://xyz.cloud.qdrant.io:6333 or http://localhost:6333)")
    parser.add_argument("--qdrant-api-key", type=str, default=None, help="Qdrant API Key for Qdrant Cloud authentication")
    parser.add_argument("--vlm-model", type=str, default="Qwen/Qwen2-VL-2B-Instruct", help="Hugging Face repo for Qwen-VL")
    parser.add_argument("--embedding-model", type=str, default=EMBEDDING_MODEL_NAME, help="Hugging Face repo for BGE")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Hardware acceleration device (CUDA uses native FP16)")
    parser.add_argument("--skip-vlm", action="store_true", help="Skip downloading Qwen-VL vision model (use Docling figure captions, saves 4.5 GB disk space)")
    parser.add_argument("--skip-table-structure", action="store_true", help="Skip Docling table structure recognition (runs 2-3x faster and avoids C++ TableFormer segfaults on unaligned grids)")
    parser.add_argument("--cache-dir", type=str, default=None, help="Custom folder for downloading Hugging Face models (e.g. D:\\hf_cache)")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of documents for testing")

    args = parser.parse_args()
    run_indexing(
        data_dir=Path(args.data_dir),
        collection_name=args.collection,
        embedding_model_name=args.embedding_model,
        vlm_model_name=args.vlm_model,
        preferred_device=args.device,
        qdrant_url=args.qdrant_url,
        qdrant_api_key=args.qdrant_api_key,
        limit=args.limit,
        cache_dir=args.cache_dir,
        skip_vlm=args.skip_vlm,
        skip_table_structure=args.skip_table_structure
    )
