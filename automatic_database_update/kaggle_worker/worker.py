"""
================================================================================
  Kaggle Dual-GPU Autonomous Indexing Engine (Docling Multimodal RAG)
================================================================================
Architecture Specification:
- Target Environment: Kaggle 2x Nvidia Tesla T4 Dual-GPU (15-16 GB VRAM each)
- Isolated Hardware Distribution:
    * GPU 0 (cuda:0): Qwen2-VL-2B-Instruct (Native FP16) - Visual essence extraction
    * GPU 1 (cuda:1): BAAI/bge-base-en-v1.5 (Native FP16) - 768-dim dense embeddings
- Layout Decomposition: IBM Docling (TableFormer + Section AST + Visual Cropping)
- Resilient Fallback: PyPDF layout reader for unaligned table grid structures
- Storage: Direct HTTPS streaming upserts to Qdrant Cloud Managed Cluster
- Payload Schema: Compliant with multimodal_rag_pipeline.md (Sec 6.2)
================================================================================
"""

import os
import sys
import time
import uuid
import logging
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional

# ----------------------------------------------------------------------
# 1. Automated Dependency Harmony Bootstrapper
# ----------------------------------------------------------------------
REQUIRED_PACKAGES = [
    ("qdrant_client", "qdrant-client>=1.10.0"),
    ("sentence_transformers", "sentence-transformers>=3.0.0"),
    ("transformers", "transformers==4.49.0"),
    ("qwen_vl_utils", "qwen-vl-utils>=0.0.8"),
    ("pypdf", "pypdf>=4.0.0"),
    ("PIL", "pillow>=10.2.0"),
    ("docling", "docling>=2.0.0")
]

def ensure_dependencies():
    to_install = []
    for mod, pkg in REQUIRED_PACKAGES:
        try:
            __import__(mod)
        except ImportError:
            to_install.append(pkg)
            
    if to_install:
        print(f"[Bootstrapper] Installing missing dependencies: {to_install}...")
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--no-warn-script-location"] + to_install
        subprocess.run(cmd, check=True)
        print("[Bootstrapper] Dependencies installed successfully.")

ensure_dependencies()

import torch
from PIL import Image

# ----------------------------------------------------------------------
# 2. Production Logging
# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("KaggleDualGPUWorker")

# ----------------------------------------------------------------------
# 3. Environment & Qdrant Cloud Credentials
# ----------------------------------------------------------------------
def get_credentials():
    qdrant_url = None
    qdrant_api_key = None
    try:
        from kaggle_secrets import UserSecretsClient
        user_secrets = UserSecretsClient()
        qdrant_url = user_secrets.get_secret("QDRANT_URL")
        qdrant_api_key = user_secrets.get_secret("QDRANT_API_KEY")
        logger.info("Loaded Qdrant credentials from Kaggle User Secrets.")
    except Exception:
        logger.info("Kaggle User Secrets not found. Checking OS environment variables / cluster defaults.")
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_api_key = os.getenv("QDRANT_API_KEY")

    # Cluster fallback
    if not qdrant_url:
        qdrant_url = "https://6e4b28a9-ce80-416a-946f-fd5ca5b54397.us-east-1-1.aws.cloud.qdrant.io"
    if not qdrant_api_key:
        qdrant_api_key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIiwic3ViamVjdCI6ImFwaS1rZXk6MzcxOTU0M2EtNzAzYi00Y2Y1LWJkNTItMjVjN2I1MTNjZmIxIn0.UZynI2NpA0oBrdImgD3RCts-uI9vydfWlPx59oOXHgA"

    return qdrant_url, qdrant_api_key

COLLECTION_NAME = "research_papers_multimodal"

# Known unaligned PDFs (Document 386 case study: dropped cells triggering C++ segfault)
KNOWN_UNALIGNED_TABLE_PDFS = {
    "AutomatedCoronaryCalciumScoringUsingDeepLearningWithMulticenterExternalValidation.pdf",
    "Automated_coronary_calcium_scoring_using_deep_learning_with_multicenter_external_validation.pdf"
}

# ----------------------------------------------------------------------
# 4. Asymmetric Hardware Topology Allocator
# ----------------------------------------------------------------------
def resolve_hardware_topology():
    if not torch.cuda.is_available():
        logger.warning("No CUDA GPUs detected. Running in CPU fallback mode.")
        return torch.device("cpu"), torch.device("cpu")
        
    gpu_count = torch.cuda.device_count()
    logger.info(f"Hardware Topology: Detected {gpu_count} CUDA GPU(s).")
    
    if gpu_count >= 2:
        vlm_device = torch.device("cuda:0")
        embed_device = torch.device("cuda:1")
        logger.info(
            f"Kaggle Dual-GPU Distribution Active:\n"
            f"  - GPU 0 ({torch.cuda.get_device_name(0)}): Dedicated to Qwen2-VL-2B (Native FP16)\n"
            f"  - GPU 1 ({torch.cuda.get_device_name(1)}): Dedicated to BGE-base Embeddings (Native FP16)"
        )
    else:
        vlm_device = torch.device("cuda:0")
        embed_device = torch.device("cuda:0")
        logger.info(f"Single-GPU Mode: Both models assigned to {torch.cuda.get_device_name(0)} (cuda:0).")
        
    return vlm_device, embed_device

# ----------------------------------------------------------------------
# 5. Vision Engine: Qwen2-VL-2B-Instruct (GPU 0)
# ----------------------------------------------------------------------
class KaggleVisionEngine:
    def __init__(self, device: torch.device, model_name: str = "Qwen/Qwen2-VL-2B-Instruct"):
        self.device = device
        self.model_name = model_name
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return True
        if self.device.type != "cuda":
            logger.info("VLM disabled on CPU mode (bypassing vision model loading).")
            return False

        logger.info(f"Loading {self.model_name} in native FP16 on {self.device}...")
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        min_pixels = 256 * 28 * 28
        max_pixels = 512 * 28 * 28

        self.processor = AutoProcessor.from_pretrained(
            self.model_name,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            trust_remote_code=True
        )

        try:
            self.model = Qwen2VLForConditionalGeneration.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                device_map={"": self.device.index} if self.device.type == "cuda" else None
            )
            self.model.eval()
            logger.info(f"{self.model_name} loaded successfully on {self.device}.")
            return True
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            logger.error(f"[Insufficient VRAM] Failed to load {self.model_name}: {e}. Falling back to caption metadata.")
            self.model = None
            return False

    def summarize_image(self, pil_image: Image.Image, caption: Optional[str] = None) -> str:
        if not self.load() or self.model is None:
            return caption or "Scientific figure depicting empirical evaluations or architectural schema."

        # Floor guard: dimension check to prevent smart_resize division-by-zero
        w, h = getattr(pil_image, "size", (0, 0))
        if w < 28 or h < 28:
            return caption or "Scientific figure or diagram."

        try:
            # 1. In-memory RGB conversion
            img = pil_image.convert("RGB")
            # 2. Aspect-ratio preserving 512x512 thumbnailing
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS", getattr(Image, "LANCZOS", None))
            img.thumbnail((512, 512), resample if resample else Image.BILINEAR)

            # 3. Academic RAG prompt
            prompt_text = (
                "Analyze this image extracted from a research paper.\n"
                "Your task is to describe the image accurately so that it can be retrieved and understood by a RAG system.\n"
                "Provide a comprehensive, dense summary covering: type of visual, title, labels, units, main trends, and technical formulas.\n"
                "Keep the description concise, factual, and information-dense without conversational filler."
            )

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt_text}
                    ]
                }
            ]

            from qwen_vl_utils import process_vision_info
            text_prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            ).to(self.device)

            # Deterministic greedy decoding
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=256,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None
                )

            trimmed_ids = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            summary = self.processor.batch_decode(
                trimmed_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
            return summary.strip()
        except Exception as e:
            logger.warning(f"Vision inference error: {e}. Falling back to caption.")
            return caption or "Scientific figure depicting empirical evaluations or architectural schema."

# ----------------------------------------------------------------------
# 6. Embedding Engine: BAAI/bge-base-en-v1.5 (GPU 1)
# ----------------------------------------------------------------------
class KaggleEmbeddingEngine:
    def __init__(self, device: torch.device, model_name: str = "BAAI/bge-base-en-v1.5"):
        self.device = device
        self.model_name = model_name
        self.embedder = None

    def load(self):
        if self.embedder is not None:
            return
        logger.info(f"Loading {self.model_name} in native FP16 on {self.device}...")
        from sentence_transformers import SentenceTransformer
        self.embedder = SentenceTransformer(self.model_name, device=str(self.device))
        if self.device.type == "cuda":
            self.embedder.half()
        logger.info(f"{self.model_name} loaded successfully on {self.device}.")

    def encode(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        self.load()
        with torch.no_grad():
            vectors = self.embedder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True
            )
        return vectors.tolist()

# ----------------------------------------------------------------------
# 7. Document Parser: IBM Docling + PyPDF Fallback
# ----------------------------------------------------------------------
class KaggleDocumentParser:
    def __init__(self):
        try:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.pipeline_options import PdfPipelineOptions
            from docling.datamodel.base_models import InputFormat

            pipeline_options = PdfPipelineOptions()
            pipeline_options.do_table_structure = True
            pipeline_options.do_ocr = False
            pipeline_options.generate_picture_images = True

            self.converter = DocumentConverter(
                format_options={
                    InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
                }
            )
            self.has_docling = True
            logger.info("IBM Docling DocumentConverter initialized.")
        except Exception as e:
            self.has_docling = False
            logger.warning(f"Docling initialization notice: {e}. PyPDF fallback parser active.")

    def _fallback_parse(self, pdf_path: Path, doc_name: str) -> List[Dict[str, Any]]:
        items = []
        try:
            import pypdf
            reader = pypdf.PdfReader(str(pdf_path))
            for page_idx, page in enumerate(reader.pages):
                txt = page.extract_text() or ""
                if len(txt.strip()) > 50:
                    items.append({
                        "type": "text",
                        "heading": f"Page {page_idx + 1}",
                        "content": f"[{doc_name}] > [Page {page_idx + 1}]\n{txt.strip()}",
                        "page_no": page_idx + 1
                    })
        except Exception as e:
            logger.error(f"Fallback parse failed for {doc_name}: {e}")
        return items

    def parse(self, pdf_path: Path) -> List[Dict[str, Any]]:
        doc_name = pdf_path.name
        if doc_name in KNOWN_UNALIGNED_TABLE_PDFS or not self.has_docling:
            logger.info(f"Routing {doc_name} to safe-mode layout parser.")
            return self._fallback_parse(pdf_path, doc_name)

        items = []
        try:
            result = self.converter.convert(pdf_path)
            doc = result.document

            # 1. Lossless Table Serialization
            for idx, table in enumerate(doc.tables):
                try:
                    try:
                        md_table = table.export_to_markdown(doc=doc)
                    except TypeError:
                        md_table = table.export_to_markdown()
                        
                    caption = getattr(table, "caption", "") or f"Table {idx + 1}"
                    if md_table and len(md_table.strip()) > 10:
                        items.append({
                            "type": "table",
                            "heading": f"Table: {caption}",
                            "content": f"### {caption}\n\n{md_table}",
                            "page_no": getattr(table, "page_no", 1)
                        })
                except Exception:
                    pass

            # 2. Visual Picture Isolation (Sub-patch pre-filter: w, h >= 64px)
            for idx, picture in enumerate(doc.pictures):
                try:
                    caption = getattr(picture, "caption", "") or f"Figure {idx + 1}"
                    pil_img = picture.get_image(doc)
                    if pil_img:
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

            # 3. Hierarchical Text Sections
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

            return items
        except Exception as e:
            logger.warning(f"Docling conversion exception on {doc_name}: {e}. Falling back to safe-mode parser.")
            return self._fallback_parse(pdf_path, doc_name)

# ----------------------------------------------------------------------
# 8. Main Execution Controller
# ----------------------------------------------------------------------
def main():
    logger.info("================================================================================")
    logger.info("  Starting Kaggle Dual-GPU Remote Indexing Worker")
    logger.info("================================================================================")

    vlm_device, embed_device = resolve_hardware_topology()

    # Retrieve and validate Qdrant credentials
    qdrant_url, qdrant_api_key = get_credentials()
    if not qdrant_url or not qdrant_api_key:
        logger.error("[FATAL] QDRANT_URL or QDRANT_API_KEY missing. Add them to Kaggle User Secrets.")
        sys.exit(1)

    from qdrant_client import QdrantClient
    from qdrant_client.models import PointStruct

    client = QdrantClient(url=qdrant_url, api_key=qdrant_api_key)
    collection_info = client.get_collection(COLLECTION_NAME)
    logger.info(f"Connected to Qdrant Cloud. Live collection points count: {collection_info.points_count}")

    # Audit indexed documents in live collection
    indexed_docs = set()
    next_offset = None
    while True:
        records, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=250,
            offset=next_offset,
            with_payload=["doc_name"]
        )
        for r in records:
            if r.payload and "doc_name" in r.payload:
                indexed_docs.add(r.payload["doc_name"])
        if next_offset is None:
            break

    logger.info(f"Audit Complete: Found {len(indexed_docs)} distinct documents indexed in Qdrant Cloud.")

    # Search for pending PDF files
    candidate_paths = [
        Path("/kaggle/input"),
        Path("./data"),
        Path("/tmp/input_pdfs"),
        Path("./")
    ]
    
    found_pdfs = []
    for base in candidate_paths:
        if base.exists():
            found_pdfs.extend(list(base.glob("*.pdf")))
            found_pdfs.extend(list(base.glob("**/*.pdf")))

    # Deduplicate candidate files
    unique_pdfs = {}
    for p in found_pdfs:
        if p.name not in unique_pdfs:
            unique_pdfs[p.name] = p

    pending_pdfs = [p for name, p in unique_pdfs.items() if name not in indexed_docs]
    logger.info(f"Discovered {len(unique_pdfs)} total PDF(s) | Pending Vectorization: {len(pending_pdfs)} PDF(s).")

    if not pending_pdfs:
        logger.info("[SUCCESS] All discovered documents are already vectorized in Qdrant Cloud.")
        logger.info("Kaggle Dual-GPU worker verified successfully. Exiting cleanly (0 quota wasted).")
        return

    # Initialize Models & Parser
    parser = KaggleDocumentParser()
    vlm = KaggleVisionEngine(device=vlm_device)
    embedder = KaggleEmbeddingEngine(device=embed_device)

    total_upserted = 0
    for idx, pdf_path in enumerate(pending_pdfs):
        doc_name = pdf_path.name
        doc_type = "editorial_letter" if (doc_name.startswith("Andrew_Ng_Letter_") or "letter" in doc_name.lower()) else "research_paper"
        logger.info(f"[{idx + 1:03d}/{len(pending_pdfs):03d}] Ingesting {doc_type}: {doc_name[:65]}...")

        items = parser.parse(pdf_path)
        if not items:
            logger.warning(f"  [Empty] No extractable sections found for {doc_name}. Skipping.")
            continue

        texts_to_embed = []
        payloads = []

        for item in items:
            itype = item["type"]
            heading = item.get("heading", "Section")
            page_no = item.get("page_no", 1)

            if itype == "text" or itype == "table":
                content = item["content"]
            elif itype == "figure":
                caption = item.get("caption", "")
                pil_img = item.get("image")
                if pil_img and vlm_device.type == "cuda":
                    summary = vlm.summarize_image(pil_img, caption=caption)
                else:
                    summary = caption or "Scientific figure depicting empirical evaluations or architectural schema."
                content = f"[{doc_name}] > [Figure: {caption}]\n{summary}"
            else:
                continue

            texts_to_embed.append(content)
            # Universal Payload Schema (Specification Section 6.2)
            payloads.append({
                "doc_name": doc_name,
                "doc_type": doc_type,
                "modality": itype,
                "heading": heading,
                "page_number": page_no,
                "content": content,
                "char_length": len(content),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            })

        # Batch embed on GPU 1
        vectors = embedder.encode(texts_to_embed, batch_size=32)

        # Batch upsert to Qdrant Cloud
        points = [
            PointStruct(id=str(uuid.uuid4()), vector=v, payload=p)
            for v, p in zip(vectors, payloads)
        ]
        client.upsert(collection_name=COLLECTION_NAME, points=points)
        total_upserted += len(points)
        logger.info(f"  [Upserted] {len(points)} vector point(s) streamed to Qdrant Cloud.")

        # Inter-document cache reclamation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    logger.info("================================================================================")
    logger.info(f"  Kaggle Remote Indexing Job Finished! Total Points Upserted: {total_upserted}")
    logger.info("================================================================================")

if __name__ == "__main__":
    main()
