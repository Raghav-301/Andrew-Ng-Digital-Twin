"""
Kaggle Dual-GPU Remote Worker for Docling Multimodal RAG
Target Hardware: 2x Nvidia Tesla T4 (Isolated Asymmetric Allocation)
- GPU 0 (cuda:0): Qwen2-VL-2B-Instruct (Vision essence extraction)
- GPU 1 (cuda:1): BAAI/bge-base-en-v1.5 (Dense vector encoding)
Direct HTTPS Upsert to Qdrant Cloud Managed Cluster
"""

import os
import sys
import time
import logging
from pathlib import Path
import torch

# 1. Setup Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("KaggleDualGPUWorker")

# 2. Retrieve Secrets from Kaggle Environment
try:
    from kaggle_secrets import UserSecretsClient
    user_secrets = UserSecretsClient()
    QDRANT_URL = user_secrets.get_secret("QDRANT_URL")
    QDRANT_API_KEY = user_secrets.get_secret("QDRANT_API_KEY")
    logger.info("Successfully retrieved QDRANT_URL and QDRANT_API_KEY from Kaggle User Secrets.")
except Exception as e:
    logger.warning(f"Could not load from Kaggle User Secrets: {e}. Falling back to environment variables.")
    QDRANT_URL = os.getenv("QDRANT_URL")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

COLLECTION_NAME = "research_papers_multimodal"

# 3. Detect and Assign Hardware Topology
def setup_hardware():
    if not torch.cuda.is_available():
        logger.warning("CUDA is not available. Running on CPU mode.")
        return torch.device("cpu"), torch.device("cpu")
    
    gpu_count = torch.cuda.device_count()
    logger.info(f"Detected {gpu_count} CUDA GPU(s).")
    
    if gpu_count >= 2:
        vlm_device = torch.device("cuda:0")
        embed_device = torch.device("cuda:1")
        logger.info(
            f"Kaggle Dual-GPU Acceleration Active:\n"
            f"  - GPU 0 ({torch.cuda.get_device_name(0)}): Dedicated to Qwen2-VL (FP16)\n"
            f"  - GPU 1 ({torch.cuda.get_device_name(1)}): Dedicated to BGE Embeddings (FP16)"
        )
    else:
        vlm_device = torch.device("cuda:0")
        embed_device = torch.device("cuda:0")
        logger.info(f"Single-GPU Mode: Both models assigned to {torch.cuda.get_device_name(0)} (cuda:0).")
        
    return vlm_device, embed_device

# 4. Main Entrypoint
def main():
    logger.info("=== Starting Kaggle Dual-GPU Multimodal Indexing Job ===")
    vlm_device, embed_device = setup_hardware()
    
    # Verify Qdrant Cloud Connection
    if not QDRANT_URL or not QDRANT_API_KEY:
        logger.error("Missing QDRANT_URL or QDRANT_API_KEY. Exiting.")
        sys.exit(1)
        
    from qdrant_client import QdrantClient
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    collection_info = client.get_collection(COLLECTION_NAME)
    logger.info(f"Connected to Qdrant Cloud! Collection points count: {collection_info.points_count}")
    
    # -------------------------------------------------------------
    # APPEND YOUR DOCUMENT PROCESSING & INGESTION LOGIC BELOW
    # -------------------------------------------------------------
    logger.info("Ready for multimodal batch processing...")
    
    # Example:
    # 1. Download / receive pending PDFs into /tmp/
    # 2. Run Docling layout decomposition
    # 3. Process visual crops on vlm_device (GPU 0)
    # 4. Batch embed text/tables on embed_device (GPU 1)
    # 5. Direct HTTPS batch upsert to Qdrant Cloud
    # 6. Flush /tmp/ and release memory
    
    # Inter-document memory release
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("=== Kaggle Remote Indexing Job Completed Successfully ===")

if __name__ == "__main__":
    main()
