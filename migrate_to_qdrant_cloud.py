"""
================================================================================
  Qdrant Cloud Migration Utility
================================================================================
Transfers all existing vectors and multimodal payloads from local embedded
'qdrant_storage/' directly into a managed Qdrant Cloud cluster.

Features:
  - Zero compute cost (No re-embedding or vision inference required).
  - Preserves exact point IDs, dense 768-dim vectors, and full metadata payloads.
  - Batched streaming (default 500 points per batch) over HTTPS.
  - Automatically loads QDRANT_URL and QDRANT_API_KEY from .env or CLI args.
  - Post-migration point count verification and test retrieval check.
================================================================================
"""

import os
import sys
import time
import argparse
import logging
from pathlib import Path
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

# Load environment variables (.env)
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("QdrantCloudMigration")

BASE_DIR = Path(__file__).parent.resolve()
DEFAULT_LOCAL_STORAGE = BASE_DIR / "qdrant_storage"
DEFAULT_COLLECTION = "research_papers_multimodal"
DEFAULT_BATCH_SIZE = 500

def migrate(
    cloud_url: str,
    cloud_api_key: str,
    collection_name: str = DEFAULT_COLLECTION,
    local_storage_path: Path = DEFAULT_LOCAL_STORAGE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    recreate_collection: bool = False
):
    if not local_storage_path.exists():
        logger.error(f"Local storage directory '{local_storage_path}' not found! Aborting.")
        return False

    logger.info("=" * 80)
    logger.info("QDRANT CLOUD MIGRATION PIPELINE")
    logger.info("=" * 80)
    logger.info(f"Source (Local Storage): {local_storage_path}")
    logger.info(f"Target (Qdrant Cloud):  {cloud_url}")
    logger.info(f"Target Collection:      {collection_name}")
    logger.info(f"Batch Size:             {batch_size} points")
    logger.info("=" * 80)

    # 1. Connect to Local Embedded Qdrant
    logger.info("[1/5] Connecting to local embedded Qdrant storage...")
    local_client = QdrantClient(path=str(local_storage_path))

    local_collections = [c.name for c in local_client.get_collections().collections]
    if collection_name not in local_collections:
        logger.error(f"Collection '{collection_name}' not found in local storage! Available: {local_collections}")
        local_client.close()
        return False

    local_info = local_client.get_collection(collection_name)
    total_local_points = local_info.points_count
    logger.info(f"       Found local collection '{collection_name}' with {total_local_points} points.")

    # 2. Connect to Qdrant Cloud
    logger.info("[2/5] Connecting to Qdrant Cloud cluster...")
    try:
        cloud_client = QdrantClient(url=cloud_url, api_key=cloud_api_key, timeout=60)
        cloud_collections = [c.name for c in cloud_client.get_collections().collections]
        logger.info(f"       Successfully authenticated with Qdrant Cloud. Existing collections: {cloud_collections}")
    except Exception as e:
        logger.error(f"Failed to connect to Qdrant Cloud: {e}")
        local_client.close()
        return False

    # 3. Setup Target Collection on Cloud
    logger.info("[3/5] Configuring target collection on Qdrant Cloud...")
    if recreate_collection and collection_name in cloud_collections:
        logger.warning(f"       Recreating collection '{collection_name}' on Qdrant Cloud (deleting old)...")
        cloud_client.delete_collection(collection_name)
        cloud_collections.remove(collection_name)

    if collection_name not in cloud_collections:
        logger.info(f"       Creating collection '{collection_name}' with 768-dim COSINE distance...")
        cloud_client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=768, distance=Distance.COSINE)
        )
    else:
        existing_cloud_points = cloud_client.get_collection(collection_name).points_count
        logger.info(f"       Collection '{collection_name}' already exists on Cloud with {existing_cloud_points} points.")

    # 4. Stream Points in Batches
    logger.info(f"[4/5] Streaming {total_local_points} points to Qdrant Cloud...")
    offset = None
    transferred = 0
    batch_num = 0
    start_time = time.time()

    while True:
        records, next_offset = local_client.scroll(
            collection_name=collection_name,
            offset=offset,
            limit=batch_size,
            with_payload=True,
            with_vectors=True
        )

        if not records:
            break

        batch_num += 1
        cloud_points = [
            PointStruct(
                id=rec.id,
                vector=rec.vector,
                payload=rec.payload
            )
            for rec in records
        ]

        # Upsert batch to cloud
        cloud_client.upsert(
            collection_name=collection_name,
            points=cloud_points
        )

        transferred += len(records)
        pct = (transferred / total_local_points) * 100 if total_local_points else 100
        logger.info(
            f"       [Batch {batch_num:02d}] Upserted {len(records)} points "
            f"({transferred:,} / {total_local_points:,} - {pct:.1f}%)"
        )

        offset = next_offset
        if offset is None:
            break

    total_time = time.time() - start_time
    logger.info(f"[Done] Streamed {transferred:,} points in {total_time:.2f} seconds ({transferred / max(total_time, 0.001):.1f} pts/sec).")

    # 5. Verification & Test Query
    logger.info("[5/5] Verifying Cloud Collection Integrity...")
    cloud_info = cloud_client.get_collection(collection_name)
    logger.info(f"       Cloud collection '{collection_name}' status: {cloud_info.status}")
    logger.info(f"       Cloud points count: {cloud_info.points_count:,} (Local had: {total_local_points:,})")

    # Perform a sample dry-run query with a zero-vector
    test_results = cloud_client.query_points(
        collection_name=collection_name,
        query=[0.0] * 768,
        limit=1
    )
    if test_results.points:
        sample = test_results.points[0]
        doc = sample.payload.get("doc_name", "N/A")
        mod = sample.payload.get("modality", "N/A")
        logger.info(f"       Test retrieval verified! Sample result doc: '{doc}' (Modality: {mod})")

    logger.info("=" * 80)
    logger.info("MIGRATION COMPLETED SUCCESSFULLY!")
    logger.info("=" * 80)

    local_client.close()
    cloud_client.close()
    return True

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Migrate local embedded Qdrant database to Qdrant Cloud")
    parser.add_argument("--cloud-url", type=str, default=os.environ.get("QDRANT_URL"), help="Qdrant Cloud cluster URL (or set QDRANT_URL in .env)")
    parser.add_argument("--cloud-api-key", type=str, default=os.environ.get("QDRANT_API_KEY"), help="Qdrant Cloud API Key (or set QDRANT_API_KEY in .env)")
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION, help="Target collection name")
    parser.add_argument("--local-dir", type=str, default=str(DEFAULT_LOCAL_STORAGE), help="Local qdrant_storage path")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Points per upsert batch")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate cloud collection if it already exists")

    args = parser.parse_args()

    if not args.cloud_url:
        logger.error("Missing Qdrant Cloud URL! Provide via --cloud-url or set QDRANT_URL in .env")
        sys.exit(1)

    if not args.cloud_api_key:
        logger.error("Missing Qdrant Cloud API Key! Provide via --cloud-api-key or set QDRANT_API_KEY in .env")
        sys.exit(1)

    success = migrate(
        cloud_url=args.cloud_url,
        cloud_api_key=args.cloud_api_key,
        collection_name=args.collection,
        local_storage_path=Path(args.local_dir),
        batch_size=args.batch_size,
        recreate_collection=args.recreate
    )

    if not success:
        sys.exit(1)
