"""
Keep Qdrant Cloud Cluster Active.

This script queries the Qdrant Cloud cluster periodically to prevent automatic suspension
due to inactivity on free/managed tiers. It retrieves a minimal sample of records and
immediately discards the data from memory.
"""

import os
import sys
from datetime import datetime, timezone

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from qdrant_client import QdrantClient


def keep_qdrant_active():
    url = os.getenv("QDRANT_URL", "").strip()
    api_key = os.getenv("QDRANT_API_KEY", "").strip()

    if not url or not api_key:
        print("[ERROR] Missing QDRANT_URL or QDRANT_API_KEY environment variables.", file=sys.stderr)
        sys.exit(1)

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"[{now_utc}] Connecting to Qdrant cluster: {url} ...")

    client = None
    try:
        client = QdrantClient(url=url, api_key=api_key, timeout=20.0)

        # 1. Fetch available collections
        collections_resp = client.get_collections()
        collection_names = [col.name for col in collections_resp.collections]
        print(f"[{now_utc}] Discovered {len(collection_names)} collection(s): {collection_names}")

        if not collection_names:
            print(f"[{now_utc}] No collections found, but cluster responded successfully. Activity ping registered.")
            return

        total_retrieved = 0
        for name in collection_names:
            # Check point count
            count_info = client.count(collection_name=name, exact=False)
            print(f"[{now_utc}] Collection '{name}' contains ~{count_info.count} points.")

            # Retrieve a few points to generate active storage read I/O
            points, _ = client.scroll(
                collection_name=name,
                limit=3,
                with_payload=True,
                with_vectors=False
            )
            count_scrolled = len(points)
            total_retrieved += count_scrolled

            # Immediately discard retrieved info to free memory
            del points

            print(f"[{now_utc}] Retrieved {count_scrolled} point(s) from '{name}' and discarded information.")

        print(f"[{now_utc}] [SUCCESS] Qdrant keep-alive routine finished successfully. (Total records retrieved and discarded: {total_retrieved})")

    except Exception as e:
        print(f"[{now_utc}] [ERROR] Failed to query Qdrant cluster: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass


if __name__ == "__main__":
    keep_qdrant_active()

