"""
================================================================================
  End-to-End Multimodal RAG Automation Pipeline
================================================================================
Orchestrates:
  1. Ingestion: Downloads academic papers (ingest_research_papers.py) & editorial letters (ingest_letters.py).
  2. Dataset Sync: Pushes/versions the corpus to Kaggle Dataset (raghavsingla301/andrew-ng-corpus).
  3. Remote Compute: Triggers Kaggle Dual-GPU worker (kaggle_worker/worker.py).
  4. Cloud Indexing: Kaggle parses layouts with Docling, extracts figures with Qwen2-VL,
     embeds with BGE, and upserts directly to Qdrant Cloud.
================================================================================
"""

import os
import sys
import time
import json
import shutil
import argparse
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent.resolve()
PIPELINE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = DATA_DIR / "reports"
REGISTRY_FILE = REPORTS_DIR / "downloaded_files_registry.txt"
KAGGLE_WORKER_DIR = PIPELINE_DIR / "kaggle_worker"
DATASET_ID = "raghavsingla301/andrew-ng-corpus"
KERNEL_ID = "raghavsingla301/multimodal-rag-indexer"


def log(section: str, msg: str):
    print(f"[{section}] {msg}", flush=True)


def run_command(cmd: list, cwd: Path = BASE_DIR, check: bool = False) -> subprocess.CompletedProcess:
    """Executes a command and returns the completed process."""
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check
    )


def count_registered_files() -> int:
    """Counts files currently logged in the downloaded files registry."""
    if not REGISTRY_FILE.exists():
        return 0
    with open(REGISTRY_FILE, "r", encoding="utf-8", errors="ignore") as f:
        return len([line for line in f if line.strip()])


def step_1_download_files(incremental: bool = True):
    """Downloads pending research papers and editorial letters."""
    log("STEP 1", "Starting document acquisition...")
    initial_count = count_registered_files()
    log("STEP 1", f"Initial local corpus size: {initial_count} documents.")

    # 1. Run DBLP research papers ingestion
    log("STEP 1", "Running academic papers ingestion (ingest_research_papers.py)...")
    res_papers = subprocess.run([sys.executable, str(PIPELINE_DIR / "ingest_research_papers.py")], cwd=str(BASE_DIR))
    if res_papers.returncode != 0:
        log("WARNING", "ingest_research_papers.py exited with a non-zero status code.")

    # 2. Run Andrew Ng editorial letters ingestion
    log("STEP 1", "Running editorial letters ingestion (ingest_letters.py)...")
    letters_cmd = [sys.executable, str(PIPELINE_DIR / "ingest_letters.py")]
    if incremental:
        letters_cmd.append("--incremental")
    res_letters = subprocess.run(letters_cmd, cwd=str(BASE_DIR))
    if res_letters.returncode != 0:
        log("WARNING", "ingest_letters.py exited with a non-zero status code.")

    # 3. Synchronize metadata manifest links for citations
    log("STEP 1", "Synchronizing document citation manifest with verified links...")
    res_manifest = subprocess.run([sys.executable, str(PIPELINE_DIR / "build_metadata_manifest.py")], cwd=str(BASE_DIR))
    if res_manifest.returncode != 0:
        log("WARNING", "build_metadata_manifest.py exited with a non-zero status code.")

    final_count = count_registered_files()
    new_docs = final_count - initial_count
    log("STEP 1", f"Acquisition complete. New documents acquired: {new_docs} (Total on disk: {final_count}).")
    return new_docs


def check_dataset_exists(dataset_id: str) -> bool:
    """Checks if the dataset already exists on Kaggle."""
    proc = run_command(["kaggle", "datasets", "status", dataset_id])
    return proc.returncode == 0 and "ready" in proc.stdout.lower()


def step_2_sync_kaggle_dataset(force_sync: bool = False):
    """Pushes or updates the corpus to the Kaggle Dataset."""
    log("STEP 2", f"Checking Kaggle Dataset '{DATASET_ID}'...")

    reports_metadata = REPORTS_DIR / "dataset-metadata.json"
    root_metadata = DATA_DIR / "dataset-metadata.json"

    if not reports_metadata.exists():
        log("STEP 2", "Creating data/reports/dataset-metadata.json...")
        with open(reports_metadata, "w", encoding="utf-8") as f:
            json.dump({
                "title": "Andrew Ng Multimodal Corpus",
                "id": DATASET_ID,
                "licenses": [{"name": "CC0-1.0"}]
            }, f, indent=2)

    # Kaggle CLI requires dataset-metadata.json in the upload root (-p data)
    shutil.copyfile(reports_metadata, root_metadata)

    try:
        exists = check_dataset_exists(DATASET_ID)
        if not exists:
            log("STEP 2", f"Dataset '{DATASET_ID}' does not exist on Kaggle. Creating initial dataset (compressed zip)...")
            res = subprocess.run(["kaggle", "datasets", "create", "-p", "data", "-r", "zip"], cwd=str(BASE_DIR))
            if res.returncode != 0:
                log("ERROR", "Failed to create Kaggle dataset.")
                return False
            log("STEP 2", "Initial Kaggle dataset created successfully.")
        else:
            log("STEP 2", f"Dataset '{DATASET_ID}' exists. Pushing new version (compressed zip)...")
            res = subprocess.run(
                ["kaggle", "datasets", "version", "-p", "data", "-m", "Auto-sync updated documents", "-r", "zip"],
                cwd=str(BASE_DIR)
            )
            if res.returncode != 0:
                log("WARNING", "Kaggle dataset version push reported an issue or no changes detected.")
            else:
                log("STEP 2", "Kaggle dataset version updated successfully.")
        return True
    finally:
        # Keep data root clean of non-PDF files
        if root_metadata.exists():
            root_metadata.unlink()


def step_3_trigger_kaggle_worker(wait: bool = True, poll_interval: int = 15):
    """Triggers the remote Kaggle Dual-GPU worker and optionally monitors status."""
    log("STEP 3", f"Triggering Kaggle Dual-GPU worker kernel '{KERNEL_ID}'...")
    res = subprocess.run(["kaggle", "kernels", "push", "-p", str(KAGGLE_WORKER_DIR)], cwd=str(BASE_DIR))
    if res.returncode != 0:
        log("ERROR", "Failed to push Kaggle kernel.")
        return False

    log("STEP 3", f"Kernel pushed successfully! Execution started on Kaggle GPU.")

    if not wait:
        log("STEP 3", "Execution dispatched asynchronously. You can check status later via:")
        log("STEP 3", f"  kaggle kernels status {KERNEL_ID}")
        return True

    log("STEP 3", f"Monitoring remote execution status (polling every {poll_interval}s)...")
    last_status = ""
    while True:
        proc = run_command(["kaggle", "kernels", "status", KERNEL_ID])
        status_line = proc.stdout.strip()
        if status_line != last_status:
            log("KAGGLE", status_line)
            last_status = status_line

        status_lower = status_line.lower()
        if "complete" in status_lower:
            log("STEP 3", "Remote Kaggle Dual-GPU indexing job completed successfully!")
            break
        elif "error" in status_lower or "failed" in status_lower:
            log("ERROR", f"Kaggle kernel failed with status: {status_line}")
            break
        elif "cancel" in status_lower:
            log("WARNING", f"Kaggle kernel was cancelled: {status_line}")
            break

        time.sleep(poll_interval)

    # Fetch and display output logs
    log("STEP 3", "Fetching Kaggle execution output logs...")
    out_proc = run_command(["kaggle", "kernels", "output", KERNEL_ID])
    if out_proc.stdout:
        print("\n" + "=" * 40 + " KAGGLE WORKER LOGS " + "=" * 40)
        print(out_proc.stdout)
        print("=" * 100 + "\n")

    # Step 3.1: Synchronize vectorized_files_registry.txt from Qdrant Cloud
    try:
        qdrant_url = os.getenv("QDRANT_URL")
        qdrant_key = os.getenv("QDRANT_API_KEY")
        if qdrant_url and qdrant_key:
            log("STEP 3", "Synchronizing vectorized_files_registry.txt from live Qdrant Cloud...")
            from qdrant_client import QdrantClient
            client = QdrantClient(url=qdrant_url, api_key=qdrant_key)
            indexed_docs = set()
            next_offset = None
            while True:
                records, next_offset = client.scroll("research_papers_multimodal", limit=250, offset=next_offset, with_payload=["doc_name"])
                for r in records:
                    if r.payload and "doc_name" in r.payload:
                        indexed_docs.add(r.payload["doc_name"])
                if next_offset is None:
                    break
            vec_reg_path = REPORTS_DIR / "vectorized_files_registry.txt"
            with open(vec_reg_path, "w", encoding="utf-8") as f:
                for doc in sorted(indexed_docs):
                    f.write(f"{doc}\n")
            log("STEP 3", f"Registry updated: {len(indexed_docs)} documents verified in {vec_reg_path.name}.")
    except Exception as e:
        log("WARNING", f"Could not sync vectorized_files_registry.txt: {e}")

    return True


def main():
    parser = argparse.ArgumentParser(description="End-to-End RAG Ingestion & Kaggle Remote GPU Indexing Automation")
    parser.add_argument("--skip-download", action="store_true", help="Skip downloading papers/letters; go straight to Kaggle sync")
    parser.add_argument("--skip-kaggle", action="store_true", help="Only download files without pushing to Kaggle")
    parser.add_argument("--force-sync", action="store_true", help="Force Kaggle dataset upload even if 0 new local files were downloaded")
    parser.add_argument("--no-wait", action="store_true", help="Push to Kaggle and exit without polling for completion")
    parser.add_argument("--poll-interval", type=int, default=15, help="Seconds between status polls (default: 15)")
    args = parser.parse_args()

    print("=" * 80)
    print("  AUTONOMOUS MULTIMODAL RAG PIPELINE")
    print("=" * 80)

    # Phase 1: Ingestion
    new_docs = 0
    if not args.skip_download:
        new_docs = step_1_download_files(incremental=True)
    else:
        log("INFO", "Skipping document download (--skip-download specified).")

    if args.skip_kaggle:
        log("INFO", "Skipping Kaggle dataset and worker dispatch (--skip-kaggle specified). Exiting cleanly.")
        return

    # Phase 2: Kaggle Dataset Sync
    # Only push dataset if new documents were acquired, or user specified --force-sync or --skip-download
    if new_docs > 0 or args.force_sync or args.skip_download:
        synced = step_2_sync_kaggle_dataset(force_sync=args.force_sync)
        if not synced:
            log("ERROR", "Dataset sync failed. Halting pipeline.")
            sys.exit(1)
    else:
        log("INFO", "No new documents acquired locally. Kaggle dataset is already up to date.")

    # Phase 3: Kaggle GPU Execution
    step_3_trigger_kaggle_worker(wait=not args.no_wait, poll_interval=args.poll_interval)

    print("=" * 80)
    print("  PIPELINE EXECUTION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
