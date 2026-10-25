# Kaggle Dual-GPU Remote Worker

This folder contains the configuration and script for running remote GPU indexing jobs on Kaggle.

## Files
- **`kernel-metadata.json`**: Kaggle API metadata (defines GPU, internet access, private visibility).
- **`worker.py`**: The Python entrypoint executed inside the Kaggle environment.

## How to Configure & Push

### 1. Update Username in `kernel-metadata.json`
Change `YOUR_KAGGLE_USERNAME` to your actual Kaggle username:
```json
{
  "id": "raghavsingla301/multimodal-rag-indexer",
  "title": "Multimodal RAG Indexer",
  "code_file": "worker.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": "true",
  "enable_gpu": "true",
  "enable_tpu": "false",
  "enable_internet": "true"
}
```

### 2. Set Up Kaggle Secrets
Inside the Kaggle Notebook UI under **Add-ons -> Secrets**, define:
- `QDRANT_URL`: `https://6e4b28a9-ce80-416a-946f-fd5ca5b54397.us-east-1-1.aws.cloud.qdrant.io`
- `QDRANT_API_KEY`: *(Your Qdrant Cloud API Key)*

### 3. Automated One-Command Pipeline
Run the unified automation script from the repository root:
```bash
python automate_pipeline.py
```
This single command automatically:
1. Downloads any pending research papers (`run_pipeline.py`) & editorial letters (`ingest_letters.py`).
2. Syncs/versions the dataset on Kaggle (`raghavsingla301/andrew-ng-corpus`).
3. Triggers the Kaggle Dual-GPU worker (`kaggle_worker/worker.py`).
4. Streams execution logs until Qdrant Cloud vector indexing completes.

### 4. Manual Push & Diagnostics via Kaggle CLI
```bash
# Push the script to Kaggle directly
kaggle kernels push -p ./kaggle_worker

# Check the execution status
kaggle kernels status raghavsingla301/multimodal-rag-indexer

# View the execution output logs
kaggle kernels output raghavsingla301/multimodal-rag-indexer
```
