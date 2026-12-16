"""Download the raw datasets into data/raw/ and pre-cache the embedding model.

Run from backend/:
    python -m app.download_datasets
"""

import logging
import shutil
import urllib.request

import pandas as pd

from app.core.config import get_settings


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("download_datasets")

BITEXT_REPO = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
BANKING77_BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_COLUMNS = {
    "bitext_customer_support.csv": {"instruction", "category", "intent", "response"},
    "banking77_train.csv": {"text", "category"},
    "banking77_test.csv": {"text", "category"},
}


def download_bitext(raw_dir):
    from huggingface_hub import hf_hub_download, list_repo_files

    csv_files = [f for f in list_repo_files(BITEXT_REPO, repo_type="dataset") if f.endswith(".csv")]
    if not csv_files:
        raise RuntimeError(f"No CSV file found in {BITEXT_REPO}")

    cached = hf_hub_download(BITEXT_REPO, csv_files[0], repo_type="dataset")
    shutil.copy(cached, raw_dir / "bitext_customer_support.csv")
    logger.info("Bitext: %s", csv_files[0])


def download_banking77(raw_dir):
    for split in ("train", "test"):
        target = raw_dir / f"banking77_{split}.csv"
        urllib.request.urlretrieve(f"{BANKING77_BASE}/{split}.csv", target)
        logger.info("Banking77 %s saved", split)


def verify(raw_dir):
    for name, required in EXPECTED_COLUMNS.items():
        df = pd.read_csv(raw_dir / name)
        missing = required - set(df.columns)
        if missing:
            raise RuntimeError(f"{name} is missing columns: {sorted(missing)}")
        logger.info("Verified %s: %d rows", name, len(df))


def cache_embedding_model():
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(EMBEDDING_MODEL)
    logger.info("Embedding model cached: %s", EMBEDDING_MODEL)


if __name__ == "__main__":
    raw_dir = get_settings().data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    download_bitext(raw_dir)
    download_banking77(raw_dir)
    verify(raw_dir)
    cache_embedding_model()

    logger.info("All datasets ready in %s", raw_dir)
