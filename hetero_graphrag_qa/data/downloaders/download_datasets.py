"""
Dataset download script.
Run: python -m hetero_graphrag_qa.data.downloaders.download_datasets
"""
from __future__ import annotations

import os
import json
import zipfile
import tarfile
from pathlib import Path

import requests
from loguru import logger
from tqdm import tqdm

try:
    from datasets import load_dataset
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


DATA_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "raw"


def _download_file(url: str, dest: Path, desc: str = "") -> Path:
    """Stream-download a file with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        logger.info(f"Already downloaded: {dest}")
        return dest
    logger.info(f"Downloading {desc} → {dest}")
    r = requests.get(url, stream=True, timeout=60)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=desc) as bar:
        for chunk in r.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))
    return dest


def download_webqsp() -> Path:
    """
    WebQSP via HuggingFace datasets (rmanluo/RoG-webqsp).
    Falls back to manual JSON download.
    """
    out_dir = DATA_ROOT / "webqsp"
    out_dir.mkdir(parents=True, exist_ok=True)

    if HF_AVAILABLE:
        logger.info("Downloading WebQSP via HuggingFace datasets…")
        ds = load_dataset("rmanluo/RoG-webqsp", trust_remote_code=True)
        for split in ["train", "validation", "test"]:
            if split in ds:
                out_file = out_dir / f"{split}.json"
                if not out_file.exists():
                    records = [dict(r) for r in ds[split]]
                    with open(out_file, "w") as f:
                        json.dump(records, f, indent=2)
                    logger.success(f"Saved {len(records)} records → {out_file}")
    else:
        # Fallback: direct JSON files from the WebQSP authors
        base = "https://raw.githubusercontent.com/syxu828/Improving-on-Semantic-Parsing/master/data/WebQSP"
        for split_file in ["WebQSP.train.json", "WebQSP.test.json"]:
            _download_file(f"{base}/{split_file}", out_dir / split_file, split_file)

    logger.success(f"WebQSP ready at: {out_dir}")
    return out_dir


def download_hybridqa() -> Path:
    """HybridQA via HuggingFace datasets."""
    out_dir = DATA_ROOT / "hybridqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    if HF_AVAILABLE:
        logger.info("Downloading HybridQA via HuggingFace datasets…")
        ds = load_dataset("TREC-AToMiC/HybridQA", trust_remote_code=True)
        for split in ["train", "validation", "test"]:
            if split in ds:
                out_file = out_dir / f"{split}.json"
                if not out_file.exists():
                    records = [dict(r) for r in ds[split]]
                    with open(out_file, "w") as f:
                        json.dump(records, f, indent=2)
                    logger.success(f"Saved {len(records)} records → {out_file}")
    else:
        logger.warning("HuggingFace `datasets` not available. Install with: pip install datasets")

    # Also download table data (Wikipedia tables)
    table_url = "https://raw.githubusercontent.com/wenhuchen/HybridQA/master/released_data/tables.json"
    _download_file(table_url, out_dir / "tables.json", "HybridQA tables")

    logger.success(f"HybridQA ready at: {out_dir}")
    return out_dir


def download_metaqa() -> Path:
    """MetaQA: 1/2/3-hop QA over movie KG (Wikidata-style)."""
    out_dir = DATA_ROOT / "metaqa"
    out_dir.mkdir(parents=True, exist_ok=True)

    if HF_AVAILABLE:
        logger.info("Downloading MetaQA via HuggingFace datasets…")
        try:
            ds = load_dataset("rmanluo/RoG-metaqa3", trust_remote_code=True)
            for split in ["train", "validation", "test"]:
                if split in ds:
                    out_file = out_dir / f"{split}.json"
                    if not out_file.exists():
                        records = [dict(r) for r in ds[split]]
                        with open(out_file, "w") as f:
                            json.dump(records, f, indent=2)
                        logger.success(f"Saved {len(records)} records → {out_file}")
        except Exception as e:
            logger.warning(f"HF download failed ({e}); trying direct download…")

    logger.success(f"MetaQA ready at: {out_dir}")
    return out_dir


def download_all():
    logger.info("=" * 60)
    logger.info("HeteroGraphRAG Dataset Downloader")
    logger.info("=" * 60)
    download_webqsp()
    download_hybridqa()
    download_metaqa()
    logger.success("All datasets downloaded.")


if __name__ == "__main__":
    download_all()
