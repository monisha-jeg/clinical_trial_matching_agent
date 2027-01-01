"""Data models, file paths, and model constants shared across retrieval and indexing.

Kept free of heavy ML or LlamaIndex imports so callers that only need Trial,
Criterion, or database paths can import this module cheaply.
"""
from dataclasses import dataclass, field
from pathlib import Path

# Build paths from this file's location (repo root is one level above retrieval/)
# so scripts and imports work from any working directory
REPO_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = REPO_DIR / "data"
DATABASE: Path = DATA_DIR / "trials.db"

# Embedding index settings shared by indexing/build_index.py and retrieval/indexes.py
EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"
VECTOR_TABLE: str = "chunks"

# Trained on medical searches. On the 2021 patients it beat ms-marco-MiniLM-L6-v2,
# which made results worse, and bge-reranker-v2-m3, which is also 4 times slower
RERANK_MODEL: str = "ncbi/MedCPT-Cross-Encoder"


@dataclass
class Criterion:
    """One eligibility criterion of a trial."""

    section: str  # "inclusion", "exclusion", or "unspecified"
    category: str  # sub-heading such as "Renal", or "" if there is none
    text: str


@dataclass
class Trial:
    """The parts of a trial needed to judge whether a patient can join."""

    nct_id: str
    title: str = ""
    summary: str = ""
    criteria: list[Criterion] = field(default_factory=list)
