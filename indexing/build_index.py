"""Build the BM25 (keyword) and embedding indexes from scratch.

Reads the trials from data/trials.db and saves the indexes to data/bm25 and
data/lancedb, replacing any that are there. To add trials to an existing index,
use update_index.py instead, which is much faster. Run put_trials_in_sqlite.py
and put_patients_in_sqlite.py first.

Usage:
  python indexing/build_index.py
"""
import math
import sqlite3
from collections import Counter
from pathlib import Path

import lancedb
from llama_index.core import Settings, StorageContext, VectorStoreIndex
from llama_index.core.schema import TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.lancedb import LanceDBVectorStore

from chunking import TrialText, make_trial_nodes

# Build paths from this file's location (repo root is one level above indexing/)
# so the script works from any directory
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"

# Set to a small number for a quick test. Infinity indexes every judged trial
MAX_TRIALS: float = float("inf")
VECTOR_TABLE: str = "chunks"  # must match the name in retrieval/retrieval.py
EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"  # must match the model in retrieval/retrieval.py


def print_section_counts(nodes: list[TextNode]) -> None:
    """Print chunks per section. A high "unspecified" count means headings were missed."""
    section_counts: Counter[str] = Counter()
    for node in nodes:
        section_counts[node.metadata["section_type"]] += 1
    for section in ("summary", "inclusion", "exclusion", "unspecified"):
        print(" ", section, section_counts[section])


def save_bm25_index(nodes: list[TextNode]) -> None:
    """Build the keyword index from all chunks and save it, replacing the old one."""
    bm25_retriever = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=10)
    bm25_retriever.persist(str(DATA_DIR / "bm25"))


def add_embeddings(nodes: list[TextNode], database: lancedb.DBConnection) -> None:
    """Embed chunks and add them to the LanceDB table, creating it if needed."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    vector_store = LanceDBVectorStore(connection=database, table_name=VECTOR_TABLE)
    # Chunks are embedded and written to disk in batches, so the embeddings never
    # all have to fit in memory, and a crash loses only the current batch
    storage = StorageContext.from_defaults(vector_store=vector_store)
    VectorStoreIndex(nodes, storage_context=storage, show_progress=True)


def main() -> None:
    """Chunk up to MAX_TRIALS trials and build both indexes from them."""
    # SQLite does not accept infinity as a limit, and uses -1 to mean "no limit"
    if math.isinf(MAX_TRIALS):
        row_limit = -1
    else:
        row_limit = int(MAX_TRIALS)

    # Index only trials that have judgments, since only those can be evaluated
    db = sqlite3.connect(DATA_DIR / "trials.db")
    trials: list[TrialText] = db.execute("""
        SELECT nct_id, brief_title, condition, summary, eligibility_criteria
        FROM trials
        WHERE nct_id IN (SELECT nct_id FROM judgments)
        ORDER BY nct_id LIMIT ?
    """, (row_limit,)).fetchall()
    db.close()

    nodes: list[TextNode] = []
    for trial in trials:
        nodes.extend(make_trial_nodes(trial))
    print("Trials:", len(trials), "Chunks:", len(nodes))
    print_section_counts(nodes)

    save_bm25_index(nodes)

    # Start from an empty table, because LanceDB would add to an existing one and
    # leave every chunk in it twice
    database = lancedb.connect(DATA_DIR / "lancedb")
    database.drop_table(VECTOR_TABLE, ignore_missing=True)
    add_embeddings(nodes, database)
    print("Saved both indexes")


if __name__ == "__main__":
    main()
