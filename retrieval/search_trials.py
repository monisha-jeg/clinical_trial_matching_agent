"""Run one sample query against the BM25 and embedding indexes and print the top hits.

Run indexing/build_index.py first. Hits are chunks (a summary or a single
criterion), so the same trial can appear more than once.
"""
from pathlib import Path

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.core.indices.base import BaseIndex
from llama_index.core.retrievers import BaseRetriever
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever

# Build paths from this file's location (repo root is one level above retrieval/)
# so the script works from any directory
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"

# Must be the model the index was built with, or the scores are meaningless
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Load both saved indexes
bm25_retriever: BaseRetriever = BM25Retriever.from_persist_dir(str(DATA_DIR / "bm25"))
storage: StorageContext = StorageContext.from_defaults(persist_dir=str(DATA_DIR / "vectors"))
index: BaseIndex = load_index_from_storage(storage)
embedding_retriever: BaseRetriever = index.as_retriever(similarity_top_k=5)

query: str = "adult with type 2 diabetes and kidney disease"


def print_top_hits(name: str, retriever: BaseRetriever) -> None:
    """Search with one retriever and print its five best chunks."""
    print("\n" + name)
    hits = retriever.retrieve(query)
    for hit in hits[:5]:
        nct_id = hit.node.metadata["nct_id"]
        section = hit.node.metadata["section_type"]
        preview = hit.node.get_content()[:100]
        print(f"{hit.score:.3f} {nct_id} [{section}] {preview}")


# BM25 and embedding scores are on different scales, so compare ranks, not scores
print_top_hits("BM25", bm25_retriever)
print_top_hits("EMBEDDINGS", embedding_retriever)
