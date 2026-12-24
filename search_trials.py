"""Run one sample query against the BM25 and embedding indexes and print the top hits.

Run indexing/build_index.py first. Hits are chunks (a summary or a single
criterion), so the same trial can appear more than once.
"""
from pathlib import Path

from llama_index.core import Settings, StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever

# Build paths from this file's location so the script works from any directory
DATA_DIR = Path(__file__).resolve().parent / "data"

# Must be the model the index was built with, or the scores are meaningless
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

# Load both saved indexes
bm25 = BM25Retriever.from_persist_dir(str(DATA_DIR / "bm25"))
index = load_index_from_storage(StorageContext.from_defaults(persist_dir=str(DATA_DIR / "vectors")))
dense = index.as_retriever(similarity_top_k=5)

query = "adult with type 2 diabetes and kidney disease"
# BM25 and embedding scores are on different scales, so compare ranks, not scores
for name, retriever in [("BM25", bm25), ("EMBEDDINGS", dense)]:
    print("\n" + name)
    for hit in retriever.retrieve(query)[:5]:
        m = hit.node.metadata
        print(f"{hit.score:.3f} {m['nct_id']} [{m['section_type']}] {hit.node.text[:100]}")
