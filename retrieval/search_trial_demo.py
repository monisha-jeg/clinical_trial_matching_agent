"""Run one sample query against the BM25 and embedding indexes and print the top hits.

Run indexing/build_index.py first. Hits are chunks (a summary or a single
criterion), so the same trial can appear more than once.

Usage:
  python retrieval/search_trial_demo.py
"""
from llama_index.core.retrievers import BaseRetriever

from retrieval import load_retrievers

QUERY: str = "adult with type 2 diabetes and kidney disease"
TOP_K: int = 5  # chunks to print per retriever


def print_top_hits(name: str, retriever: BaseRetriever) -> None:
    """Search with one retriever and print its best chunks."""
    print("\n" + name)
    for hit in retriever.retrieve(QUERY):
        nct_id = hit.node.metadata["nct_id"]
        section = hit.node.metadata["section_type"]
        preview = hit.node.get_content()[:100]
        print(f"{hit.score:.3f} {nct_id} [{section}] {preview}")


def main() -> None:
    """Load the indexes and search each one."""
    _, retrievers = load_retrievers(depth=TOP_K)
    # BM25 and embedding scores are on different scales, so compare ranks, not scores
    print_top_hits("BM25", retrievers["bm25"])
    print_top_hits("EMBEDDINGS", retrievers["embeddings"])


if __name__ == "__main__":
    main()
