"""Search the trial indexes: BM25, embeddings, hybrid (RRF) and reranking.

Shared by the eval script and the agent. Run indexing/build_index.py first.

  store, retriever = load_embedding_retriever(depth=1000)
  hits = retriever.retrieve("adult with type 2 diabetes")   # chunks
  trials = rank_trials(hits)                                # trial IDs
"""
from collections.abc import Collection, Sequence
from pathlib import Path

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.lancedb import LanceDBVectorStore

# Build paths from this file's location (repo root is one level above retrieval/)
# so imports work from any directory
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"

EMBED_MODEL: str = "BAAI/bge-small-en-v1.5"  # must match the model in build_index.py
VECTOR_TABLE: str = "chunks"  # must match the name in build_index.py
# Trained on medical searches. On the 2021 patients it beat ms-marco-MiniLM-L6-v2,
# which made results worse, and bge-reranker-v2-m3, which is also 4 times slower
RERANK_MODEL: str = "ncbi/MedCPT-Cross-Encoder"


class MatchingBM25Retriever(BM25Retriever):
    """BM25 without the zero-score chunks it pads its results with.

    RRF looks only at ranks, so padding would earn credit without matching anything.
    """

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        """Return only the chunks that share at least one word with the query."""
        matching_hits: list[NodeWithScore] = []
        for hit in super()._retrieve(query_bundle):
            if hit.score is not None and hit.score > 0:
                matching_hits.append(hit)
        return matching_hits


def load_embedding_retriever(depth: int) -> tuple[LanceDBVectorStore, BaseRetriever]:
    """Return (store, retriever) for embedding search, fetching up to depth chunks."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    # LanceDB searches the table on disk instead of loading every embedding first.
    # "append" mode raises an error if the table is missing.
    store = LanceDBVectorStore(
        uri=str(DATA_DIR / "lancedb"), table_name=VECTOR_TABLE, mode="append"
    )
    index = VectorStoreIndex.from_vector_store(store)

    # The retriever cannot return more chunks than the index holds
    depth = min(depth, count_chunks(store))
    return store, index.as_retriever(similarity_top_k=depth)


def count_chunks(store: LanceDBVectorStore) -> int:
    """Return how many chunks the embedding index holds."""
    # Never None here, because opening a missing table raises an error
    assert store.table is not None
    return store.table.count_rows()


def load_bm25_retriever(depth: int) -> BM25Retriever:
    """Return the keyword retriever, fetching up to depth chunks.

    Reads the whole index into memory, so load it only when it is needed.
    """
    bm25 = MatchingBM25Retriever.from_persist_dir(str(DATA_DIR / "bm25"))
    # The retriever cannot return more chunks than the index holds
    bm25.similarity_top_k = min(depth, len(bm25.corpus))
    return bm25


def make_hybrid_retriever(
    embeddings: BaseRetriever, bm25: BaseRetriever, depth: int
) -> QueryFusionRetriever:
    """Combine embedding and keyword search into one retriever."""
    # Reciprocal rank fusion: a chunk scores 1 / (60 + rank) in each list, summed.
    # It uses ranks because BM25 and embedding scores are on different scales.
    return QueryFusionRetriever(
        [embeddings, bm25],
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=depth,
        num_queries=1,   # search the query as given, without LLM-written variants
        llm=MockLLM(),   # never called, but without it LlamaIndex tries to load OpenAI
        use_async=False,
    )


def load_all_retrievers(depth: int) -> tuple[LanceDBVectorStore, dict[str, BaseRetriever]]:
    """Return (store, {name: retriever}) with every kind of search, to compare them."""
    store, embeddings = load_embedding_retriever(depth)
    bm25 = load_bm25_retriever(depth)

    # Both indexes must come from the same build, or fusing them makes no sense
    if len(bm25.corpus) != count_chunks(store):
        raise SystemExit("The BM25 and embedding indexes differ. Re-run indexing/build_index.py.")

    hybrid = make_hybrid_retriever(embeddings, bm25, depth)
    return store, {"embeddings": embeddings, "bm25": bm25, "hybrid": hybrid}


def rank_trials(hits: Sequence[NodeWithScore], skip_sections: Collection[str] = ()) -> list[str]:
    """Turn ranked chunks into ranked trials, placing each at its best chunk."""
    ranking: list[str] = []
    for hit in hits:
        nct_id = hit.node.metadata["nct_id"]
        section = hit.node.metadata["section_type"]
        # Hits are sorted best first, so a trial's first appearance sets its rank
        if section in skip_sections:
            continue
        if nct_id not in ranking:
            ranking.append(nct_id)
    return ranking


class TrialReranker:
    """Reorder trials with a cross-encoder, which reads the query and trial together.

    More precise than comparing embeddings in principle, but too slow to run on
    every trial, so use it only on the top results of a faster search.
    """

    def __init__(self, store: LanceDBVectorStore, top_n: int = 50) -> None:
        """Load the model and look up each trial's summary chunk."""
        self.top_n: int = top_n
        self.model: SentenceTransformerRerank = SentenceTransformerRerank(
            model=RERANK_MODEL, top_n=top_n, trust_remote_code=False
        )
        # Judge trials on title and summary, which beat using the best-matching chunk
        self.summaries: dict[str, BaseNode] = {}
        for node in store.get_nodes(where="metadata.section_type = 'summary'"):
            nct_id = node.metadata["nct_id"]
            self.summaries[nct_id] = node

    def rerank(self, query: str, ranking: Sequence[str]) -> list[str]:
        """Return the top_n trials of a ranking in the cross-encoder's order."""
        # The model replaces these placeholder scores with its own
        summaries_to_score: list[NodeWithScore] = []
        for nct_id in ranking[: self.top_n]:
            summaries_to_score.append(NodeWithScore(node=self.summaries[nct_id], score=0.0))

        reranked_summaries = self.model.postprocess_nodes(summaries_to_score, query_str=query)
        return rank_trials(reranked_summaries)
