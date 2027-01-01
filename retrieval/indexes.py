"""Index I/O for LanceDB embeddings, BM25 keyword search, and trial chunk loading.

Owns all direct interactions with LanceDB and LlamaIndex retrievers so other
modules do not have to inspect vector-store tables or metadata formats.
Run indexing/build_index.py before using this module.
"""
from collections import Counter
from collections.abc import Sequence

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.llms import MockLLM
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.retrievers.fusion_retriever import FUSION_MODES
from llama_index.core.schema import BaseNode, MetadataMode, NodeWithScore, QueryBundle
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.vector_stores.lancedb import LanceDBVectorStore

from retrieval.models import DATA_DIR, EMBED_MODEL, VECTOR_TABLE, Criterion, Trial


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


def count_chunks(store: LanceDBVectorStore) -> int:
    """Return how many chunks the embedding index holds."""
    # Never None here, because opening a missing table raises an error
    assert store.table is not None
    return int(store.table.count_rows())


def load_embedding_retriever(depth: int) -> tuple[LanceDBVectorStore, BaseRetriever]:
    """Return (store, retriever) for embedding search, fetching up to depth chunks."""
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)
    # LanceDB searches the table on disk instead of loading every embedding first.
    # "append" mode raises an error if the table is missing.
    store: LanceDBVectorStore = LanceDBVectorStore(
        uri=str(DATA_DIR / "lancedb"),
        table_name=VECTOR_TABLE,
        mode="append",
    )
    index: VectorStoreIndex = VectorStoreIndex.from_vector_store(store)

    # The retriever cannot return more chunks than the index holds
    clamped_depth: int = min(depth, count_chunks(store))
    return store, index.as_retriever(similarity_top_k=clamped_depth)


def load_bm25_retriever(depth: int) -> BM25Retriever:
    """Return the keyword retriever, fetching up to depth chunks.

    Reads the whole index into memory, so load it only when it is needed.
    """
    bm25: BM25Retriever = MatchingBM25Retriever.from_persist_dir(str(DATA_DIR / "bm25"))
    # The retriever cannot return more chunks than the index holds
    bm25.similarity_top_k = min(depth, len(bm25.corpus))
    return bm25


def make_hybrid_retriever(
    embeddings: BaseRetriever,
    bm25: BaseRetriever,
    depth: int,
) -> QueryFusionRetriever:
    """Combine embedding and keyword search into one retriever via RRF."""
    # Reciprocal rank fusion: a chunk scores 1 / (60 + rank) in each list, summed.
    # It uses ranks because BM25 and embedding scores are on different scales.
    return QueryFusionRetriever(
        [embeddings, bm25],
        mode=FUSION_MODES.RECIPROCAL_RANK,
        similarity_top_k=depth,
        num_queries=1,  # search the query as given, without LLM-written variants
        llm=MockLLM(),  # never called, but without it LlamaIndex tries to load OpenAI
        use_async=False,
    )


def load_all_retrievers(depth: int) -> tuple[LanceDBVectorStore, dict[str, BaseRetriever]]:
    """Return (store, {name: retriever}) with every kind of search, to compare them."""
    store, embeddings = load_embedding_retriever(depth)
    bm25: BM25Retriever = load_bm25_retriever(depth)

    # Both indexes must come from the same build, or fusing them makes no sense
    if len(bm25.corpus) != count_chunks(store):
        raise SystemExit(
            "The BM25 and embedding indexes differ. Re-run indexing/build_index.py."
        )

    hybrid: QueryFusionRetriever = make_hybrid_retriever(embeddings, bm25, depth)
    retrievers: dict[str, BaseRetriever] = {
        "embeddings": embeddings,
        "bm25": bm25,
        "hybrid": hybrid,
    }
    return store, retrievers


def load_trial_summaries(store: LanceDBVectorStore) -> dict[str, BaseNode]:
    """Return {nct_id: summary_node} for every trial in the embedding index."""
    summaries: dict[str, BaseNode] = {}
    for node in store.get_nodes(where="metadata.section_type = 'summary'"):
        nct_id: str = node.metadata["nct_id"]
        summaries[nct_id] = node
    return summaries


def load_trials_from_store(
    store: LanceDBVectorStore,
    nct_ids: Sequence[str],
) -> list[Trial]:
    """Return the title, summary, and criteria of each trial, in the order given."""
    if not nct_ids:
        return []

    # The index already holds each trial split into a summary and its criteria
    quoted_ids: str = ", ".join(f"'{nct_id}'" for nct_id in nct_ids)
    chunks: list[BaseNode] = store.get_nodes(where=f"metadata.nct_id IN ({quoted_ids})")
    # The index returns chunks in any order, so restore the order in the trial
    chunks.sort(key=lambda chunk: chunk.metadata["criterion_index"])

    trials_by_id: dict[str, Trial] = {}
    for nct_id in nct_ids:
        trials_by_id[nct_id] = Trial(nct_id=nct_id)

    for chunk in chunks:
        trial: Trial = trials_by_id[chunk.metadata["nct_id"]]
        trial.title = chunk.metadata["title"]
        section: str = chunk.metadata["section_type"]
        # The title is stored separately, so ask for the text without metadata
        text: str = chunk.get_content(metadata_mode=MetadataMode.NONE)
        if section == "summary":
            trial.summary = text
        else:
            category: str = chunk.metadata["category"]
            trial.criteria.append(Criterion(section=section, category=category, text=text))

    return list(trials_by_id.values())


def inspect_index_coverage(store: LanceDBVectorStore) -> tuple[set[str], Counter[str]]:
    """Return (indexed_nct_ids, chunk_counts_by_section) directly from the index."""
    assert store.table is not None
    trials: set[str] = set()
    section_counts: Counter[str] = Counter()
    # Fetch only the two columns needed, as the text and embeddings are large
    columns: dict[str, str] = {
        "nct_id": "metadata.nct_id",
        "section_type": "metadata.section_type",
    }
    for chunk in store.table.search().select(columns).to_list():
        trials.add(chunk["nct_id"])
        section_counts[chunk["section_type"]] += 1
    return trials, section_counts
