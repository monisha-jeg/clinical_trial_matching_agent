"""Chunk-to-trial ranking, multi-query fusion (RRF), and cross-encoder reranking.

Decoupled from LanceDB: TrialReranker accepts pre-loaded summary nodes rather
than opening or querying a vector store directly.
"""
from collections.abc import Collection, Mapping, Sequence

from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.schema import BaseNode, NodeWithScore

from retrieval.models import RERANK_MODEL

# Standard reciprocal rank fusion constant; larger values flatten rank differences
RRF_CONSTANT: int = 60


def rank_trials(
    hits: Sequence[NodeWithScore],
    skip_sections: Collection[str] = (),
) -> list[str]:
    """Turn ranked chunks into ranked trial IDs, placing each trial at its best chunk."""
    ranking: list[str] = []
    seen_ids: set[str] = set()
    for hit in hits:
        nct_id: str = hit.node.metadata["nct_id"]
        section: str = hit.node.metadata["section_type"]
        # Hits are sorted best first, so a trial's first appearance sets its rank
        if section in skip_sections:
            continue
        if nct_id not in seen_ids:
            seen_ids.add(nct_id)
            ranking.append(nct_id)
    return ranking


def merge_rankings(
    rankings: Sequence[Sequence[str]],
    rrf_constant: int = RRF_CONSTANT,
) -> list[str]:
    """Combine several rankings into one with reciprocal rank fusion.

    A trial scores 1 / (rrf_constant + rank) in each ranking, summed, so trials
    found by several queries rise to the top.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, nct_id in enumerate(ranking, start=1):
            scores[nct_id] = scores.get(nct_id, 0.0) + 1.0 / (rrf_constant + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


class TrialReranker:
    """Reorder trials with a cross-encoder, which reads the query and trial together.

    More precise than comparing embeddings in principle, but too slow to run on
    every trial, so use it only on the top results of a faster search.
    """

    def __init__(
        self,
        summaries: Mapping[str, BaseNode],
        top_n: int = 50,
        model_name: str = RERANK_MODEL,
    ) -> None:
        """Load the cross-encoder model and store each trial's summary node."""
        self.top_n: int = top_n
        self.model: SentenceTransformerRerank = SentenceTransformerRerank(
            model=model_name,
            top_n=top_n,
            trust_remote_code=False,
        )
        # Judge trials on title and summary, which beat using the best-matching chunk
        self.summaries: Mapping[str, BaseNode] = summaries

    def rerank(self, query: str, ranking: Sequence[str]) -> list[str]:
        """Return the top_n trials of a ranking in the cross-encoder's order."""
        # The model replaces these placeholder scores with its own cross-encoder scores
        summaries_to_score: list[NodeWithScore] = []
        for nct_id in ranking[: self.top_n]:
            summary_node: BaseNode = self.summaries[nct_id]
            summaries_to_score.append(NodeWithScore(node=summary_node, score=0.0))

        reranked_summaries: list[NodeWithScore] = self.model.postprocess_nodes(
            summaries_to_score,
            query_str=query,
        )
        return rank_trials(reranked_summaries)
