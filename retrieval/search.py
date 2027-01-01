"""High-level trial search facade for one patient.

  1. Search with each query and merge the results into one ranking (RRF).
  2. Drop trials whose age or sex limits rule the patient out.
  3. Rerank the best of the rest against the full patient note.

Uses the setup that scored best in eval/retrieval_results.csv: embedding search
that ignores exclusion criteria, followed by MedCPT reranking. Run
indexing/build_index.py first.

  search = get_trial_search()
  trials = search.get_trials_for_patient(queries, note, age_years=58, sex="female")

Usage:
  python retrieval/search.py    # print the trials found for a sample patient
"""
import sqlite3
from collections.abc import Sequence
from functools import cache

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import BaseNode, NodeWithScore
from llama_index.vector_stores.lancedb import LanceDBVectorStore

from retrieval.age_filtering import keep_allowed_trials
from retrieval.indexes import (
    count_chunks,
    load_embedding_retriever,
    load_trial_summaries,
    load_trials_from_store,
)
from retrieval.models import DATABASE, Trial
from retrieval.ranking import TrialReranker, merge_rankings, rank_trials

CHUNK_DEPTH: int = 1000  # chunks fetched per query; many chunks share a trial
RERANK_COUNT: int = 50  # trials the slow reranker reads
CANDIDATE_COUNT: int = 10  # trials passed on to be judged, each costing LLM calls


class TrialSearch:
    """Loads the search indexes and models once, then finds trials for any patient."""

    def __init__(self) -> None:
        """Load the embedding index, trial summaries, and reranker (takes several seconds)."""
        store, retriever = load_embedding_retriever(CHUNK_DEPTH)
        self.store: LanceDBVectorStore = store
        self.retriever: BaseRetriever = retriever
        self.chunk_count: int = count_chunks(store)
        self._summaries: dict[str, BaseNode] = load_trial_summaries(store)
        self.reranker: TrialReranker = TrialReranker(self._summaries, top_n=RERANK_COUNT)

    def indexed_trial_ids(self) -> set[str]:
        """Return the set of NCT IDs currently present in the embedding index."""
        # Every indexed trial has a summary chunk, so the summary keys list all trials
        return set(self._summaries.keys())

    def get_trials_for_patient(
        self,
        queries: Sequence[str],
        patient_note: str,
        age_years: float | None,
        sex: str | None,
        count: int = CANDIDATE_COUNT,
    ) -> list[str]:
        """Return the NCT IDs of up to count trials for the patient, best first.

        The reranker returns RERANK_COUNT trials, so count cannot usefully exceed that.
        """
        rankings: list[list[str]] = []
        for query in queries:
            hits: list[NodeWithScore] = self.retriever.retrieve(query)
            # A match on an exclusion criterion suggests the patient can not join
            rankings.append(rank_trials(hits, skip_sections=["exclusion"]))

        merged_ranking: list[str] = merge_rankings(rankings)
        # Filter before reranking, so that all reranked trials are possible ones
        allowed_trials: list[str] = keep_allowed_trials(merged_ranking, age_years, sex)
        reranked_trials: list[str] = self.reranker.rerank(patient_note, allowed_trials)
        return reranked_trials[:count]

    def load_trials(self, nct_ids: Sequence[str]) -> list[Trial]:
        """Return the title, summary, and criteria of each trial, in the order given."""
        return load_trials_from_store(self.store, nct_ids)


@cache
def get_trial_search() -> TrialSearch:
    """Return the search instance, loading it on the first call and reusing it after."""
    return TrialSearch()


def main() -> None:
    """Search for a sample patient and print the trials found, best first."""
    patient_note: str = (
        "58-year-old woman with type 2 diabetes and chronic kidney disease, on metformin. "
        "Her blood sugar is still poorly controlled."
    )
    queries: list[str] = [
        "type 2 diabetes with chronic kidney disease",
        "uncontrolled type 2 diabetes",
    ]
    trials: list[str] = get_trial_search().get_trials_for_patient(
        queries, patient_note, age_years=58, sex="female"
    )

    database: sqlite3.Connection = sqlite3.connect(DATABASE)
    try:
        for nct_id in trials:
            row = database.execute(
                "SELECT brief_title, min_age, max_age, sex FROM trials WHERE nct_id = ?",
                (nct_id,),
            ).fetchone()
            title, min_age, max_age, sex = row
            print(f"{nct_id}  {title}  (ages {min_age} to {max_age}, sex: {sex})")
    finally:
        database.close()


if __name__ == "__main__":
    main()
