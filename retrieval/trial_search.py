"""Find candidate trials for one patient, using the search in retrieval.py.

  1. Search with each query and merge the results into one ranking.
  2. Drop trials whose age or sex limits rule the patient out.
  3. Rerank the best of the rest against the full patient note.

Uses the setup that scored best in retrieval/results.csv: embedding search that
ignores exclusion criteria, then reranking. Run indexing/build_index.py first.

  search = get_trial_search()
  trials = search.get_trials_for_patient(queries, note, age_years=58, sex="female")

Usage:
  python retrieval/trial_search.py    # print the trials found for a sample patient
"""
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import MetadataMode
from llama_index.vector_stores.lancedb import LanceDBVectorStore

from retrieval import (
    DATA_DIR,
    TrialReranker,
    count_chunks,
    load_embedding_retriever,
    rank_trials,
)

DATABASE: Path = DATA_DIR / "trials.db"

CHUNK_DEPTH: int = 1000  # chunks fetched per query; many chunks share a trial
RERANK_COUNT: int = 50  # trials the slow reranker reads
CANDIDATE_COUNT: int = 10  # trials passed on to be judged, each costing LLM calls

RRF_CONSTANT: int = 60  # the usual value; larger means top ranks matter less

# How many of each unit make a year, for ages such as "18 Years" or "6 Months"
UNITS_PER_YEAR: dict[str, float] = {
    "year": 1,
    "month": 12,
    "week": 52.18,
    "day": 365.25,
    "hour": 365.25 * 24,
    "minute": 365.25 * 24 * 60,
}
# Allow 1% for rounding: the model writes 7 months as 0.5833 years, slightly below an
# exact 7/12. A fixed allowance would be too loose for newborns, whose limits are in days.
AGE_TOLERANCE: float = 0.01


@dataclass
class Criterion:
    """One eligibility criterion of a trial."""

    section: str   # "inclusion", "exclusion" or "unspecified"
    category: str  # sub-heading such as "Renal", or "" if there is none
    text: str


@dataclass
class Trial:
    """The parts of a trial needed to judge whether a patient can join."""

    nct_id: str
    title: str = ""
    summary: str = ""
    criteria: list[Criterion] = field(default_factory=list)


def age_in_years(age_text: str) -> float | None:
    """Turn an age limit such as "6 Months" into years, or None if there is no limit."""
    if age_text in ("", "N/A"):
        return None
    number, unit = age_text.split()
    singular_unit = unit.lower().removesuffix("s")
    return float(number) / UNITS_PER_YEAR[singular_unit]


def accepts_patient(
    min_age: str, max_age: str, trial_sex: str, age_years: float | None, sex: str | None
) -> bool:
    """Return whether a trial's age and sex limits allow the patient.

    Anything unknown about the patient or the trial counts as allowed.
    """
    if sex is not None and trial_sex in ("Female", "Male"):
        if trial_sex.lower() != sex:
            return False

    if age_years is not None:
        youngest = age_in_years(min_age)
        oldest = age_in_years(max_age)
        if youngest is not None and age_years < youngest * (1 - AGE_TOLERANCE):
            return False
        if oldest is not None and age_years > oldest * (1 + AGE_TOLERANCE):
            return False
    return True


def keep_allowed_trials(
    ranking: Sequence[str], age_years: float | None, sex: str | None
) -> list[str]:
    """Return the ranking without trials whose age or sex limits rule the patient out."""
    # Opened on each call because SQLite connections cannot be shared between threads
    database = sqlite3.connect(DATABASE)
    allowed_trials: list[str] = []
    for nct_id in ranking:
        min_age, max_age, trial_sex = database.execute(
            "SELECT min_age, max_age, sex FROM trials WHERE nct_id = ?", (nct_id,)
        ).fetchone()
        if accepts_patient(min_age, max_age, trial_sex, age_years, sex):
            allowed_trials.append(nct_id)
    database.close()
    return allowed_trials


def merge_rankings(rankings: Sequence[Sequence[str]]) -> list[str]:
    """Combine several rankings into one with reciprocal rank fusion.

    A trial scores 1 / (60 + rank) in each ranking, summed, so trials found by
    several queries rise to the top.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, nct_id in enumerate(ranking, start=1):
            scores[nct_id] = scores.get(nct_id, 0.0) + 1 / (RRF_CONSTANT + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)


class TrialSearch:
    """Loads the search indexes and models once, then finds trials for any patient."""

    def __init__(self) -> None:
        """Load the embedding index and the reranker, which takes several seconds."""
        store, retriever = load_embedding_retriever(CHUNK_DEPTH)
        self.store: LanceDBVectorStore = store
        self.retriever: BaseRetriever = retriever
        self.chunk_count: int = count_chunks(store)
        self.reranker: TrialReranker = TrialReranker(store, top_n=RERANK_COUNT)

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
            hits = self.retriever.retrieve(query)
            # A match on an exclusion criterion suggests the patient can not join
            rankings.append(rank_trials(hits, skip_sections=["exclusion"]))

        merged_ranking = merge_rankings(rankings)
        # Filter before reranking, so that all reranked trials are possible ones
        allowed_trials = keep_allowed_trials(merged_ranking, age_years, sex)
        reranked_trials = self.reranker.rerank(patient_note, allowed_trials)
        return reranked_trials[:count]

    def load_trials(self, nct_ids: Sequence[str]) -> list[Trial]:
        """Return the title, summary and criteria of each trial, in the order given."""
        if not nct_ids:
            return []

        # The index already holds each trial split into a summary and its criteria
        quoted_ids = ", ".join(f"'{nct_id}'" for nct_id in nct_ids)
        chunks = self.store.get_nodes(where=f"metadata.nct_id IN ({quoted_ids})")
        # The index returns chunks in any order, so restore the order in the trial
        chunks.sort(key=lambda chunk: chunk.metadata["criterion_index"])

        trials: dict[str, Trial] = {}
        for nct_id in nct_ids:
            trials[nct_id] = Trial(nct_id)
        for chunk in chunks:
            trial = trials[chunk.metadata["nct_id"]]
            trial.title = chunk.metadata["title"]
            section = chunk.metadata["section_type"]
            # The title is stored separately, so ask for the text without metadata
            text = chunk.get_content(metadata_mode=MetadataMode.NONE)
            if section == "summary":
                trial.summary = text
            else:
                trial.criteria.append(Criterion(section, chunk.metadata["category"], text))
        return list(trials.values())


@cache
def get_trial_search() -> TrialSearch:
    """Return the search, loading it on the first call and reusing it after that."""
    return TrialSearch()


def main() -> None:
    """Search for a sample patient and print the trials found, best first."""
    patient_note = (
        "58-year-old woman with type 2 diabetes and chronic kidney disease, on metformin. "
        "Her blood sugar is still poorly controlled."
    )
    queries = ["type 2 diabetes with chronic kidney disease", "uncontrolled type 2 diabetes"]
    trials = get_trial_search().get_trials_for_patient(
        queries, patient_note, age_years=58, sex="female"
    )

    database = sqlite3.connect(DATABASE)
    for nct_id in trials:
        title, min_age, max_age, sex = database.execute(
            "SELECT brief_title, min_age, max_age, sex FROM trials WHERE nct_id = ?", (nct_id,)
        ).fetchone()
        print(f"{nct_id}  {title}  (ages {min_age} to {max_age}, sex: {sex})")
    database.close()


if __name__ == "__main__":
    main()
