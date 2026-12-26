"""Score trial retrieval against the TREC 2021 or 2022 expert judgments.

Uses each patient description as a query and compares embedding, keyword (BM25)
and hybrid search, with and without exclusion criteria, plus embedding search
with reranking (also with and without exclusion criteria). Reports:

  P@10      share of the top 10 trials the patient is eligible for
  Recall@K  share of the patient's eligible trials found in the top K. Patients have
            about 75 eligible trials each, so even perfect search gets a low Recall@10
  nDCG@10   ranking quality of the top 10 (eligible = 2, excluded = 1, else 0)
  Elig>Excl how often an eligible trial ranks above an excluded one (0.5 = guessing)
  vs first  nDCG@10 gain over the first config, compared patient by patient
  p50/p95   retrieval time per patient, in milliseconds

Only judgments for indexed trials count, and only patients with at least one
eligible trial in the index are scored. Scores from indexes of different sizes
are therefore not comparable. Run indexing/build_index.py first.

Usage:
  python retrieval/eval_retrieval.py               # the 75 patients from 2021
  python retrieval/eval_retrieval.py --year 2022   # the 50 patients from 2022
  python retrieval/eval_retrieval.py --save "what changed"   # append to retrieval/results.csv
"""
import argparse
import sys
import time
from collections import Counter
from collections.abc import Collection
from pathlib import Path

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore

from retrieval import TrialReranker, load_all_retrievers, rank_trials

# Build paths from this file's location (repo root is one level above retrieval/)
# so the script works from any directory
REPO_DIR: Path = Path(__file__).resolve().parents[1]
RESULTS_FILE: Path = Path(__file__).resolve().parent / "results.csv"

# Python only looks for imports next to the script being run, so add scoring/
sys.path.append(str(REPO_DIR / "scoring"))
from metrics import (  # noqa: E402
    ELIGIBLE,
    MAX_K,
    ConfigScore,
    Labels,
    load_judged_patients,
    print_table,
    save_scores,
    score_config,
)

CHUNK_DEPTH: int = 1000  # chunks fetched per query; many chunks share a trial


def search_all_patients(
    retriever: BaseRetriever, patients: dict[str, str]
) -> tuple[dict[str, list[NodeWithScore]], dict[str, float]]:
    """Return ({patient_id: hits}, {patient_id: milliseconds taken})."""
    retriever.retrieve("warm up")  # keep one-off loading costs out of the timings

    hits: dict[str, list[NodeWithScore]] = {}
    times_ms: dict[str, float] = {}
    for patient_id, text in patients.items():
        start = time.perf_counter()
        hits[patient_id] = retriever.retrieve(text)
        times_ms[patient_id] = (time.perf_counter() - start) * 1000
    return hits, times_ms


def rank_all_patients(
    hits: dict[str, list[NodeWithScore]], skip_sections: Collection[str] = ()
) -> dict[str, list[str]]:
    """Turn each patient's hits into their top MAX_K trials."""
    rankings: dict[str, list[str]] = {}
    for patient_id, patient_hits in hits.items():
        ranking = rank_trials(patient_hits, skip_sections)
        rankings[patient_id] = ranking[:MAX_K]
    return rankings


def rerank_all_patients(
    reranker: TrialReranker, patients: dict[str, str], rankings: dict[str, list[str]]
) -> tuple[dict[str, list[str]], dict[str, float]]:
    """Return ({patient_id: reranked trials}, {patient_id: milliseconds taken})."""
    # Keep one-off loading costs out of the timings
    first_patient_id = list(patients)[0]
    reranker.rerank("warm up", rankings[first_patient_id])

    reranked: dict[str, list[str]] = {}
    times_ms: dict[str, float] = {}
    for patient_id, text in patients.items():
        start = time.perf_counter()
        reranked[patient_id] = reranker.rerank(text, rankings[patient_id])
        times_ms[patient_id] = (time.perf_counter() - start) * 1000
    return reranked, times_ms


def warn_if_too_short(config: str, rankings: dict[str, list[str]], trial_count: int) -> None:
    """Warn if CHUNK_DEPTH was too small to fill a ranking, as that lowers Recall@50."""
    expected_length = min(MAX_K, trial_count)
    for ranking in rankings.values():
        if len(ranking) < expected_length:
            print(f"Note: {config} ranked fewer than {expected_length} trials for some patients")
            return


def print_coverage(
    trial_count: int, section_counts: Counter[str], labels: dict[str, Labels]
) -> None:
    """Print what is indexed and how much evidence is behind the scores."""
    eligible_count = 0
    for patient_labels in labels.values():
        for label in patient_labels.values():
            if label == ELIGIBLE:
                eligible_count += 1

    print(f"Index: {trial_count} trials, {section_counts.total()} chunks", dict(section_counts))
    print(f"Scoring {len(labels)} patients with {eligible_count} eligible patient-trial pairs\n")


def main() -> None:
    """Load the indexes, score each search config, and print or save the results."""
    parser = argparse.ArgumentParser(description="Score retrieval against TREC judgments.")
    parser.add_argument("--save", metavar="NOTE", help="append the scores to retrieval/results.csv")
    parser.add_argument(
        "--year", type=int, choices=[2021, 2022], default=2021, help="which TREC patients to score"
    )
    args = parser.parse_args()

    store, retrievers = load_all_retrievers(CHUNK_DEPTH)

    # Read the chunk details from the index itself, so the report describes
    # what is actually being searched
    trials: set[str] = set()
    section_counts: Counter[str] = Counter()
    # Fetch only the two columns needed, as the text and embeddings are large
    columns = {"nct_id": "metadata.nct_id", "section_type": "metadata.section_type"}
    for chunk in store.table.search().select(columns).to_list():
        trials.add(chunk["nct_id"])
        section_counts[chunk["section_type"]] += 1

    patients, labels = load_judged_patients(trials, args.year)
    if len(patients) < 2:
        raise SystemExit("Too few patients have an eligible trial in the index. Index more trials.")
    print_coverage(len(trials), section_counts, labels)

    # 1. Search with each retriever
    all_hits: dict[str, dict[str, list[NodeWithScore]]] = {}  # {retriever: {patient_id: hits}}
    all_times: dict[str, dict[str, float]] = {}  # {retriever: {patient_id: milliseconds}}
    for name, retriever in retrievers.items():
        all_hits[name], all_times[name] = search_all_patients(retriever, patients)

    # 2. Score each search twice: with every chunk, then without exclusion criteria.
    # Both use the same hits, so they share the same timings
    scores: list[ConfigScore] = []
    baseline: ConfigScore | None = None
    for name in retrievers:
        times_ms = list(all_times[name].values())

        rankings = rank_all_patients(all_hits[name])
        warn_if_too_short(name, rankings, len(trials))
        score = score_config(name, rankings, labels, times_ms, baseline)
        scores.append(score)
        # The first config scored is the one the others are compared with
        if baseline is None:
            baseline = score

        config = name + " - no exclusion"
        rankings = rank_all_patients(all_hits[name], skip_sections=["exclusion"])
        warn_if_too_short(config, rankings, len(trials))
        scores.append(score_config(config, rankings, labels, times_ms, baseline))

    # 3. Rerank the embedding results and score them, as embeddings beat hybrid search
    # on the 2021 patients. This only reorders the top MAX_K trials, so Recall@50
    # cannot change. Skipping exclusion criteria changes which trials get reranked
    reranker = TrialReranker(store, top_n=MAX_K)
    rankings_to_rerank: dict[str, dict[str, list[str]]] = {
        "embeddings + rerank": rank_all_patients(all_hits["embeddings"]),
        "embeddings - no excl + rerank": rank_all_patients(
            all_hits["embeddings"], skip_sections=["exclusion"]
        ),
    }
    for config, rankings in rankings_to_rerank.items():
        reranked, rerank_times = rerank_all_patients(reranker, patients, rankings)

        # Reranking runs after the search, so a patient's total time is the sum of both
        total_times: list[float] = []
        for patient_id in patients:
            total_times.append(all_times["embeddings"][patient_id] + rerank_times[patient_id])
        scores.append(score_config(config, reranked, labels, total_times, baseline))

    # 4. Report
    print_table(scores, len(trials))
    if args.save is not None:
        save_scores(
            scores, args.save, len(trials), section_counts.total(), len(patients), RESULTS_FILE
        )


if __name__ == "__main__":
    main()
