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
  python eval/eval_retrieval.py               # the 75 patients from 2021
  python eval/eval_retrieval.py --year 2022   # the 50 patients from 2022
  python eval/eval_retrieval.py --save "what changed"   # append to eval/retrieval_results.csv
"""
import argparse
import time
from collections import Counter
from collections.abc import Collection
from pathlib import Path

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore

from eval.dataset import load_judged_patients
from eval.metrics import (
    ELIGIBLE,
    MAX_K,
    ConfigScore,
    Labels,
    print_table,
    save_scores,
    score_config,
)
from retrieval.indexes import (
    inspect_index_coverage,
    load_all_retrievers,
    load_trial_summaries,
)
from retrieval.ranking import TrialReranker, rank_trials
from retrieval.search import CHUNK_DEPTH

# Save retrieval benchmarks alongside agent eval results in eval/
RESULTS_FILE: Path = Path(__file__).resolve().parent / "retrieval_results.csv"

# Each retriever is scored twice from the same hits: with all sections, then without exclusions
SECTION_VARIANTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("", ()),
    (" - no exclusion", ("exclusion",)),
)

# Output config name -> base config name whose already-computed ranking gets reranked.
# Reranking runs on embeddings because embeddings beat hybrid search on TREC 2021.
RERANK_TARGETS: dict[str, str] = {
    "embeddings + rerank": "embeddings",
    "embeddings - no excl + rerank": "embeddings - no exclusion",
}


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the retrieval benchmark."""
    parser = argparse.ArgumentParser(description="Score retrieval against TREC judgments.")
    parser.add_argument(
        "--save",
        metavar="NOTE",
        help="append the scores to eval/retrieval_results.csv",
    )
    parser.add_argument(
        "--year",
        type=int,
        choices=[2021, 2022],
        default=2021,
        help="which TREC patients to score",
    )
    return parser.parse_args()


def search_all_patients(
    retriever: BaseRetriever,
    patients: dict[str, str],
) -> tuple[dict[str, list[NodeWithScore]], dict[str, float]]:
    """Return ({patient_id: hits}, {patient_id: milliseconds taken})."""
    retriever.retrieve("warm up")  # keep one-off loading costs out of the timings

    hits: dict[str, list[NodeWithScore]] = {}
    times_ms: dict[str, float] = {}
    for patient_id, text in patients.items():
        start: float = time.perf_counter()
        hits[patient_id] = retriever.retrieve(text)
        times_ms[patient_id] = (time.perf_counter() - start) * 1000.0
    return hits, times_ms


def run_all_searches(
    retrievers: dict[str, BaseRetriever],
    patients: dict[str, str],
) -> tuple[dict[str, dict[str, list[NodeWithScore]]], dict[str, dict[str, float]]]:
    """Run every retriever once across all patients, returning (all_hits, all_times)."""
    all_hits: dict[str, dict[str, list[NodeWithScore]]] = {}
    all_times: dict[str, dict[str, float]] = {}
    for name, retriever in retrievers.items():
        all_hits[name], all_times[name] = search_all_patients(retriever, patients)
    return all_hits, all_times


def rank_all_patients(
    hits: dict[str, list[NodeWithScore]],
    skip_sections: Collection[str] = (),
) -> dict[str, list[str]]:
    """Turn each patient's hits into their top MAX_K trials."""
    rankings: dict[str, list[str]] = {}
    for patient_id, patient_hits in hits.items():
        ranking: list[str] = rank_trials(patient_hits, skip_sections)
        rankings[patient_id] = ranking[:MAX_K]
    return rankings


def rerank_all_patients(
    reranker: TrialReranker,
    patients: dict[str, str],
    rankings: dict[str, list[str]],
) -> tuple[dict[str, list[str]], dict[str, float]]:
    """Return ({patient_id: reranked trials}, {patient_id: milliseconds taken})."""
    # Keep one-off loading costs out of the timings
    first_patient_id: str = list(patients)[0]
    reranker.rerank("warm up", rankings[first_patient_id])

    reranked: dict[str, list[str]] = {}
    times_ms: dict[str, float] = {}
    for patient_id, text in patients.items():
        start: float = time.perf_counter()
        reranked[patient_id] = reranker.rerank(text, rankings[patient_id])
        times_ms[patient_id] = (time.perf_counter() - start) * 1000.0
    return reranked, times_ms


def warn_if_too_short(
    config: str,
    rankings: dict[str, list[str]],
    trial_count: int,
) -> None:
    """Warn if CHUNK_DEPTH was too small to fill a ranking, as that lowers Recall@50."""
    expected_length: int = min(MAX_K, trial_count)
    for ranking in rankings.values():
        if len(ranking) < expected_length:
            print(f"Note: {config} ranked fewer than {expected_length} trials for some patients")
            return


def score_base_configs(
    all_hits: dict[str, dict[str, list[NodeWithScore]]],
    all_times: dict[str, dict[str, float]],
    labels: dict[str, Labels],
    trial_count: int,
) -> tuple[list[ConfigScore], dict[str, dict[str, list[str]]]]:
    """Rank and score each retriever variant once, returning (scores, base_rankings).

    Saving base_rankings avoids recomputing the same rankings again before reranking.
    """
    scores: list[ConfigScore] = []
    base_rankings: dict[str, dict[str, list[str]]] = {}
    baseline: ConfigScore | None = None

    for name, hits in all_hits.items():
        # Both section variants reuse the same search hits, so they share timings
        times_ms: list[float] = list(all_times[name].values())
        for suffix, skip_sections in SECTION_VARIANTS:
            config: str = name + suffix
            rankings: dict[str, list[str]] = rank_all_patients(hits, skip_sections)
            base_rankings[config] = rankings
            warn_if_too_short(config, rankings, trial_count)

            score: ConfigScore = score_config(config, rankings, labels, times_ms, baseline)
            scores.append(score)
            # The first config scored is the baseline the others are compared against
            if baseline is None:
                baseline = score

    return scores, base_rankings


def score_reranked_configs(
    reranker: TrialReranker,
    patients: dict[str, str],
    base_rankings: dict[str, dict[str, list[str]]],
    search_times: dict[str, float],
    rerank_targets: dict[str, str],
    labels: dict[str, Labels],
    baseline: ConfigScore,
) -> list[ConfigScore]:
    """Rerank already-computed base rankings and score each resulting config.

    Reranking only reorders the top MAX_K trials, so Recall@50 cannot change,
    while skipping exclusion criteria changes which trials enter the top MAX_K.
    """
    rerank_scores: list[ConfigScore] = []
    for config, source_config in rerank_targets.items():
        rankings: dict[str, list[str]] = base_rankings[source_config]
        reranked, rerank_times = rerank_all_patients(reranker, patients, rankings)

        # Reranking runs after the search, so a patient's total time is the sum of both
        total_times: list[float] = []
        for patient_id in patients:
            total_times.append(search_times[patient_id] + rerank_times[patient_id])
        rerank_scores.append(score_config(config, reranked, labels, total_times, baseline))
    return rerank_scores


def print_coverage(
    trial_count: int,
    section_counts: Counter[str],
    labels: dict[str, Labels],
) -> None:
    """Print what is indexed and how much evidence is behind the scores."""
    eligible_count: int = 0
    for patient_labels in labels.values():
        for label in patient_labels.values():
            if label == ELIGIBLE:
                eligible_count += 1

    print(f"Index: {trial_count} trials, {section_counts.total()} chunks", dict(section_counts))
    print(f"Scoring {len(labels)} patients with {eligible_count} eligible patient-trial pairs\n")


def main() -> None:
    """Load the indexes, score each search config, and print or save the results."""
    args: argparse.Namespace = parse_args()

    store, retrievers = load_all_retrievers(CHUNK_DEPTH)

    # Read coverage stats from the index itself so the report matches what is searched
    trials, section_counts = inspect_index_coverage(store)
    patients, labels = load_judged_patients(trials, args.year)
    if len(patients) < 2:
        raise SystemExit(
            "Too few patients have an eligible trial in the index. Index more trials."
        )
    print_coverage(len(trials), section_counts, labels)

    # 1. Run each retriever once across all patients
    all_hits, all_times = run_all_searches(retrievers, patients)

    # 2. Rank and score every retriever (with and without exclusion criteria)
    scores, base_rankings = score_base_configs(all_hits, all_times, labels, len(trials))

    # 3. Rerank the already-computed embedding rankings and score them
    summaries = load_trial_summaries(store)
    reranker = TrialReranker(summaries, top_n=MAX_K)
    rerank_scores: list[ConfigScore] = score_reranked_configs(
        reranker=reranker,
        patients=patients,
        base_rankings=base_rankings,
        search_times=all_times["embeddings"],
        rerank_targets=RERANK_TARGETS,
        labels=labels,
        baseline=scores[0],
    )
    scores.extend(rerank_scores)

    # 4. Report
    print_table(scores, len(trials))
    if args.save is not None:
        save_scores(
            scores,
            args.save,
            len(trials),
            section_counts.total(),
            len(patients),
            RESULTS_FILE,
        )


if __name__ == "__main__":
    main()
