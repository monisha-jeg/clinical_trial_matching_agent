"""Score trial retrieval against the TREC 2021 or 2022 expert judgments.

Uses each patient description as a query and compares embedding, keyword (BM25)
and hybrid search, with and without exclusion criteria, plus embedding search
with reranking (also with and without exclusion criteria). Reports:

  Recall@K  share of the patient's eligible trials found in the top K
  nDCG@10   ranking quality of the top 10 (eligible = 2, excluded = 1, else 0)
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
import csv
import math
import sqlite3
import time
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median, quantiles, stdev

from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore

from retrieval import TrialReranker, load_retrievers, rank_trials

# Build paths from this file's location (repo root is one level above retrieval/)
# so the script works from any directory
REPO_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = REPO_DIR / "data"
RESULTS_FILE: Path = Path(__file__).resolve().parent / "results.csv"

ELIGIBLE: int = 2  # judgment labels: 0 = not relevant, 1 = excluded, 2 = eligible
MAX_K: int = 50  # longest trial ranking any metric needs
CHUNK_DEPTH: int = 1000  # chunks fetched per query; many chunks share a trial


# One patient's judgments, as {nct_id: label}
Labels = dict[str, int]


@dataclass
class ConfigScore:
    """How well one search config did, averaged over all patients."""

    config: str
    recall_at_10: float
    recall_at_50: float
    ndcg_at_10: float
    ndcg_error: float  # standard error of ndcg_at_10
    gain: float        # nDCG@10 gain over the first config
    gain_error: float  # standard error of gain
    median_ms: float
    p95_ms: float
    ndcg_per_patient: list[float]  # used to work out the gain of other configs


def recall_at(ranking: Sequence[str], labels: Labels, k: int) -> float:
    """Share of eligible trials that appear in the top k."""
    eligible: set[str] = set()
    for nct_id, label in labels.items():
        if label == ELIGIBLE:
            eligible.add(nct_id)

    found = eligible.intersection(ranking[:k])
    return len(found) / len(eligible)


def discounted_gain(gains: Sequence[int]) -> float:
    """Add up gains, counting each one for less the further down the ranking it is."""
    total = 0.0
    for position, gain in enumerate(gains, start=1):
        # Position 1 is divided by log2(2) = 1, position 3 by log2(4) = 2, and so on
        total += gain / math.log2(position + 1)
    return total


def ndcg_at(ranking: Sequence[str], labels: Labels, k: int) -> float:
    """Discounted gain of the top k, relative to the best possible ordering."""
    # A trial's gain is its label. Trials with no judgment count as not relevant
    actual_gains: list[int] = []
    for nct_id in ranking[:k]:
        actual_gains.append(labels.get(nct_id, 0))

    # The best possible ranking puts the highest labels first
    best_gains = sorted(labels.values(), reverse=True)[:k]

    return discounted_gain(actual_gains) / discounted_gain(best_gains)


def standard_error(values: Sequence[float]) -> float:
    """How far the average of these values could be off by chance."""
    return stdev(values) / math.sqrt(len(values))


def load_judged_patients(
    indexed_trials: Collection[str], year: int
) -> tuple[dict[str, str], dict[str, Labels]]:
    """Return ({patient_id: text}, {patient_id: labels}) for one year's patients we can score."""
    # Open read-only so an evaluation can never change the data
    database_uri = (DATA_DIR / "trials.db").as_uri() + "?mode=ro"
    db = sqlite3.connect(database_uri, uri=True)
    judgment_rows = db.execute("SELECT patient_id, nct_id, label FROM judgments").fetchall()
    patient_rows = db.execute(
        "SELECT patient_id, text FROM patients WHERE year = ?", (year,)
    ).fetchall()
    db.close()

    # Search cannot find a trial that is not indexed, so leave those judgments out
    all_labels: dict[str, Labels] = {}
    for patient_id, nct_id, label in judgment_rows:
        if nct_id in indexed_trials:
            all_labels.setdefault(patient_id, {})
            all_labels[patient_id][nct_id] = label

    # Recall is undefined for patients with no eligible trial, so leave them out
    patients: dict[str, str] = {}
    labels: dict[str, Labels] = {}
    for patient_id, text in patient_rows:
        patient_labels = all_labels.get(patient_id, {})
        if ELIGIBLE in patient_labels.values():
            patients[patient_id] = text
            labels[patient_id] = patient_labels
    return patients, labels


def score_config(
    config: str,
    rankings: dict[str, list[str]],
    labels: dict[str, Labels],
    times_ms: Sequence[float],
    baseline: ConfigScore | None,
) -> ConfigScore:
    """Average the metrics over all patients. A baseline of None means this is the first config."""
    recall_10: list[float] = []
    recall_50: list[float] = []
    ndcg: list[float] = []
    for patient_id, patient_labels in labels.items():
        ranking = rankings[patient_id]
        recall_10.append(recall_at(ranking, patient_labels, 10))
        recall_50.append(recall_at(ranking, patient_labels, 50))
        ndcg.append(ndcg_at(ranking, patient_labels, 10))

    # Comparing the same patients cancels out how hard each one is, which shows
    # smaller differences than comparing two averages would
    if baseline is None:
        gains = [0.0] * len(ndcg)
    else:
        gains = []
        for this_ndcg, baseline_ndcg in zip(ndcg, baseline.ndcg_per_patient):
            gains.append(this_ndcg - baseline_ndcg)

    # Cutting the times into 20 equal groups puts the last cut at 95%
    p95_ms = quantiles(times_ms, n=20, method="inclusive")[-1]

    return ConfigScore(
        config=config,
        recall_at_10=mean(recall_10),
        recall_at_50=mean(recall_50),
        ndcg_at_10=mean(ndcg),
        ndcg_error=standard_error(ndcg),
        gain=mean(gains),
        gain_error=standard_error(gains),
        median_ms=median(times_ms),
        p95_ms=p95_ms,
        ndcg_per_patient=ndcg,
    )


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


def print_table(scores: Sequence[ConfigScore], trial_count: int) -> None:
    """Print one line per config. Numbers after the colons are column widths."""
    print(
        f"{'config':<30}"
        f"{'Recall@10':>10}"
        f"{'Recall@50':>10}"
        f"{'nDCG@10':>9}"
        f"{'vs first':>17}"
        f"{'p50 ms':>8}"
        f"{'p95 ms':>8}"
    )
    for i, score in enumerate(scores):
        # The first config is the one the others are compared with
        if i == 0:
            gain = "-"
        else:
            gain = f"{score.gain:+.3f} ± {score.gain_error:.3f}"
        print(
            f"{score.config:<30}"
            f"{score.recall_at_10:>10.3f}"
            f"{score.recall_at_50:>10.3f}"
            f"{score.ndcg_at_10:>9.3f}"
            f"{gain:>17}"
            f"{score.median_ms:>8.0f}"
            f"{score.p95_ms:>8.0f}"
        )

    # Expected recall from picking trials at random, as a floor to compare with
    random_recall_at_10 = min(1, 10 / trial_count)
    random_recall_at_50 = min(1, 50 / trial_count)
    print(f"{'(random order)':<30}{random_recall_at_10:>10.3f}{random_recall_at_50:>10.3f}")
    print("\n± is one standard error. A gain under about two of them may be noise.")


def save_scores(
    scores: Sequence[ConfigScore], note: str, trial_count: int, chunk_count: int, patient_count: int
) -> None:
    """Append one line per config to results.csv, so runs can be compared over time."""
    # Keep these columns fixed, so new runs line up with lines already in the file
    column_names = [
        "date", "note", "trials", "chunks", "patients", "config",
        "recall@10", "recall@50", "ndcg@10", "ndcg_se", "p50_ms", "p95_ms",
    ]
    date = datetime.now().isoformat(timespec="seconds")
    is_new_file = not RESULTS_FILE.exists()

    with open(RESULTS_FILE, "a", newline="") as results_file:
        writer = csv.writer(results_file)
        if is_new_file:
            writer.writerow(column_names)
        for score in scores:
            # Same order as column_names
            writer.writerow([
                date,
                note,
                trial_count,
                chunk_count,
                patient_count,
                score.config,
                round(score.recall_at_10, 4),
                round(score.recall_at_50, 4),
                round(score.ndcg_at_10, 4),
                round(score.ndcg_error, 4),
                round(score.median_ms, 4),
                round(score.p95_ms, 4),
            ])
    print("Saved to", RESULTS_FILE)


def main() -> None:
    """Load the indexes, score each search config, and print or save the results."""
    parser = argparse.ArgumentParser(description="Score retrieval against TREC judgments.")
    parser.add_argument("--save", metavar="NOTE", help="append the scores to retrieval/results.csv")
    parser.add_argument(
        "--year", type=int, choices=[2021, 2022], default=2021, help="which TREC patients to score"
    )
    args = parser.parse_args()

    store, retrievers = load_retrievers(CHUNK_DEPTH)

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
        save_scores(scores, args.save, len(trials), section_counts.total(), len(patients))


if __name__ == "__main__":
    main()
