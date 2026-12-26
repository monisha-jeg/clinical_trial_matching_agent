"""Shared TREC Clinical Trials scoring, table printing, and CSV saving.

Shared by retrieval/eval_retrieval.py (which compares search methods) and
eval/evaluate.py (which compares retrieval against the agent). This is not a
script to run on its own.

Metrics reported for each configuration:
  P@10      share of the top 10 trials the patient is eligible for
  Recall@K  share of the patient's eligible trials found in the top K. Patients have
            about 60-75 eligible trials each, so even perfect search gets a low Recall@10
  nDCG@10   ranking quality of the top 10 (eligible = 2, excluded = 1, else 0)
  Elig>Excl how often an eligible trial ranks above an excluded one (0.5 = guessing)
  vs first  nDCG@10 gain over the first config, compared patient by patient
  p50/p95   latency per patient, in milliseconds
"""
import csv
import math
import sqlite3
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean, median, quantiles, stdev

# Build paths from this file's location (repo root is one level above scoring/)
# so imports work from any directory
REPO_DIR: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = REPO_DIR / "data"

# Judgment labels. The third one, 0, means not relevant
ELIGIBLE: int = 2
EXCLUDED: int = 1  # right condition, but the patient does not meet the criteria
MAX_K: int = 50  # longest trial ranking any metric needs

# One patient's judgments, as {nct_id: label}
Labels = dict[str, int]


@dataclass
class ConfigScore:
    """How well one configuration did, averaged over all patients."""

    config: str
    precision_at_10: float
    recall_at_10: float
    recall_at_50: float
    ndcg_at_10: float
    ndcg_error: float  # standard error of ndcg_at_10
    eligible_first: float  # how often eligible trials rank above excluded ones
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


def precision_at(ranking: Sequence[str], labels: Labels, k: int) -> float:
    """Share of the top k that is eligible. Trials with no judgment count as misses."""
    eligible_count = 0
    for nct_id in ranking[:k]:
        if labels.get(nct_id) == ELIGIBLE:
            eligible_count += 1
    return eligible_count / k


def eligible_first_rate(ranking: Sequence[str], labels: Labels) -> float | None:
    """How often an eligible trial ranks above an excluded one, over all such pairs.

    Looks only at trials in the ranking. Returns None if it has no such pair.
    """
    eligible_so_far = 0
    excluded_count = 0
    correct_pairs = 0
    for nct_id in ranking:
        label = labels.get(nct_id)
        if label == ELIGIBLE:
            eligible_so_far += 1
        elif label == EXCLUDED:
            excluded_count += 1
            # Every eligible trial seen before this one is correctly ranked above it
            correct_pairs += eligible_so_far

    pair_count = eligible_so_far * excluded_count
    if pair_count == 0:
        return None
    return correct_pairs / pair_count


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
    precision_10: list[float] = []
    recall_10: list[float] = []
    recall_50: list[float] = []
    ndcg: list[float] = []
    eligible_first: list[float] = []
    for patient_id, patient_labels in labels.items():
        ranking = rankings[patient_id]
        precision_10.append(precision_at(ranking, patient_labels, 10))
        recall_10.append(recall_at(ranking, patient_labels, 10))
        recall_50.append(recall_at(ranking, patient_labels, 50))
        ndcg.append(ndcg_at(ranking, patient_labels, 10))
        # Skip patients with no eligible or no excluded trial in their ranking
        patient_rate = eligible_first_rate(ranking, patient_labels)
        if patient_rate is not None:
            eligible_first.append(patient_rate)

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
        precision_at_10=mean(precision_10),
        recall_at_10=mean(recall_10),
        recall_at_50=mean(recall_50),
        ndcg_at_10=mean(ndcg),
        ndcg_error=standard_error(ndcg),
        # Not a number if no patient could be scored, rather than a misleading 0
        eligible_first=mean(eligible_first) if eligible_first else math.nan,
        gain=mean(gains),
        gain_error=standard_error(gains),
        median_ms=median(times_ms),
        p95_ms=p95_ms,
        ndcg_per_patient=ndcg,
    )


def print_table(scores: Sequence[ConfigScore], trial_count: int) -> None:
    """Print one line per config. Numbers after the colons are column widths."""
    print(
        f"{'config':<30}"
        f"{'P@10':>7}"
        f"{'Recall@10':>10}"
        f"{'Recall@50':>10}"
        f"{'nDCG@10':>9}"
        f"{'vs first':>17}"
        f"{'Elig>Excl':>11}"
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
            f"{score.precision_at_10:>7.3f}"
            f"{score.recall_at_10:>10.3f}"
            f"{score.recall_at_50:>10.3f}"
            f"{score.ndcg_at_10:>9.3f}"
            f"{gain:>17}"
            f"{score.eligible_first:>11.3f}"
            f"{score.median_ms:>8.0f}"
            f"{score.p95_ms:>8.0f}"
        )

    # Expected recall from picking trials at random, as a floor to compare with
    random_recall_at_10 = min(1, 10 / trial_count)
    random_recall_at_50 = min(1, 50 / trial_count)
    print(f"{'(random order)':<37}{random_recall_at_10:>10.3f}{random_recall_at_50:>10.3f}")
    print("\n± is one standard error. A gain under about two of them may be noise.")


def save_scores(
    scores: Sequence[ConfigScore],
    note: str,
    trial_count: int,
    chunk_count: int,
    patient_count: int,
    results_file: Path,
) -> None:
    """Append one line per config to a results file, so runs can be compared over time."""
    # Keep the order of these columns, so new runs line up with lines already in the
    # file. Add any new column at the end
    column_names = [
        "date", "note", "trials", "chunks", "patients", "config",
        "recall@10", "recall@50", "ndcg@10", "ndcg_se", "p50_ms", "p95_ms",
        "precision@10", "eligible_first",
    ]
    date = datetime.now().isoformat(timespec="seconds")
    is_new_file = not results_file.exists()

    with open(results_file, "a", newline="") as open_file:
        writer = csv.writer(open_file)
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
                round(score.precision_at_10, 4),
                round(score.eligible_first, 4),
            ])
    print("Saved to", results_file)
