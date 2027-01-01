"""TREC Clinical Trials dataset loader for evaluation scripts.

Reads patient notes and expert relevance judgments from data/trials.db in
read-only mode so evaluation can never modify the database.
"""
import sqlite3
from collections.abc import Collection
from pathlib import Path

from eval.metrics import ELIGIBLE, Labels
from retrieval.models import DATABASE


def load_judged_patients(
    indexed_trials: Collection[str],
    year: int,
    database_path: Path = DATABASE,
) -> tuple[dict[str, str], dict[str, Labels]]:
    """Return ({patient_id: text}, {patient_id: labels}) for one year's scoreable patients.

    Restricts judgments to trials present in indexed_trials (important when
    evaluating against a partial index), and drops patients with no eligible
    indexed trial since recall is undefined for them.
    """
    # Open read-only so an evaluation can never change the data
    database_uri: str = database_path.as_uri() + "?mode=ro"
    db: sqlite3.Connection = sqlite3.connect(database_uri, uri=True)
    try:
        judgment_rows: list[tuple[str, str, int]] = db.execute(
            "SELECT patient_id, nct_id, label FROM judgments"
        ).fetchall()
        patient_rows: list[tuple[str, str]] = db.execute(
            "SELECT patient_id, text FROM patients WHERE year = ?",
            (year,),
        ).fetchall()
    finally:
        db.close()

    # Search cannot find a trial that is not indexed, so leave those judgments out
    indexed_set: set[str] = set(indexed_trials)
    all_labels: dict[str, Labels] = {}
    for patient_id, nct_id, label in judgment_rows:
        if nct_id in indexed_set:
            all_labels.setdefault(patient_id, {})
            all_labels[patient_id][nct_id] = label

    # Recall is undefined for patients with no eligible trial, so leave them out
    patients: dict[str, str] = {}
    labels: dict[str, Labels] = {}
    for patient_id, text in patient_rows:
        patient_labels: Labels = all_labels.get(patient_id, {})
        if ELIGIBLE in patient_labels.values():
            patients[patient_id] = text
            labels[patient_id] = patient_labels
    return patients, labels
