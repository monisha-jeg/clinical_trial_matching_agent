"""Load trials, patients and relevance judgments into data/trials.db.

Trials come from every data/part*.zip; patients and judgments come from
ir_datasets. Rows are keyed on their IDs, so re-running the script (for example
after downloading another part) updates rows instead of duplicating them.
"""
import sqlite3
import zipfile
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from pathlib import Path

import ir_datasets

# One row of the trials table, in column order (all nine columns are text)
TrialRow = tuple[str, str, str, str, str, str, str, str, str]

# Build paths from this file's location (repo root is one level above indexing/)
# so the script works from any directory
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"

db: sqlite3.Connection = sqlite3.connect(DATA_DIR / "trials.db")
# judgments.label: 0 = not relevant, 1 = excluded, 2 = eligible
db.executescript("""
CREATE TABLE IF NOT EXISTS trials (
  nct_id TEXT PRIMARY KEY,
  brief_title TEXT,
  condition TEXT,
  summary TEXT,
  detailed_description TEXT,
  eligibility_criteria TEXT,
  min_age TEXT,
  max_age TEXT,
  sex TEXT
);
CREATE TABLE IF NOT EXISTS patients (
  patient_id TEXT PRIMARY KEY,
  text TEXT
);
CREATE TABLE IF NOT EXISTS judgments (
  patient_id TEXT,
  nct_id TEXT,
  label INTEGER,
  PRIMARY KEY (patient_id, nct_id)
);
""")


def get_text(root: ET.Element, path: str) -> str:
    """Return the text at an XML path, or "" if the element is missing or empty."""
    text = root.findtext(path)
    if text is None:
        return ""
    return text.strip()


def get_conditions(trial: ET.Element) -> str:
    """Return all of a trial's conditions as one string, separated by semicolons."""
    conditions: list[str] = []
    for condition in trial.findall("condition"):
        conditions.append(condition.text or "")
    return "; ".join(conditions)


def read_trials(zip_path: Path) -> Iterator[TrialRow]:
    """Yield one row per trial XML in the zip, in the trials table's column order."""
    with zipfile.ZipFile(zip_path) as archive:
        for file_name in archive.namelist():
            # Skip the folder entries in the archive
            if not file_name.endswith(".xml"):
                continue
            trial = ET.fromstring(archive.read(file_name))
            yield (
                get_text(trial, ".//nct_id"),
                get_text(trial, "brief_title"),
                get_conditions(trial),
                get_text(trial, "brief_summary/textblock"),
                get_text(trial, "detailed_description/textblock"),
                get_text(trial, "eligibility/criteria/textblock"),
                get_text(trial, "eligibility/minimum_age"),
                get_text(trial, "eligibility/maximum_age"),
                get_text(trial, "eligibility/gender"),
            )


def count(sql: str) -> int:
    """Run a COUNT query and return the number."""
    first_row = db.execute(sql).fetchone()
    return first_row[0]


# Load the trials
for zip_path in sorted(DATA_DIR.glob("part*.zip")):
    print("Loading", zip_path)
    # Commit one zip at a time; a failure rolls back only that zip
    with db:
        db.executemany(
            "INSERT OR REPLACE INTO trials VALUES (?,?,?,?,?,?,?,?,?)",
            read_trials(zip_path),
        )

# TREC 2021 Clinical Trials track: patient descriptions and expert judgments
dataset: ir_datasets.Dataset = ir_datasets.load("clinicaltrials/2021/trec-ct-2021")

patient_rows: list[tuple[str, str]] = []
for patient in dataset.queries_iter():
    patient_rows.append((patient.query_id, patient.text))

judgment_rows: list[tuple[str, str, int]] = []
for judgment in dataset.qrels_iter():
    judgment_rows.append((judgment.query_id, judgment.doc_id, judgment.relevance))

with db:
    db.executemany("INSERT OR REPLACE INTO patients VALUES (?,?)", patient_rows)
    db.executemany("INSERT OR REPLACE INTO judgments VALUES (?,?,?)", judgment_rows)

# Sanity checks. Judgments cover the whole corpus, so many will have no matching
# trial until all parts are loaded.
print("Trials:", count("SELECT COUNT(*) FROM trials"))
print("Patients:", count("SELECT COUNT(*) FROM patients"))
print("Judgments:", count("SELECT COUNT(*) FROM judgments"))
print("Judgments whose trial is loaded:",
      count("SELECT COUNT(*) FROM judgments JOIN trials USING (nct_id)"))
print("Trials with no eligibility text:",
      count("SELECT COUNT(*) FROM trials WHERE eligibility_criteria = ''"))
db.close()
