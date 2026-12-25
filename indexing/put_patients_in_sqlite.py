"""Load the TREC 2021 and 2022 patients and expert judgments into data/trials.db.

Takes a few seconds. It rebuilds the patients and judgments tables each time and
never touches the trials table. The 2021 data comes from ir_datasets, which
downloads it on first use. The 2022 data comes from two files in data/, and is
skipped if they are not there:

  topics2022.xml   https://www.trec-cds.org/topics2022.xml
  qrels2022.txt    https://trec.nist.gov/data/trials/qrels2022.txt

Usage:
  python indexing/put_patients_in_sqlite.py
"""
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

import ir_datasets

# Rows of the patients and judgments tables, in column order
PatientRow = tuple[str, int, str]   # patient_id, year, text
JudgmentRow = tuple[str, str, int]  # patient_id, nct_id, label

# Build paths from this file's location (repo root is one level above indexing/)
# so the script works from any directory
DATA_DIR: Path = Path(__file__).resolve().parents[1] / "data"
TOPICS_2022: Path = DATA_DIR / "topics2022.xml"
QRELS_2022: Path = DATA_DIR / "qrels2022.txt"


def make_patient_id(year: int, topic_number: str) -> str:
    """Return an ID such as "2021-7", because both years number patients from 1."""
    return f"{year}-{topic_number}"


def read_2021() -> tuple[list[PatientRow], list[JudgmentRow]]:
    """Return the 2021 patients and judgments from ir_datasets."""
    dataset = ir_datasets.load("clinicaltrials/2021/trec-ct-2021")

    patients: list[PatientRow] = []
    for patient in dataset.queries_iter():
        patient_id = make_patient_id(2021, patient.query_id)
        patients.append((patient_id, 2021, patient.text.strip()))

    judgments: list[JudgmentRow] = []
    for judgment in dataset.qrels_iter():
        patient_id = make_patient_id(2021, judgment.query_id)
        judgments.append((patient_id, judgment.doc_id, judgment.relevance))
    return patients, judgments


def read_2022() -> tuple[list[PatientRow], list[JudgmentRow]]:
    """Return the 2022 patients and judgments from the files in data/."""
    patients: list[PatientRow] = []
    for topic in ET.parse(TOPICS_2022).getroot().findall("topic"):
        patient_id = make_patient_id(2022, topic.attrib["number"])
        text = topic.text or ""
        patients.append((patient_id, 2022, text.strip()))

    judgments: list[JudgmentRow] = []
    with open(QRELS_2022) as qrels_file:
        for line in qrels_file:
            # The second column is always 0 and has no meaning here
            topic_number, _, nct_id, label = line.split()
            patient_id = make_patient_id(2022, topic_number)
            judgments.append((patient_id, nct_id, int(label)))
    return patients, judgments


def save(
    db: sqlite3.Connection, patients: list[PatientRow], judgments: list[JudgmentRow]
) -> None:
    """Replace the patients and judgments tables with these rows."""
    # Rebuilding clears out rows from older versions, whose IDs had no year.
    # One transaction means a failure leaves the old tables as they were.
    with db:
        db.execute("BEGIN")
        db.execute("DROP TABLE IF EXISTS patients")
        db.execute("DROP TABLE IF EXISTS judgments")
        db.execute("""
            CREATE TABLE patients (
              patient_id TEXT PRIMARY KEY,
              year INTEGER,
              text TEXT
            )
        """)
        # label: 0 = not relevant, 1 = excluded, 2 = eligible
        db.execute("""
            CREATE TABLE judgments (
              patient_id TEXT,
              nct_id TEXT,
              label INTEGER,
              PRIMARY KEY (patient_id, nct_id)
            )
        """)
        db.executemany("INSERT INTO patients VALUES (?,?,?)", patients)
        db.executemany("INSERT INTO judgments VALUES (?,?,?)", judgments)


def print_summary(db: sqlite3.Connection) -> None:
    """Print the counts per year, and how many judged trials are loaded."""
    rows = db.execute("""
        SELECT year, COUNT(DISTINCT patient_id), COUNT(*), COUNT(trials.nct_id)
        FROM patients
        JOIN judgments USING (patient_id)
        LEFT JOIN trials ON trials.nct_id = judgments.nct_id
        GROUP BY year
        ORDER BY year
    """)
    for year, patient_count, judgment_count, loaded_count in rows:
        print(f"{year}: {patient_count} patients, {judgment_count} judgments,",
              f"{loaded_count} of them with their trial loaded")


def main() -> None:
    """Read both years, then write them to the database."""
    database_path = DATA_DIR / "trials.db"
    if not database_path.exists():
        raise SystemExit("data/trials.db is missing. Run put_trials_in_sqlite.py first.")

    # Read everything before writing, so a bad file cannot leave half the data
    patients, judgments = read_2021()
    if TOPICS_2022.exists() and QRELS_2022.exists():
        patients_2022, judgments_2022 = read_2022()
        patients.extend(patients_2022)
        judgments.extend(judgments_2022)
    else:
        print("Skipping 2022: topics2022.xml or qrels2022.txt is not in data/")

    db = sqlite3.connect(database_path)
    save(db, patients, judgments)
    print_summary(db)
    db.close()


if __name__ == "__main__":
    main()
