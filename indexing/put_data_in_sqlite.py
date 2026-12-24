"""Load trials, patients and relevance judgments into data/trials.db.

Trials come from every data/part*.zip; patients and judgments come from
ir_datasets. Rows are keyed on their IDs, so re-running the script (for example
after downloading another part) updates rows instead of duplicating them.
"""
import sqlite3
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import ir_datasets

# Build paths from this file's location (repo root is one level above indexing/)
# so the script works from any directory
DATA_DIR = Path(__file__).resolve().parents[1] / "data"

db = sqlite3.connect(DATA_DIR / "trials.db")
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

def get(root, path):
    """Return the text at an XML path, or "" if the element is missing."""
    return (root.findtext(path) or "").strip()

def read_trials(zip_path):
    """Yield one row per trial XML in the zip, in the trials table's column order."""
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            # Skip the folder entries in the archive
            if not name.endswith(".xml"):
                continue
            r = ET.fromstring(z.read(name))
            yield (
                get(r, ".//nct_id"),
                get(r, "brief_title"),
                "; ".join(c.text or "" for c in r.findall("condition")),
                get(r, "brief_summary/textblock"),
                get(r, "detailed_description/textblock"),
                get(r, "eligibility/criteria/textblock"),
                get(r, "eligibility/minimum_age"),
                get(r, "eligibility/maximum_age"),
                get(r, "eligibility/gender"),
            )

for path in sorted(DATA_DIR.glob("part*.zip")):
    print("Loading", path)
    # Commit one zip at a time; a failure rolls back only that zip
    with db:
        db.executemany(
            "INSERT OR REPLACE INTO trials VALUES (?,?,?,?,?,?,?,?,?)",
            read_trials(path),
        )

# TREC 2021 Clinical Trials track: patient descriptions and expert judgments
ds = ir_datasets.load("clinicaltrials/2021/trec-ct-2021")
with db:
    db.executemany(
        "INSERT OR REPLACE INTO patients VALUES (?,?)",
        ((p.query_id, p.text) for p in ds.queries_iter()),
    )
    db.executemany(
        "INSERT OR REPLACE INTO judgments VALUES (?,?,?)",
        ((q.query_id, q.doc_id, q.relevance) for q in ds.qrels_iter()),
    )

def count(sql):
    """Run a COUNT query and return the number."""
    return db.execute(sql).fetchone()[0]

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
