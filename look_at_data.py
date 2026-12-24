"""Print a quick sample of the raw data: one patient, their judgments, three trials.

Reads data/part1.zip directly, so it works before the SQLite database exists.
"""
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import ir_datasets

# Build paths from this file's location so the script works from any directory
DATA_DIR = Path(__file__).resolve().parent / "data"

# Patients and judgments come from ir_datasets, which downloads them on first use
ds = ir_datasets.load("clinicaltrials/2021/trec-ct-2021")

# 1. A patient
patient = next(ds.queries_iter())
print("PATIENT", patient.query_id, "\n", patient.text)

# 2. That patient's judgments (0 = not relevant, 1 = excluded, 2 = eligible)
labels = [q for q in ds.qrels_iter() if q.query_id == patient.query_id]
print("\nJUDGMENTS", len(labels))
for q in labels[:5]:
    print(q.doc_id, q.relevance)

# 3. Three trials, read from the raw XML
def get(root, path):
    """Return the text at an XML path, or "" if the element is missing."""
    return (root.findtext(path) or "").strip()

with zipfile.ZipFile(DATA_DIR / "part1.zip") as z:
    # The archive also lists folders, so keep only the trial files
    names = [n for n in z.namelist() if n.endswith(".xml")]
    print("\nTRIALS IN PART 1:", len(names))
    for name in names[:3]:
        r = ET.fromstring(z.read(name))
        print("\n" + "=" * 60)
        print(get(r, ".//nct_id"), "|", get(r, "brief_title"))
        print("Conditions:", [c.text for c in r.findall("condition")])
        print("Sex:", get(r, "eligibility/gender"))
        print("Age:", get(r, "eligibility/minimum_age"), "to", get(r, "eligibility/maximum_age"))
        print(get(r, "eligibility/criteria/textblock")[:1500])
