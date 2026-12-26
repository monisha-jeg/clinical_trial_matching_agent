"""Print a quick sample of the raw data: one patient, their judgments, three trials.

Reads data/part1.zip directly, so it works before the SQLite database exists.
"""
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import ir_datasets
from ir_datasets.formats import GenericQuery, TrecQrel

# Build paths from this file's location (this script lives in data/) so it works from any directory
DATA_DIR: Path = Path(__file__).resolve().parent

# Patients and judgments come from ir_datasets, which downloads them on first use
dataset: ir_datasets.Dataset = ir_datasets.load("clinicaltrials/2021/trec-ct-2021")


def get_text(root: ET.Element, path: str) -> str:
    """Return the text at an XML path, or "" if the element is missing or empty."""
    text = root.findtext(path)
    if text is None:
        return ""
    return text.strip()


# 1. A patient
patient: GenericQuery = next(dataset.queries_iter())
print("PATIENT", patient.query_id, "\n", patient.text)

# 2. That patient's judgments (0 = not relevant, 1 = excluded, 2 = eligible)
judgments: list[TrecQrel] = []
for judgment in dataset.qrels_iter():
    if judgment.query_id == patient.query_id:
        judgments.append(judgment)

print("\nJUDGMENTS", len(judgments))
for judgment in judgments[:5]:
    print(judgment.doc_id, judgment.relevance)

# 3. Three trials, read from the raw XML
with zipfile.ZipFile(DATA_DIR / "part1.zip") as archive:
    # The archive also lists folders, so keep only the trial files
    trial_files: list[str] = []
    for file_name in archive.namelist():
        if file_name.endswith(".xml"):
            trial_files.append(file_name)

    print("\nTRIALS IN PART 1:", len(trial_files))
    for file_name in trial_files[:3]:
        trial = ET.fromstring(archive.read(file_name))
        conditions = [condition.text for condition in trial.findall("condition")]
        minimum_age = get_text(trial, "eligibility/minimum_age")
        maximum_age = get_text(trial, "eligibility/maximum_age")
        criteria = get_text(trial, "eligibility/criteria/textblock")

        print("\n" + "=" * 60)
        print(get_text(trial, ".//nct_id"), "|", get_text(trial, "brief_title"))
        print("Conditions:", conditions)
        print("Sex:", get_text(trial, "eligibility/gender"))
        print("Age:", minimum_age, "to", maximum_age)
        print(criteria[:1500])
