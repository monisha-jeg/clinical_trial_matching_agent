# clinical_trial_matching_agent
Agentic Clinical Trial Matching

Given a patient summary, the goal is to find relevant clinical trials, check each
eligibility criterion against the patient, and return a ranked shortlist. Every
verdict (eligible, not eligible, needs info) will cite the criterion it is based on.

## Status

Working so far: loading trials into SQLite, splitting eligibility text into
individual criteria, keyword (BM25), embedding and hybrid search with optional
reranking, and scoring against the TREC judgments (Recall@K, nDCG@10).

Planned:

- A LangGraph agent that checks criteria in parallel and pauses for human review
  when patient information is missing
- An MCP server exposing `search_trials`, `get_trial` and `check_criterion`
- Routing simple criteria to a fast model and hard ones to a stronger model
- Regression tests in CI and a deployed demo

## Data

All data is public and contains no real patient records.

- **Trials:** the ClinicalTrials.gov snapshot from 2021-04-27 used by the TREC
  Clinical Trials track. It comes in five parts; only part 1 (79,749 trials) is
  used so far.
- **Patients and judgments:** 75 patient descriptions and 35,832 expert judgments
  from TREC 2021, downloaded automatically by `ir_datasets`. Labels are
  0 = not relevant, 1 = excluded, 2 = eligible.

With only part 1 loaded, 7,748 of the 35,832 judgments have a matching trial.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python indexing/download_data.py --parts 1   # 383 MB
```

To get all five parts (1.8 GB), run `python indexing/download_data.py`, then run
steps 1 and 2 below again. Interrupted downloads resume.

## Usage

```bash
python look_at_data.py                  # optional: print a sample of the raw data
python indexing/put_data_in_sqlite.py   # 1. load everything into data/trials.db
python indexing/build_index.py          # 2. build the BM25 and embedding indexes
python retrieval/search_trials.py       # 3. run a sample query against both
python retrieval/eval_retrieval.py      # 4. score retrieval against the TREC judgments
```

The scripts find `data/` from their own location, so they work from any directory.

`build_index.py` indexes the first 500 judged trials by default. Raise `MAX_TRIALS`
to index more. The first run downloads the `BAAI/bge-small-en-v1.5` embedding model.

## Layout

| Path | Purpose |
| --- | --- |
| `look_at_data.py` | Prints one patient, their judgments and three trials |
| `indexing/download_data.py` | Downloads the trial zips |
| `indexing/put_data_in_sqlite.py` | Loads the zips and TREC data into SQLite |
| `indexing/build_index.py` | Splits trials into chunks and builds both indexes |
| `retrieval/retrieval.py` | Embedding, BM25 and hybrid search, plus reranking |
| `retrieval/search_trials.py` | Runs a sample query against both indexes |
| `retrieval/eval_retrieval.py` | Scores each search method against the TREC judgments |
| `retrieval/results.csv` | Saved evaluation scores |
| `data/` | Downloaded zips, the database and the indexes |
