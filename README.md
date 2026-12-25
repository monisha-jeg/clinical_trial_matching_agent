# clinical_trial_matching_agent
Agentic Clinical Trial Matching

Given a patient summary, the goal is to find relevant clinical trials, check each
eligibility criterion against the patient, and return a ranked shortlist. Every
verdict (eligible, not eligible, needs info) will cite the criterion it is based on.

## Status

Working so far: loading trials into SQLite, splitting eligibility text into
individual criteria, keyword (BM25), embedding and hybrid search with optional
reranking, and scoring against the TREC judgments (Recall@K, nDCG@10).

Best so far on the 2021 patients: embedding search without exclusion criteria, with the
top 50 trials reranked by `ncbi/MedCPT-Cross-Encoder` (nDCG@10 0.531, against 0.439 for
embedding search alone). Most of the gain comes from reranking: with exclusion criteria
included it scores 0.520. The 2022 patients are kept for a final check.

Planned:

- A LangGraph agent that checks criteria in parallel and pauses for human review
  when patient information is missing
- An MCP server exposing `search_trials`, `get_trial` and `check_criterion`
- Routing simple criteria to a fast model and hard ones to a stronger model
- Regression tests in CI and a deployed demo

## Data

All data is public and contains no real patient records.

- **Trials:** the ClinicalTrials.gov snapshot from 2021-04-27 used by the TREC
  Clinical Trials track. It comes in five parts, 375,580 trials in total.
- **Patients and judgments:** patient descriptions and expert judgments from TREC
  2021 (75 patients, 35,832 judgments) and TREC 2022 (50 patients, 35,394
  judgments). Labels are 0 = not relevant, 1 = excluded, 2 = eligible.

With all five parts loaded, every judgment has a matching trial.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

./download_data.sh     # all the data, 1.8 GB
```

Interrupted downloads resume if you run it again. For a smaller start, run
`./download_data.sh 1` to get only the first of the five trial zips (383 MB).

The script also downloads the 2022 patients and judgments. `ir_datasets` downloads the
2021 ones later, when `put_patients_in_sqlite.py` runs.

## Usage

```bash
python inspect_data.py                     # optional: print a sample of the raw data
python indexing/put_trials_in_sqlite.py    # 1. load the trials into data/trials.db
python indexing/put_patients_in_sqlite.py  # 2. add the patients and judgments
python indexing/build_index.py             # 3. build the BM25 and embedding indexes
python retrieval/search_trial_demo.py      # 4. run a sample query against both
python retrieval/eval_retrieval.py         # 5. score retrieval against the TREC judgments
```

The scripts find `data/` from their own location, so they work from any directory.

`build_index.py` indexes every trial that has judgments. With all five parts and both
years there are 48,714, which takes about an hour. For a quick test, set `MAX_TRIALS` in
the script to a small number. The first run downloads the `BAAI/bge-small-en-v1.5` embedding model.

To add trials later, load them with `put_trials_in_sqlite.py`, then run
`python indexing/update_index.py`. It compares SQLite with the index and embeds only what
is new or changed. Add `--dry-run` to see what it would do, or `--all-trials` to include
trials without judgments.

Embeddings are stored in [LanceDB](https://lancedb.com), which runs inside the script
and searches from disk, so there is no server to start and no need to load every
embedding into memory.

## Layout

| Path | Purpose |
| --- | --- |
| `download_data.sh` | Downloads the trial zips and the 2022 patients and judgments |
| `inspect_data.py` | Prints one patient, their judgments and three trials |
| `indexing/put_trials_in_sqlite.py` | Loads the trial zips into SQLite (slow, run once) |
| `indexing/put_patients_in_sqlite.py` | Loads the 2021 and 2022 patients and judgments into SQLite |
| `indexing/chunking.py` | Splits trials into chunks, shared by the next two scripts |
| `indexing/build_index.py` | Builds both indexes from scratch |
| `indexing/update_index.py` | Adds new and changed trials to both indexes |
| `retrieval/retrieval.py` | Embedding, BM25 and hybrid search, plus reranking |
| `retrieval/search_trial_demo.py` | Runs a sample query against both indexes |
| `retrieval/eval_retrieval.py` | Scores each search method against the TREC judgments |
| `retrieval/results.csv` | Saved evaluation scores |
| `data/` | Downloaded zips, the database and the indexes |
