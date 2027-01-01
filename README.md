# clinical_trial_matching_agent
Agentic Clinical Trial Matching

Given a patient summary, the goal is to find relevant clinical trials, check each
eligibility criterion against the patient, and return a ranked shortlist. Every
verdict (eligible, not eligible, needs info) will cite the criterion it is based on.

**Architecture diagram:** [View in Excalidraw](https://excalidraw.com/#json=syI6vF8J98pkF_C61Lxs3,hjEApyuSmn2Y2yMxmabvyA) (source file: `flow.excalidraw`).

## Status

Working so far: loading trials into SQLite, splitting eligibility text into
individual criteria, keyword (BM25), embedding and hybrid search with MedCPT
reranking, a LangGraph matching agent with structured outputs, age/sex filtering,
parallel per-trial criterion judging, tiered model routing (`gemini-3.5-flash-lite`
with escalation to `gemini-4-hydrogen`), persistent SQLite checkpointing with
human-in-the-loop (HITL) follow-up questions, a FastAPI web UI, and TREC evaluation
(P@10, Recall@K, nDCG@10, eligible-above-excluded).

Best so far on the 75 TREC 2021 patients: `agent+filter+judge` (fact extraction,
planned multi-query embedding search without exclusion criteria, age/sex
filtering, MedCPT reranking, and parallel per-trial criterion judging with
`gemini-3.5-flash-lite`) reaches **nDCG@10 0.598**, **P@10 0.475**, **Recall@50
0.257**, and **Elig>Excl 0.673**—up from **0.556 / 0.409 / 0.257 / 0.532** for
`agent+filter` (`+0.042 ± 0.013` nDCG@10 and `+0.141` Elig>Excl from criterion
judging) and **0.531 / 0.349 / 0.187 / 0.534** for pure retrieval. Tiered
escalation of 6.4% of hard criteria to `gemini-4-hydrogen` (`+route`, measured
on 66 paired patients) flipped 59.2% of escalated criteria (mostly `needs_info`
↔ `eligible`) while keeping trial ranking flat (`-0.001 ± 0.005` nDCG@10), so
`gemini-3.5-flash-lite` remains the cost-effective default for ranking. The 2022
patients are kept for a final check.

Planned:

- Focused hand-labeled criterion gold set (~50 tricky cases), cost/latency/accuracy ablations, failure-mode write-up, and CI regression tests
- An MCP server exposing `search_trials`, `get_trial`, and `check_criterion`, plus containerizing the web UI demo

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
pip install --no-build-isolation --no-deps -e .

./data/download_data.sh     # all the data, 1.8 GB
```

Interrupted downloads resume if you run it again. For a smaller start, run
`./data/download_data.sh 1` to get only the first of the five trial zips (383 MB).

The script also downloads the 2022 patients and judgments. `ir_datasets` downloads the
2021 ones later, when `put_patients_in_sqlite.py` runs.

For the agent steps, add a Gemini API key in `.env` at the repo root:

```bash
GOOGLE_API_KEY=your-key
```

## Usage

```bash
python data/inspect_data.py                # optional: print a sample of the raw data
python indexing/put_trials_in_sqlite.py    # 1. load the trials into data/trials.db
python indexing/put_patients_in_sqlite.py  # 2. add the patients and judgments
python indexing/build_index.py             # 3. build the BM25 and embedding indexes
python retrieval/search.py                 # 4. find trials for a sample patient
python eval/eval_retrieval.py              # 5. score retrieval against the TREC judgments
python deploy/run_agent.py 2021-2          # 6. run the agent interactively for one patient
python deploy/web_app.py                   # 7. launch the local web UI (http://127.0.0.1:8000)
python eval/evaluate.py retrieval agent agent+filter  # 8. evaluate the agent on TREC 2021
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
| `data/download_data.sh` | Downloads the trial zips and the 2022 patients and judgments |
| `data/inspect_data.py` | Prints one patient, their judgments and three trials |
| `indexing/put_trials_in_sqlite.py` | Loads the trial zips into SQLite (slow, run once) |
| `indexing/put_patients_in_sqlite.py` | Loads the 2021 and 2022 patients and judgments into SQLite |
| `indexing/chunking.py` | Splits trials into chunks, shared by the next two scripts |
| `indexing/build_index.py` | Builds both indexes from scratch |
| `indexing/update_index.py` | Adds new and changed trials to both indexes |
| `retrieval/models.py` | `Trial` and `Criterion` dataclasses, paths, and model constants (stdlib only) |
| `retrieval/age_filtering.py` | Age and sex demographic filtering against SQLite (stdlib only) |
| `retrieval/indexes.py` | LanceDB embedding, BM25, and hybrid retriever loaders and trial chunk assembly |
| `retrieval/ranking.py` | Chunk-to-trial ranking, reciprocal rank fusion, and MedCPT cross-encoder reranking |
| `retrieval/search.py` | High-level `TrialSearch` facade: search, age/sex filter, rerank. Run it for a sample |
| `agent/llm.py` | Rate-limited Gemini wrapper with structured JSON schema outputs |
| `agent/graph.py` | Core LangGraph state machine (fact extraction, query planning, search, parallel criterion judging, ranking) |
| `eval/dataset.py` | Read-only SQLite loader for TREC patients and relevance judgments |
| `eval/metrics.py` | Pure TREC metrics (`P@10`, `Recall@K`, `nDCG@10`, `Elig>Excl`), table printing, and CSV export |
| `eval/eval_retrieval.py` | Scores each search method against the TREC judgments |
| `eval/retrieval_results.csv` | Saved retrieval evaluation scores |
| `eval/evaluate.py` | Scores retrieval, `agent`, `agent+filter`, `agent+filter+judge`, and `+route` on TREC patients |
| `eval/saved_answers.py` | Thread-safe SQLite LLM response cache (`data/llm_cache.db`) for repeatable evals |
| `eval/results.csv` | Saved agent evaluation scores |
| `deploy/run_agent.py` | Interactive single-patient CLI runner with persistent LangGraph `SqliteSaver` checkpointing (`data/checkpoints.db`) |
| `deploy/web_app.py` | FastAPI web UI and SSE streaming API backed by `SqliteSaver` checkpoints |
| `deploy/static/` | Single-page HTML/CSS/JS clinical workstation frontend served by `deploy/web_app.py` |
| `flow.excalidraw` | Architecture diagram source ([view in Excalidraw](https://excalidraw.com/#json=syI6vF8J98pkF_C61Lxs3,hjEApyuSmn2Y2yMxmabvyA)) |
| `data/` | Downloaded zips, SQLite databases, and search indexes (ignored by git except the two scripts) |
