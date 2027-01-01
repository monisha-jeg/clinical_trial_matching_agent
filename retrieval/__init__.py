"""Trial search package.

Layered so each module depends only on the ones above it:
  - models:        Trial and Criterion dataclasses, plus shared paths and model names (stdlib only)
  - age_filtering: age and sex eligibility filtering against SQLite (stdlib + sqlite3 only)
  - indexes:       LanceDB and BM25 index loading, trial chunk assembly, and index stats
  - ranking:       chunk-to-trial ranking, reciprocal rank fusion, and MedCPT cross-encoder reranking
  - search:        TrialSearch facade wiring indexes, age_filtering, and ranking together
"""
