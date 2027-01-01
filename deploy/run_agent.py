"""Run the clinical trial matching agent interactively for one patient, with SQLite checkpointing.

This holds the deployment/runtime pieces that are not used by eval/evaluate.py:
persistent checkpointing via SqliteSaver (data/checkpoints.db) and the CLI runner
for matching a single patient.

Needs: pip install -r requirements.txt, a Gemini API key in .env (see agent/llm.py),
and the search indexes from indexing/build_index.py.

Usage:
  python deploy/run_agent.py 2021-2    # match one TREC patient (about 12 Gemini calls)
"""
import sqlite3
import sys
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from agent.graph import (
    AgentSettings,
    CriterionVerdict,
    PatientFacts,
    RankedTrial,
    build_graph,
)
from retrieval.models import DATA_DIR, DATABASE, Criterion, Trial

# Persistent SQLite database storing per-thread LangGraph checkpoints across restarts
CHECKPOINT_DB: Path = DATA_DIR / "checkpoints.db"


def make_serializer() -> JsonPlusSerializer:
    """Create a msgpack serializer configured to allow our custom MatchState types."""
    # Register the custom Pydantic and dataclass types stored in MatchState so
    # LangGraph can deserialize checkpoints without warnings or strict-mode errors
    allowed_types: list[tuple[str, str]] = [
        (AgentSettings.__module__, AgentSettings.__name__),
        (PatientFacts.__module__, PatientFacts.__name__),
        (CriterionVerdict.__module__, CriterionVerdict.__name__),
        (RankedTrial.__module__, RankedTrial.__name__),
        (Trial.__module__, Trial.__name__),
        (Criterion.__module__, Criterion.__name__),
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=allowed_types)


@contextmanager
def open_checkpointer(checkpoint_db: Path = CHECKPOINT_DB) -> Iterator[SqliteSaver]:
    """Open a persistent SqliteSaver and close its SQLite connection on exit."""
    checkpoint_db.parent.mkdir(parents=True, exist_ok=True)
    # Parallel judge_criteria branches write checkpoints from worker threads, so allow
    # sharing the connection across threads (SqliteSaver serializes access with its lock)
    conn: sqlite3.Connection = sqlite3.connect(str(checkpoint_db), check_same_thread=False)
    with closing(conn):
        saver: SqliteSaver = SqliteSaver(conn, serde=make_serializer())
        yield saver


def match_patient(patient_id: str) -> None:
    """Run the agent on one TREC patient and print the ranking and what ruled trials out."""
    database: sqlite3.Connection = sqlite3.connect(DATABASE)
    try:
        row = database.execute(
            "SELECT text FROM patients WHERE patient_id = ?",
            (patient_id,),
        ).fetchone()
    finally:
        database.close()

    if row is None:
        raise SystemExit(f'No patient "{patient_id}". IDs look like 2021-2.')

    patient_note: str = row[0]

    # Save checkpoints on disk keyed by patient_id so state survives process restarts
    # and paused human-in-the-loop runs can resume hours or days later
    with open_checkpointer() as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": patient_id}}
        result = graph.invoke({"patient_note": patient_note}, config=config)

    print(patient_note)
    for trial in result["ranking"]:
        print(
            f"\n{trial.rank}. {trial.nct_id} {trial.title}\n"
            f"   {trial.status}: {trial.eligible_count} eligible, "
            f"{trial.not_eligible_count} not eligible, {trial.needs_info_count} need info"
        )
        for verdict in result["verdicts"]:
            if verdict.nct_id == trial.nct_id and verdict.verdict == "not_eligible":
                print(f"   x [{verdict.section}] {verdict.criterion_quote}")
                print(f"     {verdict.rationale}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python deploy/run_agent.py <patient_id>  (e.g. 2021-2)")
    match_patient(sys.argv[1])
