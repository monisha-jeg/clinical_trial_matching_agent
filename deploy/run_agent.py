"""Run the clinical trial matching agent interactively for one patient, with SQLite checkpointing.

This holds the deployment/runtime pieces that are not used by eval/evaluate.py:
persistent checkpointing via SqliteSaver (data/checkpoints.db) and the CLI runner
with human-in-the-loop (HITL) pause and resume.

Needs: pip install -r requirements.txt, a Gemini API key in .env (see agent/llm.py),
and the search indexes from indexing/build_index.py.

Usage:
  python deploy/run_agent.py 2021-2                          # match with HITL follow-up
  python deploy/run_agent.py 2021-2 --answer "HbA1c is 8.4%" # resume a paused run later
  python deploy/run_agent.py 2021-2 --fresh                  # clear prior state and re-run
  python deploy/run_agent.py 2021-2 --no-hitl                # skip follow-up pause
"""
import argparse
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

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


def delete_thread_checkpoints(
    thread_id: str,
    checkpoint_db: Path = CHECKPOINT_DB,
) -> None:
    """Remove all saved checkpoints and writes for one thread_id so a fresh run can start."""
    if not checkpoint_db.exists():
        return
    conn: sqlite3.Connection = sqlite3.connect(str(checkpoint_db))
    try:
        for table in ("checkpoints", "writes"):
            exists = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            if exists is not None:
                conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
        conn.commit()
    finally:
        conn.close()


def extract_interrupt_questions(snapshot: Any) -> list[str]:
    """Return pending HITL follow-up questions from a LangGraph StateSnapshot, or []."""
    interrupts = getattr(snapshot, "interrupts", None) or ()
    if not interrupts:
        return []
    value: Any = interrupts[0].value
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


def print_ranking(patient_note: str, state: dict[str, Any]) -> None:
    """Print the patient note, ranked trial shortlist, and any ruled-out rationales."""
    print(patient_note)
    verdicts: list[CriterionVerdict] = state.get("verdicts", [])
    for trial in state.get("ranking", []):
        print(
            f"\n{trial.rank}. {trial.nct_id} {trial.title}\n"
            f"   {trial.status}: {trial.eligible_count} eligible, "
            f"{trial.not_eligible_count} not eligible, {trial.needs_info_count} need info"
        )
        for verdict in verdicts:
            if verdict.nct_id == trial.nct_id and verdict.verdict == "not_eligible":
                print(f"   x [{verdict.section}] {verdict.criterion_quote}")
                print(f"     {verdict.rationale}")


def print_questions(questions: list[str], patient_id: str) -> None:
    """Display pending HITL questions and explain how to answer now or later."""
    print("\nFollow-up information needed to refine the top possible trials:")
    for index, question in enumerate(questions, start=1):
        print(f"  {index}. {question}")
    print(
        f"\nSaved to {CHECKPOINT_DB}. Answer below now, or press Enter to exit and resume later:\n"
        f'  python deploy/run_agent.py {patient_id} --answer "your response"'
    )


def match_patient(
    patient_id: str,
    answer: str | None = None,
    fresh: bool = False,
    enable_hitl: bool = True,
    use_routing: bool = True,
) -> None:
    """Run or resume the agent for one TREC patient, persisting state in SQLite."""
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

    if fresh:
        delete_thread_checkpoints(patient_id)

    # Save checkpoints on disk keyed by patient_id so state survives process restarts
    # and paused human-in-the-loop runs can resume hours or days later
    with open_checkpointer() as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": patient_id}}

        snapshot = graph.get_state(config)
        pending_questions: list[str] = extract_interrupt_questions(snapshot)

        if pending_questions:
            if answer is None:
                print_questions(pending_questions, patient_id)
                reply: str = input("\nResponse (or Enter to exit): ").strip()
                if not reply:
                    return
                answer = reply
            graph.invoke(Command(resume=answer), config=config)
        elif answer is not None:
            raise SystemExit(
                f'No paused HITL run found for "{patient_id}". Run without --answer first.'
            )
        else:
            settings: AgentSettings = AgentSettings(
                enable_hitl=enable_hitl,
                use_routing=use_routing,
            )
            graph.invoke({"patient_note": patient_note, "settings": settings}, config=config)

        # If the run paused for human input, let the user reply immediately or exit
        while True:
            snapshot = graph.get_state(config)
            pending_questions = extract_interrupt_questions(snapshot)
            if not pending_questions:
                break
            print_questions(pending_questions, patient_id)
            reply = input("\nResponse (or Enter to exit and resume later): ").strip()
            if not reply:
                return
            graph.invoke(Command(resume=reply), config=config)

        print_ranking(patient_note, snapshot.values)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for interactive single-patient matching."""
    parser = argparse.ArgumentParser(
        description="Match one TREC patient to clinical trials with persistent SQLite checkpoints."
    )
    parser.add_argument("patient_id", help="TREC patient ID (e.g. 2021-2)")
    parser.add_argument(
        "--answer",
        metavar="TEXT",
        help="resume a paused HITL run for this patient with the clinician/patient response",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="clear any saved checkpoint for this patient and start a new run",
    )
    parser.add_argument(
        "--no-hitl",
        action="store_true",
        help="run straight through without pausing for follow-up questions",
    )
    parser.add_argument(
        "--no-route",
        action="store_true",
        help="disable tiered model routing (use fast model only)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    options: argparse.Namespace = parse_args()
    match_patient(
        patient_id=options.patient_id,
        answer=options.answer,
        fresh=options.fresh,
        enable_hitl=not options.no_hitl,
        use_routing=not options.no_route,
    )
