"""Run the clinical trial matching agent interactively for one patient, with checkpointing.

This holds the deployment/runtime pieces that are not used by eval/evaluate.py:
checkpointing via MemorySaver and the CLI runner for matching a single patient.

Needs: pip install -r requirements.txt, a Gemini API key in .env (see agent/llm.py),
and the search indexes from indexing/build_index.py.

Usage:
  python deploy/run_agent.py 2021-2    # match one TREC patient (about 12 Gemini calls)
"""
import sqlite3
import sys
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

# Build paths from this file's location (repo root is one level above deploy/)
REPO_DIR: Path = Path(__file__).resolve().parents[1]

# Python only looks for imports next to the script being run, so add agent/ and retrieval/
sys.path.append(str(REPO_DIR / "agent"))
sys.path.append(str(REPO_DIR / "retrieval"))
from graph import (  # noqa: E402
    AgentSettings,
    CriterionVerdict,
    PatientFacts,
    RankedTrial,
    build_graph,
)
from trial_search import DATABASE, Criterion, Trial  # noqa: E402


def make_checkpointer() -> MemorySaver:
    """Create an in-memory checkpointer configured to serialize our state types cleanly."""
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
    serializer = JsonPlusSerializer(allowed_msgpack_modules=allowed_types)
    return MemorySaver(serde=serializer)


def match_patient(patient_id: str) -> None:
    """Run the agent on one TREC patient and print the ranking and what ruled trials out."""
    database = sqlite3.connect(DATABASE)
    row = database.execute(
        "SELECT text FROM patients WHERE patient_id = ?", (patient_id,)
    ).fetchone()
    database.close()
    if row is None:
        raise SystemExit(f'No patient "{patient_id}". IDs look like 2021-2.')

    # Save checkpoints in memory keyed by patient_id so each step's state is
    # recorded and the graph is ready for human-in-the-loop pause/resume
    checkpointer: BaseCheckpointSaver = make_checkpointer()
    graph = build_graph(checkpointer=checkpointer)
    config: RunnableConfig = {"configurable": {"thread_id": patient_id}}
    result = graph.invoke({"patient_note": row[0]}, config=config)
    print(row[0])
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
