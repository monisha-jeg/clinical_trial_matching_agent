"""FastAPI web UI and REST API for the clinical trial matching agent.

Serves a single-page clinical workstation UI from deploy/static/ and streams
step-by-step LangGraph execution updates over Server-Sent Events (SSE), while
persisting runs in data/checkpoints.db via SqliteSaver so paused HITL runs can
be resumed hours or days later across browser refreshes and server restarts.

Usage:
  python deploy/web_app.py
  uvicorn deploy.web_app:app --reload
"""
import json
import sqlite3
from collections.abc import Iterator, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field

from agent.graph import (
    AgentSettings,
    CriterionVerdict,
    PatientFacts,
    RankedTrial,
    build_graph,
    find_unresolved_possible_trials,
)
from deploy.run_agent import CHECKPOINT_DB, extract_interrupt_questions, open_checkpointer
from retrieval.models import DATABASE, Trial
from retrieval.search import CANDIDATE_COUNT

STATIC_DIR: Path = Path(__file__).resolve().parent / "static"


# ---- API Schemas ----

class PatientSample(BaseModel):
    """One TREC sample patient available to load into the clinical note input."""

    patient_id: str
    year: int
    preview: str
    text: str


class MatchRequest(BaseModel):
    """Input payload for starting a clinical trial matching run."""

    patient_note: str = Field(min_length=1, description="Free-text clinical note for the patient")
    thread_id: str | None = Field(
        default=None,
        description="Optional checkpoint thread ID; generated automatically if omitted",
    )
    use_filter: bool = Field(default=True, description="Filter trials by extracted age and sex")
    candidate_count: int = Field(default=CANDIDATE_COUNT, ge=1, le=50)
    judge_count: int = Field(default=CANDIDATE_COUNT, ge=0, le=50)
    use_routing: bool = Field(
        default=True,
        description="Escalate low-confidence or lone-disqualifier criteria to gemini-4-hydrogen",
    )
    enable_hitl: bool = Field(
        default=True,
        description="Pause to ask clinician follow-up questions on needs_info criteria",
    )
    max_hitl_rounds: int = Field(default=1, ge=1, le=3)


class ResumeRequest(BaseModel):
    """Human reply submitted to resume a paused HITL thread."""

    answer: str = Field(
        default="",
        description="Clinician/patient response to the pending questions, or empty to skip",
    )


class TrialResultItem(BaseModel):
    """One ranked trial with its metadata, summary, and criterion-level verdicts."""

    rank: int
    nct_id: str
    title: str
    summary: str
    status: str
    eligible_count: int
    not_eligible_count: int
    needs_info_count: int
    min_age: str
    max_age: str
    sex: str
    verdicts: list[CriterionVerdict]


class MatchResultPayload(BaseModel):
    """Complete result of a matching run, returned on interrupt, completion, or reload."""

    thread_id: str
    status: str  # "awaiting_input" or "completed"
    patient_note: str
    facts: PatientFacts | None
    queries: list[str]
    trials: list[TrialResultItem]
    pending_questions: list[str] = Field(default_factory=list)
    clarifications: list[str] = Field(default_factory=list)
    hitl_rounds: int = 0


class ThreadSummary(BaseModel):
    """Lightweight summary of a persisted run stored in data/checkpoints.db."""

    thread_id: str
    patient_preview: str
    trial_count: int
    possible_count: int
    awaiting_input: bool = False


# ---- Data & Checkpoint Helpers ----

def make_preview(text: str, max_length: int = 110) -> str:
    """Return a single-line truncated preview of a clinical note."""
    collapsed: str = " ".join(text.split())
    if len(collapsed) <= max_length:
        return collapsed
    return collapsed[: max_length - 1].rstrip() + "…"


def load_sample_patients(database_path: Path = DATABASE) -> list[PatientSample]:
    """Load all TREC sample patients from SQLite, ordered by year and numeric ID."""
    if not database_path.exists():
        return []

    database_uri: str = database_path.as_uri() + "?mode=ro"
    db: sqlite3.Connection = sqlite3.connect(database_uri, uri=True)
    try:
        rows: list[tuple[str, int, str]] = db.execute(
            "SELECT patient_id, year, text FROM patients"
        ).fetchall()
    finally:
        db.close()

    # Sort "2021-2" before "2021-10" by parsing the numeric suffix when present
    def sort_key(row: tuple[str, int, str]) -> tuple[int, int, str]:
        patient_id, year, _ = row
        parts: list[str] = patient_id.split("-")
        number: int = int(parts[1]) if len(parts) == 2 and parts[1].isdigit() else 0
        return (year, number, patient_id)

    samples: list[PatientSample] = []
    for patient_id, year, text in sorted(rows, key=sort_key):
        samples.append(
            PatientSample(
                patient_id=patient_id,
                year=year,
                preview=make_preview(text, max_length=90),
                text=text,
            )
        )
    return samples


def load_trial_demographics(
    nct_ids: Sequence[str],
    database_path: Path = DATABASE,
) -> dict[str, tuple[str, str, str]]:
    """Return {nct_id: (min_age, max_age, sex)} for a batch of trials from SQLite."""
    if not nct_ids or not database_path.exists():
        return {}

    placeholders: str = ", ".join("?" for _ in nct_ids)
    database_uri: str = database_path.as_uri() + "?mode=ro"
    db: sqlite3.Connection = sqlite3.connect(database_uri, uri=True)
    try:
        rows: list[tuple[str, str, str, str]] = db.execute(
            f"SELECT nct_id, min_age, max_age, sex FROM trials WHERE nct_id IN ({placeholders})",
            tuple(nct_ids),
        ).fetchall()
    finally:
        db.close()

    demographics: dict[str, tuple[str, str, str]] = {}
    for nct_id, min_age, max_age, sex in rows:
        demographics[nct_id] = (min_age or "N/A", max_age or "N/A", sex or "All")
    return demographics


def build_result_payload(
    thread_id: str,
    state: dict[str, Any],
    pending_questions: Sequence[str] = (),
    database_path: Path = DATABASE,
) -> MatchResultPayload:
    """Convert raw MatchState values into a frontend-ready MatchResultPayload."""
    ranking: list[RankedTrial] = state.get("ranking", [])
    candidate_trials: list[Trial] = state.get("candidate_trials", [])
    verdicts: list[CriterionVerdict] = state.get("verdicts", [])

    summaries_by_id: dict[str, str] = {}
    for trial in candidate_trials:
        summaries_by_id[trial.nct_id] = trial.summary

    verdicts_by_id: dict[str, list[CriterionVerdict]] = {}
    for verdict in verdicts:
        verdicts_by_id.setdefault(verdict.nct_id, []).append(verdict)

    nct_ids: list[str] = [item.nct_id for item in ranking]
    demographics: dict[str, tuple[str, str, str]] = load_trial_demographics(
        nct_ids, database_path=database_path
    )

    trial_items: list[TrialResultItem] = []
    for ranked in ranking:
        min_age, max_age, sex = demographics.get(ranked.nct_id, ("N/A", "N/A", "All"))
        trial_items.append(
            TrialResultItem(
                rank=ranked.rank,
                nct_id=ranked.nct_id,
                title=ranked.title,
                summary=summaries_by_id.get(ranked.nct_id, ""),
                status=ranked.status,
                eligible_count=ranked.eligible_count,
                not_eligible_count=ranked.not_eligible_count,
                needs_info_count=ranked.needs_info_count,
                min_age=min_age,
                max_age=max_age,
                sex=sex,
                verdicts=verdicts_by_id.get(ranked.nct_id, []),
            )
        )

    questions_list: list[str] = list(pending_questions)
    run_status: str = "awaiting_input" if questions_list else "completed"

    return MatchResultPayload(
        thread_id=thread_id,
        status=run_status,
        patient_note=state.get("patient_note", ""),
        facts=state.get("facts"),
        queries=state.get("queries", []),
        trials=trial_items,
        pending_questions=questions_list,
        clarifications=state.get("clarifications", []),
        hitl_rounds=state.get("hitl_rounds", 0),
    )


def list_saved_threads(checkpoint_db: Path | None = None) -> list[ThreadSummary]:
    """Return summaries of saved threads from data/checkpoints.db, newest first."""
    db_path: Path = checkpoint_db if checkpoint_db is not None else CHECKPOINT_DB
    if not db_path.exists():
        return []

    # Query distinct thread IDs ordered by most recent checkpoint ID first
    conn: sqlite3.Connection = sqlite3.connect(str(db_path))
    try:
        table_exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'checkpoints'"
        ).fetchone()
        if table_exists is None:
            return []
        thread_rows: list[tuple[str]] = conn.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
        ).fetchall()
    finally:
        conn.close()

    summaries: list[ThreadSummary] = []
    with open_checkpointer(db_path) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        for (thread_id,) in thread_rows:
            config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
            snapshot = graph.get_state(config)
            if not snapshot or not snapshot.values:
                continue
            values: dict[str, Any] = snapshot.values
            ranking: list[RankedTrial] = values.get("ranking", [])
            possible_count: int = sum(1 for item in ranking if item.status == "possible")
            pending_questions: list[str] = extract_interrupt_questions(snapshot)
            summaries.append(
                ThreadSummary(
                    thread_id=thread_id,
                    patient_preview=make_preview(values.get("patient_note", ""), max_length=72),
                    trial_count=len(ranking),
                    possible_count=possible_count,
                    awaiting_input=bool(pending_questions),
                )
            )
    return summaries


def load_saved_thread(
    thread_id: str,
    checkpoint_db: Path | None = None,
    database_path: Path = DATABASE,
) -> MatchResultPayload | None:
    """Load one saved run's complete MatchResultPayload from SqliteSaver, or None."""
    db_path: Path = checkpoint_db if checkpoint_db is not None else CHECKPOINT_DB
    if not db_path.exists():
        return None

    with open_checkpointer(db_path) as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)
        if not snapshot or not snapshot.values:
            return None
        pending_questions: list[str] = extract_interrupt_questions(snapshot)
        return build_result_payload(
            thread_id,
            snapshot.values,
            pending_questions=pending_questions,
            database_path=database_path,
        )


def format_sse(event_name: str, payload: dict[str, Any]) -> str:
    """Format one Server-Sent Event frame with JSON data."""
    return f"event: {event_name}\ndata: {json.dumps(payload)}\n\n"


def generate_thread_id(requested_id: str | None) -> str:
    """Use the caller's thread_id if provided, otherwise generate a readable unique ID."""
    if requested_id is not None and requested_id.strip():
        return requested_id.strip()
    timestamp: str = datetime.now().strftime("%Y%m%d-%H%M%S")
    suffix: str = uuid4().hex[:4]
    return f"run-{timestamp}-{suffix}"


def stream_graph_run(
    thread_id: str,
    graph_input: dict[str, Any] | Command,
    initial_judge_total: int,
    effective_judge_count: int,
) -> Iterator[str]:
    """Stream LangGraph step updates for either a fresh run or a HITL resume."""
    yield format_sse("started", {"thread_id": thread_id})
    try:
        with open_checkpointer() as checkpointer:
            graph = build_graph(checkpointer=checkpointer)
            config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

            judged_trials: int = 0
            escalated_trials: int = 0
            total_to_judge: int = initial_judge_total

            for update in graph.stream(graph_input, config=config, stream_mode="updates"):
                if "extract_facts" in update:
                    facts: PatientFacts = update["extract_facts"]["facts"]
                    yield format_sse(
                        "step",
                        {"node": "extract_facts", "facts": facts.model_dump()},
                    )
                elif "plan_queries" in update:
                    queries: list[str] = update["plan_queries"]["queries"]
                    yield format_sse(
                        "step",
                        {"node": "plan_queries", "queries": queries},
                    )
                elif "search_trials" in update:
                    candidates: list[Trial] = update["search_trials"]["candidate_trials"]
                    total_to_judge = sum(
                        1 for trial in candidates[:effective_judge_count] if trial.criteria
                    )
                    judged_trials = 0
                    escalated_trials = 0
                    yield format_sse(
                        "step",
                        {
                            "node": "search_trials",
                            "candidate_count": len(candidates),
                            "total_to_judge": total_to_judge,
                        },
                    )
                elif "judge_criteria" in update:
                    judged_trials += 1
                    batch_verdicts: list[CriterionVerdict] = update["judge_criteria"].get(
                        "verdicts", []
                    )
                    nct_id: str = batch_verdicts[0].nct_id if batch_verdicts else ""
                    yield format_sse(
                        "step",
                        {
                            "node": "judge_criteria",
                            "judged_count": judged_trials,
                            "total_to_judge": total_to_judge,
                            "nct_id": nct_id,
                        },
                    )
                elif "escalate_criteria" in update:
                    escalated_trials += 1
                    esc_verdicts: list[CriterionVerdict] = update["escalate_criteria"].get(
                        "verdicts", []
                    )
                    esc_nct_id: str = esc_verdicts[0].nct_id if esc_verdicts else ""
                    model_used: str = esc_verdicts[0].model_used if esc_verdicts else ""
                    yield format_sse(
                        "step",
                        {
                            "node": "escalate_criteria",
                            "escalated_count": escalated_trials,
                            "nct_id": esc_nct_id,
                            "model_used": model_used,
                        },
                    )
                elif "rank_trials" in update:
                    yield format_sse("step", {"node": "rank_trials"})
                elif "prepare_questions" in update:
                    questions: list[str] = update["prepare_questions"].get(
                        "followup_questions", []
                    )
                    yield format_sse(
                        "step",
                        {"node": "prepare_questions", "questions": questions},
                    )
                elif "ask_human" in update:
                    judged_trials = 0
                    escalated_trials = 0
                    yield format_sse(
                        "step",
                        {
                            "node": "ask_human",
                            "total_to_judge": total_to_judge,
                        },
                    )

            # Inspect the saved checkpoint to see if execution paused or finished
            snapshot = graph.get_state(config)
            pending_questions: list[str] = extract_interrupt_questions(snapshot)
            payload: MatchResultPayload = build_result_payload(
                thread_id,
                snapshot.values,
                pending_questions=pending_questions,
            )
            if pending_questions:
                yield format_sse("interrupt", payload.model_dump())
            else:
                yield format_sse("complete", payload.model_dump())
    except Exception as exc:
        yield format_sse("error", {"message": str(exc)})


# ---- FastAPI Application ----

app: FastAPI = FastAPI(
    title="Clinical Trial Matching Agent",
    description="Web UI and API for matching clinical notes to ClinicalTrials.gov trials.",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the single-page clinical trial matching frontend."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health_check() -> dict[str, str]:
    """Simple liveness endpoint for local checks and container health probes."""
    return {"status": "ok"}


@app.get("/api/patients", response_model=list[PatientSample])
def get_patients() -> list[PatientSample]:
    """Return TREC sample patients so users can test with one click."""
    return load_sample_patients()


@app.get("/api/threads", response_model=list[ThreadSummary])
def get_threads() -> list[ThreadSummary]:
    """List previously checkpointed matching runs from data/checkpoints.db."""
    return list_saved_threads()


@app.get("/api/threads/{thread_id}", response_model=MatchResultPayload)
def get_thread(thread_id: str) -> MatchResultPayload:
    """Return the saved state and trial verdicts for one checkpointed run."""
    payload: MatchResultPayload | None = load_saved_thread(thread_id)
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=f'No saved run found for thread "{thread_id}".',
        )
    return payload


@app.post("/api/match")
def match_patient_stream(request: MatchRequest) -> StreamingResponse:
    """Start a new matching run and stream step progress as Server-Sent Events."""
    thread_id: str = generate_thread_id(request.thread_id)
    effective_judge_count: int = min(request.judge_count, request.candidate_count)
    settings: AgentSettings = AgentSettings(
        use_filter=request.use_filter,
        candidate_count=request.candidate_count,
        judge_count=effective_judge_count,
        use_routing=request.use_routing,
        enable_hitl=request.enable_hitl,
        max_hitl_rounds=request.max_hitl_rounds,
    )
    inputs: dict[str, Any] = {
        "patient_note": request.patient_note.strip(),
        "settings": settings,
    }
    return StreamingResponse(
        stream_graph_run(
            thread_id=thread_id,
            graph_input=inputs,
            initial_judge_total=0,
            effective_judge_count=effective_judge_count,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/threads/{thread_id}/resume")
def resume_thread_stream(thread_id: str, request: ResumeRequest) -> StreamingResponse:
    """Resume a paused HITL thread from data/checkpoints.db with the human's answer."""
    with open_checkpointer() as checkpointer:
        graph = build_graph(checkpointer=checkpointer)
        config: RunnableConfig = {"configurable": {"thread_id": thread_id}}
        snapshot = graph.get_state(config)
        if not snapshot or not snapshot.values:
            raise HTTPException(
                status_code=404,
                detail=f'No saved run found for thread "{thread_id}".',
            )
        pending_questions: list[str] = extract_interrupt_questions(snapshot)
        if not pending_questions:
            raise HTTPException(
                status_code=400,
                detail=f'Thread "{thread_id}" is not waiting for follow-up input.',
            )
        unresolved_count: int = (
            len(find_unresolved_possible_trials(snapshot.values))
            if request.answer.strip()
            else 0
        )

    return StreamingResponse(
        stream_graph_run(
            thread_id=thread_id,
            graph_input=Command(resume=request.answer.strip()),
            initial_judge_total=unresolved_count,
            effective_judge_count=unresolved_count,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    uvicorn.run("deploy.web_app:app", host="127.0.0.1", port=8000, reload=False)
