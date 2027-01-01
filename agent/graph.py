"""Agent that matches one patient to clinical trials.

Every patient goes through the same five steps in the same order. judge_criteria runs
once per trial, all at the same time:

                                                   +-> judge_criteria -+
  extract_facts -> plan_queries -> search_trials --+-> judge_criteria -+--> rank_trials
                                                   +-> judge_criteria -+

Needs: pip install -r requirements.txt, a Gemini API key for the LLM steps (see
llm.py), and the search indexes from indexing/build_index.py

  python agent/graph.py           # print the graph as a Mermaid diagram
"""
import operator
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send, interrupt
from pydantic import BaseModel, Field

from agent.llm import BadAnswerError, get_model
from retrieval.models import Criterion, Trial
from retrieval.search import CANDIDATE_COUNT, get_trial_search


# ---- Schemas: the shape of each step's output ----

class PatientFacts(BaseModel):
    """Details pulled from the patient note. None or empty means not mentioned."""

    # The model reads these descriptions, so they are part of the instructions.
    # No field has a default, so the model must answer each one, even with null.
    # Age allows fractions because some patients are babies.
    age_years: float | None = Field(description="Age in years; 0.5 for a 6-month-old")
    sex: Literal["female", "male"] | None
    conditions: list[str] = Field(
        description="Diagnoses, past and present, and symptoms, one per item"
    )
    medications: list[str] = Field(
        description="Drugs the patient takes or has taken, names only, one per item"
    )


class SearchPlan(BaseModel):
    """The searches to run for one patient."""

    queries: list[str] = Field(
        min_length=1, max_length=5, description="Short search phrases, most important first"
    )


# "eligible" and "not_eligible" describe the patient, not the criterion: a patient who
# meets an exclusion criterion is "not_eligible"
Verdict = Literal["eligible", "not_eligible", "needs_info"]


class CriterionAnswer(BaseModel):
    """The model's decision on one numbered criterion."""

    criterion_number: int
    # Asked for before the verdict, so the model reasons first and then decides
    rationale: str = Field(description="One short sentence on what the note says about this")
    verdict: Verdict
    confidence: float = Field(ge=0, le=1, description="How sure you are of the verdict")


class TrialAnswer(BaseModel):
    """The model's decisions on every criterion of one trial."""

    answers: list[CriterionAnswer]


class CriterionVerdict(BaseModel):
    """The decision on one eligibility criterion of one trial, with the trial's own words."""

    nct_id: str
    section: str  # "inclusion", "exclusion" or "unspecified"
    criterion_quote: str  # copied from the trial by code, so it is always exact
    verdict: Verdict
    rationale: str
    confidence: float


# "possible" has no verdict of not_eligible, and "ruled_out" has at least one.
# "not_judged" has no verdicts, because it was not sent to be judged or that failed
TrialStatus = Literal["possible", "not_judged", "ruled_out"]


class RankedTrial(BaseModel):
    """One trial's place in the final ranking."""

    rank: int
    nct_id: str
    title: str
    status: TrialStatus
    eligible_count: int  # how many criteria got each verdict
    not_eligible_count: int
    needs_info_count: int


class FollowUpPlan(BaseModel):
    """Consolidated clinical follow-up questions to resolve needs_info criteria."""

    questions: list[str] = Field(
        min_length=1,
        max_length=5,
        description="Short, specific, non-redundant questions for a clinician or patient",
    )


# ---- Settings: optional parts of the agent that can be switched on or off ----

@dataclass(frozen=True)
class AgentSettings:
    """How to run the agent. evaluate.py uses this to compare versions of it."""

    use_filter: bool = True  # drop trials whose age or sex limits rule the patient out
    candidate_count: int = CANDIDATE_COUNT  # trials search_trials passes on
    judge_count: int = CANDIDATE_COUNT  # how many of those to judge, best first; 0 for none
    enable_hitl: bool = False  # pause to ask follow-up questions on needs_info criteria
    max_hitl_rounds: int = 1  # maximum human follow-up rounds before finalizing
    hitl_trial_count: int = 5  # top "possible" trials considered when drafting questions


# ---- State: the data passed between steps ----

def merge_verdicts(
    existing: list[CriterionVerdict],
    incoming: list[CriterionVerdict],
) -> list[CriterionVerdict]:
    """Combine verdicts, letting newer verdicts overwrite older ones for the same criterion.

    Used instead of operator.add so HITL re-judging updates needs_info entries in place
    rather than leaving duplicate verdicts for rank_trials to double-count.
    """
    merged: dict[tuple[str, str, str], CriterionVerdict] = {}
    for verdict in existing:
        key: tuple[str, str, str] = (verdict.nct_id, verdict.section, verdict.criterion_quote)
        merged[key] = verdict
    for verdict in incoming:
        key = (verdict.nct_id, verdict.section, verdict.criterion_quote)
        merged[key] = verdict
    return list(merged.values())


class MatchState(TypedDict, total=False):
    """Everything known so far. Only patient_note, and optionally settings, is set at the start."""

    patient_note: str
    settings: AgentSettings
    facts: PatientFacts
    queries: list[str]
    candidate_trials: list[Trial]  # best match first, with their criteria
    # merge_verdicts joins parallel judges and updates criteria cleanly across HITL rounds
    verdicts: Annotated[list[CriterionVerdict], merge_verdicts]
    ranking: list[RankedTrial]
    followup_questions: list[str]  # questions drafted for the current HITL pause
    clarifications: Annotated[list[str], operator.add]  # Q&A replies supplied by the human
    last_clarification: str  # latest human reply (empty string means the user skipped)
    hitl_rounds: int  # how many HITL follow-up rounds have finished


class JudgeTask(TypedDict):
    """What each parallel judge_criteria gets, instead of the whole state."""

    patient_note: str
    trial: Trial


# ---- Steps: each reads the state and returns only the fields it adds ----

def extract_facts(state: MatchState) -> MatchState:
    """Step 1 (LLM): turn patient_note into facts."""
    instructions = (
        "Extract facts about the patient from the clinical note you are given. The facts are\n"
        "used to search for clinical trials the patient could join.\n"
        "\n"
        "- Use only what the note says. Do not add a diagnosis it does not state.\n"
        '- Leave out anything the note rules out, such as "denies chest pain", and conditions\n'
        "  that belong to relatives.\n"
        '- Write abbreviations in full: "HTN" becomes "hypertension".\n'
    )
    # A bad answer should not crash the whole run; fall back to empty facts so the
    # age/sex filter drops nothing and plan_queries searches with the full note instead
    try:
        facts = get_model().ask(instructions, state["patient_note"], PatientFacts)
    except BadAnswerError as error:
        print(f"Could not extract facts: {error}", file=sys.stderr)
        facts = PatientFacts(age_years=None, sex=None, conditions=[], medications=[])
    return {"facts": facts}


def plan_queries(state: MatchState) -> MatchState:
    """Step 2 (LLM): write search queries from facts."""
    instructions = (
        "Write search queries to find clinical trials this patient could join. You are given\n"
        "facts from the patient's note. The search covers trial titles, summaries and\n"
        "eligibility criteria, and matches on both keywords and meaning.\n"
        "\n"
        "- Start with the patient's main problem, the one a trial would most likely treat.\n"
        "- If the findings clearly point to a diagnosis that is not named, write a query for it.\n"
        "- Give each query a different angle, such as another condition, a complication or a\n"
        "  treatment. Do not reword the same query.\n"
        "- Keep each query to a short phrase of medical terms, without the patient's age or sex.\n"
        "- Skip minor symptoms that the main problem already explains.\n"
    )
    facts = state["facts"]
    # If extract_facts failed or found no clinical terms, skip the LLM call and
    # fall back to searching with the full patient note directly
    if not facts.conditions and not facts.medications:
        return {"queries": [state["patient_note"]]}

    facts_as_json = facts.model_dump_json(indent=2)
    # Fall back to searching with the full patient note if Gemini's reply fails
    try:
        plan = get_model().ask(instructions, facts_as_json, SearchPlan)
    except BadAnswerError as error:
        print(f"Could not plan queries: {error}", file=sys.stderr)
        return {"queries": [state["patient_note"]]}
    return {"queries": plan.queries}


def search_trials(state: MatchState) -> MatchState:
    """Step 3 (no LLM): find trials matching the queries, age and sex, with their criteria."""
    settings = state.get("settings", AgentSettings())

    # An unknown age and sex rule nothing out, which switches the filter off
    age_years: float | None = None
    sex: str | None = None
    if settings.use_filter:
        age_years = state["facts"].age_years
        sex = state["facts"].sex

    search = get_trial_search()
    nct_ids = search.get_trials_for_patient(
        state["queries"], state["patient_note"], age_years, sex, settings.candidate_count
    )
    return {"candidate_trials": search.load_trials(nct_ids)}


def send_trials_to_judges(state: MatchState) -> list[Send] | str:
    """Start one judge_criteria per trial, all at the same time.

    LangGraph runs a copy of the step for each Send, then waits for all of them.
    """
    settings = state.get("settings", AgentSettings())
    tasks: list[Send] = []
    for trial in state["candidate_trials"][: settings.judge_count]:
        # A trial without criteria leaves nothing to judge
        if trial.criteria:
            task: JudgeTask = {"patient_note": state["patient_note"], "trial": trial}
            tasks.append(Send("judge_criteria", task))

    # With nothing to judge, go straight to ranking
    if not tasks:
        return "rank_trials"
    return tasks


def judge_criteria(state: JudgeTask) -> MatchState:
    """Step 4 (LLM): give a verdict on each criterion of one trial."""
    instructions = (
        "Decide whether a patient meets each eligibility criterion of a clinical trial. You\n"
        "are given the patient's note and the trial's numbered criteria. Answer every number\n"
        "exactly once.\n"
        "\n"
        "The verdict says whether the patient can join as far as that criterion goes:\n"
        "- eligible: the patient meets an inclusion criterion, or an exclusion criterion does\n"
        "  not apply to them.\n"
        "- not_eligible: the patient fails an inclusion criterion, or an exclusion criterion\n"
        "  applies to them.\n"
        "- needs_info: the note does not say enough to decide. Use this rather than guessing.\n"
        "\n"
        "- For a criterion marked unspecified, work out from its wording whether it describes\n"
        "  who can join or who cannot.\n"
        "- You may draw clear medical conclusions from the note, such as a diagnosis its\n"
        "  findings establish.\n"
        "- Something the note does not mention is not evidence against the patient. Use\n"
        "  not_eligible only when the note shows a conflict.\n"
    )
    trial = state["trial"]

    # Number the criteria, so the model can refer to them without copying the text
    criterion_lines: list[str] = []
    for number, criterion in enumerate(trial.criteria, start=1):
        label = criterion.section
        if criterion.category:
            label += f", {criterion.category}"
        criterion_lines.append(f"{number}. [{label}] {criterion.text}")
    numbered_criteria = "\n".join(criterion_lines)
    content = (
        f"Patient note:\n{state['patient_note']}\n\n"
        f"Trial: {trial.title}\n{trial.summary}\n\n"
        f"Criteria:\n{numbered_criteria}"
    )

    # One bad answer should not lose the other trials, so leave this one unjudged
    try:
        trial_answer = get_model().ask(instructions, content, TrialAnswer)
    except BadAnswerError as error:
        print(f"Could not judge {trial.nct_id}: {error}", file=sys.stderr)
        return {"verdicts": []}

    answers_by_number: dict[int, CriterionAnswer] = {}
    for answer in trial_answer.answers:
        answers_by_number[answer.criterion_number] = answer

    # Go through the trial's criteria, not the answers, so a skipped one still shows up
    verdicts: list[CriterionVerdict] = []
    for number, criterion in enumerate(trial.criteria, start=1):
        answer = answers_by_number.get(
            number,
            CriterionAnswer(
                criterion_number=number,
                rationale="The model skipped this criterion.",
                verdict="needs_info",
                confidence=0,
            ),
        )
        verdicts.append(
            CriterionVerdict(
                nct_id=trial.nct_id,
                section=criterion.section,
                criterion_quote=criterion.text,
                verdict=answer.verdict,
                rationale=answer.rationale,
                confidence=answer.confidence,
            )
        )
    return {"verdicts": verdicts}


def rank_trials(state: MatchState) -> MatchState:
    """Step 5 (no LLM): order the trials by their verdicts.

    Possible trials come first, then ones that were not judged, then ones ruled out.
    Within each group, trials keep the order the search gave them.
    """
    # Count each trial's verdicts
    verdict_counts: dict[str, Counter[Verdict]] = {}
    for trial in state["candidate_trials"]:
        verdict_counts[trial.nct_id] = Counter()
    for verdict in state.get("verdicts", []):
        verdict_counts[verdict.nct_id][verdict.verdict] += 1

    # Sort the trials into the three groups
    groups: dict[TrialStatus, list[Trial]] = {"possible": [], "not_judged": [], "ruled_out": []}
    for trial in state["candidate_trials"]:
        counts = verdict_counts[trial.nct_id]
        if counts.total() == 0:
            groups["not_judged"].append(trial)
        elif counts["not_eligible"] > 0:
            groups["ruled_out"].append(trial)
        else:
            groups["possible"].append(trial)

    # Join the groups in order and number the trials
    ranking: list[RankedTrial] = []
    for status, trials in groups.items():
        for trial in trials:
            counts = verdict_counts[trial.nct_id]
            ranking.append(
                RankedTrial(
                    rank=len(ranking) + 1,
                    nct_id=trial.nct_id,
                    title=trial.title,
                    status=status,
                    eligible_count=counts["eligible"],
                    not_eligible_count=counts["not_eligible"],
                    needs_info_count=counts["needs_info"],
                )
            )
    return {"ranking": ranking}


def format_patient_context(state: MatchState) -> str:
    """Return the patient note enriched with any follow-up answers provided during HITL."""
    clarifications: list[str] = state.get("clarifications", [])
    if not clarifications:
        return state["patient_note"]
    joined: str = "\n\n".join(clarifications)
    return f"{state['patient_note']}\n\nAdditional patient information:\n{joined}"


def find_unresolved_possible_trials(state: MatchState) -> list[tuple[Trial, list[Criterion]]]:
    """Return (trial, needs_info_criteria) for the top possible trials still missing info."""
    settings: AgentSettings = state.get("settings", AgentSettings())
    trials_by_id: dict[str, Trial] = {}
    for trial in state.get("candidate_trials", []):
        trials_by_id[trial.nct_id] = trial

    # Track which (nct_id, section, quote) entries currently have a needs_info verdict
    needs_info_keys: set[tuple[str, str, str]] = set()
    for verdict in state.get("verdicts", []):
        if verdict.verdict == "needs_info":
            needs_info_keys.add((verdict.nct_id, verdict.section, verdict.criterion_quote))

    unresolved: list[tuple[Trial, list[Criterion]]] = []
    possible_seen: int = 0
    for ranked in state.get("ranking", []):
        if ranked.status != "possible":
            continue
        possible_seen += 1
        if possible_seen > settings.hitl_trial_count:
            break
        if ranked.needs_info_count == 0:
            continue

        trial: Trial | None = trials_by_id.get(ranked.nct_id)
        if trial is None:
            continue

        missing_criteria: list[Criterion] = []
        for criterion in trial.criteria:
            key: tuple[str, str, str] = (trial.nct_id, criterion.section, criterion.text)
            if key in needs_info_keys:
                missing_criteria.append(criterion)
        if missing_criteria:
            unresolved.append((trial, missing_criteria))
    return unresolved


def route_after_ranking(state: MatchState) -> str:
    """Decide whether to pause for human follow-up questions or finish."""
    settings: AgentSettings = state.get("settings", AgentSettings())
    if not settings.enable_hitl:
        return END
    if state.get("hitl_rounds", 0) >= settings.max_hitl_rounds:
        return END
    if not find_unresolved_possible_trials(state):
        return END
    return "prepare_questions"


def prepare_questions(state: MatchState) -> MatchState:
    """Step 6a (LLM): consolidate needs_info criteria into 1-5 concise clinician questions.

    Kept in its own node before ask_human so resuming from a checkpoint does not
    re-execute this LLM call when LangGraph replays the interrupted node.
    """
    unresolved: list[tuple[Trial, list[Criterion]]] = find_unresolved_possible_trials(state)
    lines: list[str] = []
    fallback_questions: list[str] = []
    seen_texts: set[str] = set()
    for trial, criteria in unresolved:
        lines.append(f"Trial {trial.nct_id} ({trial.title}):")
        for criterion in criteria:
            lines.append(f"  - [{criterion.section}] {criterion.text}")
            if criterion.text not in seen_texts and len(fallback_questions) < 3:
                seen_texts.add(criterion.text)
                fallback_questions.append(
                    f"Does the patient meet or have info on: {criterion.text}"
                )

    instructions: str = (
        "Write 1 to 5 short, direct clinical follow-up questions to ask a clinician or patient\n"
        "so we can resolve missing eligibility criteria for the top candidate clinical trials.\n"
        "\n"
        "- Group and deduplicate overlapping criteria (for example, ask once for HbA1c or eGFR\n"
        "  even if several trials require it).\n"
        "- Prioritize the highest-impact clinical facts that could rule trials in or out\n"
        "  (labs, staging, prior treatments, comorbidities, pregnancy/contraception).\n"
        "- Skip boilerplate administrative items like 'able to give informed consent'.\n"
        "- Keep each question concise, plain English, and directly answerable.\n"
    )
    content: str = (
        f"Patient context so far:\n{format_patient_context(state)}\n\n"
        f"Unresolved needs_info criteria:\n" + "\n".join(lines)
    )

    try:
        plan: FollowUpPlan = get_model().ask(instructions, content, FollowUpPlan)
        questions: list[str] = plan.questions
    except BadAnswerError as error:
        print(f"Could not draft follow-up questions: {error}", file=sys.stderr)
        questions = fallback_questions
    return {"followup_questions": questions}


def ask_human(state: MatchState) -> MatchState:
    """Step 6b (no LLM): pause execution via interrupt() and record the human's reply."""
    questions: list[str] = state.get("followup_questions", [])
    raw_answer: object = interrupt(questions)
    answer_text: str = str(raw_answer).strip() if raw_answer is not None else ""
    next_round: int = state.get("hitl_rounds", 0) + 1

    if not answer_text:
        # User chose to skip follow-up; finish without extra LLM calls
        return {
            "last_clarification": "",
            "hitl_rounds": next_round,
            "followup_questions": [],
        }

    questions_block: str = "\n".join(f"- {q}" for q in questions)
    clarification_entry: str = (
        f"Follow-up questions:\n{questions_block}\n\n"
        f"Clinician/patient response:\n{answer_text}"
    )
    return {
        "clarifications": [clarification_entry],
        "last_clarification": answer_text,
        "hitl_rounds": next_round,
        "followup_questions": [],
    }


def send_unresolved_trials_to_judges(state: MatchState) -> list[Send] | str:
    """After a human reply, re-judge ONLY the unresolved needs_info criteria of top trials."""
    if not state.get("last_clarification"):
        return END

    enriched_note: str = format_patient_context(state)
    tasks: list[Send] = []
    for trial, missing_criteria in find_unresolved_possible_trials(state):
        slim_trial: Trial = Trial(
            nct_id=trial.nct_id,
            title=trial.title,
            summary=trial.summary,
            criteria=missing_criteria,
        )
        task: JudgeTask = {"patient_note": enriched_note, "trial": slim_trial}
        tasks.append(Send("judge_criteria", task))

    if not tasks:
        return END
    return tasks


# ---- Graph: the order the steps run in ----

def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Connect the matching steps, with parallel judge_criteria and optional HITL follow-up.

    Pass a checkpointer (such as SqliteSaver) to save state after each step so a
    run can be inspected or paused and resumed later. Leave it None for stateless
    batch runs such as evaluation.
    """
    graph = StateGraph(MatchState)

    graph.add_node("extract_facts", extract_facts)
    graph.add_node("plan_queries", plan_queries)
    graph.add_node("search_trials", search_trials)
    # This step gets a JudgeTask from its Send, not the shared state
    graph.add_node("judge_criteria", judge_criteria, input_schema=JudgeTask)
    graph.add_node("rank_trials", rank_trials)
    graph.add_node("prepare_questions", prepare_questions)
    graph.add_node("ask_human", ask_human)

    graph.add_edge(START, "extract_facts")
    graph.add_edge("extract_facts", "plan_queries")
    graph.add_edge("plan_queries", "search_trials")
    # The function decides at run time how many copies of judge_criteria to start
    graph.add_conditional_edges(
        "search_trials", send_trials_to_judges, ["judge_criteria", "rank_trials"]
    )
    graph.add_edge("judge_criteria", "rank_trials")
    # When HITL is enabled and top possible trials still need info, draft questions and pause
    graph.add_conditional_edges(
        "rank_trials", route_after_ranking, ["prepare_questions", END]
    )
    graph.add_edge("prepare_questions", "ask_human")
    # After the human answers, re-judge only the unresolved criteria and re-rank
    graph.add_conditional_edges(
        "ask_human", send_unresolved_trials_to_judges, ["judge_criteria", END]
    )

    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())
