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
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field

from llm import BadAnswerError, get_model

# Python only looks for imports next to the script being run, so add retrieval/
sys.path.append(str(Path(__file__).resolve().parents[1] / "retrieval"))
from trial_search import CANDIDATE_COUNT, Trial, get_trial_search  # noqa: E402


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


# ---- Settings: optional parts of the agent that can be switched on or off ----

@dataclass(frozen=True)
class AgentSettings:
    """How to run the agent. evaluate.py uses this to compare versions of it."""

    use_filter: bool = True  # drop trials whose age or sex limits rule the patient out
    candidate_count: int = CANDIDATE_COUNT  # trials search_trials passes on
    judge_count: int = CANDIDATE_COUNT  # how many of those to judge, best first; 0 for none


# ---- State: the data passed between steps ----

class MatchState(TypedDict, total=False):
    """Everything known so far. Only patient_note, and optionally settings, is set at the start."""

    patient_note: str
    settings: AgentSettings
    facts: PatientFacts
    queries: list[str]
    candidate_trials: list[Trial]  # best match first, with their criteria
    # operator.add joins the lists from the parallel judges, instead of keeping only one
    verdicts: Annotated[list[CriterionVerdict], operator.add]
    ranking: list[RankedTrial]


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


# ---- Graph: the order the steps run in ----

def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> CompiledStateGraph:
    """Connect the five steps, with one parallel judge_criteria per trial.

    Pass a checkpointer (such as MemorySaver) to save state after each step so a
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

    graph.add_edge(START, "extract_facts")
    graph.add_edge("extract_facts", "plan_queries")
    graph.add_edge("plan_queries", "search_trials")
    # The function decides at run time how many copies of judge_criteria to start
    graph.add_conditional_edges(
        "search_trials", send_trials_to_judges, ["judge_criteria", "rank_trials"]
    )
    # A search-again loop would go here: a conditional edge from judge_criteria
    # back to plan_queries when too few trials fit, with a limit on the rounds
    graph.add_edge("judge_criteria", "rank_trials")
    graph.add_edge("rank_trials", END)

    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())
