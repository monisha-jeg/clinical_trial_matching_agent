"""Score the whole system against the TREC judgments: retrieval alone or the agent.

Name the systems to compare. The first one is the baseline for the others:

  retrieval       search with the full patient note, then rerank (no LLM)
  agent                 the agent without its optional parts: extract facts, plan
                        queries, search
  agent+filter          also drop trials by the patient's age and sex
  agent+filter+judge    also judge the criteria of the top 20 trials, and move trials
                        that rule the patient out to the bottom

"+" switches on an optional part of the agent. To add another, such as routing, put
it in AgentSettings in agent/graph.py and in AGENT_ADD_ONS below.

Usage:
  python eval/evaluate.py retrieval agent agent+filter
  python eval/evaluate.py retrieval agent+filter --patients 10      # a quick, rough check
  python eval/evaluate.py retrieval agent+filter --year 2022
  python eval/evaluate.py retrieval agent+filter --save "what changed"   # to eval/results.csv

The agent makes 2 Gemini calls per patient, or 22 with judging, at 12 a minute. For the
75 patients from 2021 that is 13 minutes, or over 2 hours with judging, which also
needs more than a day's free calls. If the calls run out, run it again later. Answers are saved in
data/llm_cache.db, so later runs and other add-ons reuse them. Changing a prompt,
schema or model asks again.

The metrics are explained in eval/metrics.py. Times cover search and reranking but
not Gemini, because saved answers and waiting for the rate limit would make those
meaningless.
"""
import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

from langchain_core.globals import set_llm_cache
from langgraph.graph.state import CompiledStateGraph

from agent.graph import AgentSettings, RankedTrial, build_graph
from eval.dataset import load_judged_patients
from eval.metrics import (
    MAX_K,
    ConfigScore,
    Labels,
    print_table,
    save_scores,
    score_config,
)
from eval.saved_answers import SavedAnswers
from retrieval.search import TrialSearch, get_trial_search

# Build paths from this file's location (repo root is one level above eval/)
REPO_DIR: Path = Path(__file__).resolve().parents[1]
RESULTS_FILE: Path = REPO_DIR / "eval" / "results.csv"
LLM_CACHE_FILE: Path = REPO_DIR / "data" / "llm_cache.db"

# Each add-on's name on the command line, and the AgentSettings it changes. Judging more
# than 10 trials lets it bring better ones into the top 10, not just reorder them
AGENT_ADD_ONS: dict[str, dict[str, Any]] = {
    "filter": {"use_filter": True},
    "judge": {"judge_count": 20},
    "route": {"use_routing": True},
}


@dataclass
class Matches:
    """The trials one system found for one patient, plus optional routing stats."""

    ranking: list[str]  # NCT IDs, best first
    search_ms: float
    judged_criteria: int = 0
    escalated_criteria: int = 0
    escalated_calls: int = 0


def parse_system(system: str) -> AgentSettings | None:
    """Turn a name such as "agent+filter" into settings, or None for retrieval alone."""
    if system == "retrieval":
        return None

    base, *add_ons = system.split("+")
    if base != "agent":
        raise argparse.ArgumentTypeError(f'"{system}" must be retrieval, agent or agent+add-on')

    # Start with every add-on off, then switch on the ones that were named. Recall@50
    # needs 50 trials, more than the agent normally passes on
    settings = AgentSettings(use_filter=False, judge_count=0, candidate_count=MAX_K)
    for add_on in add_ons:
        if add_on not in AGENT_ADD_ONS:
            known = ", ".join(AGENT_ADD_ONS)
            raise argparse.ArgumentTypeError(f'unknown add-on "{add_on}". Known: {known}')
        settings = replace(settings, **AGENT_ADD_ONS[add_on])
    return settings


def check_system(system: str) -> str:
    """Return the name unchanged, or raise an error argparse shows if it is not valid."""
    parse_system(system)
    return system


@cache
def get_agent_graph() -> CompiledStateGraph:
    """Compile the agent graph once and reuse it across every patient and system."""
    # Batch evaluation runs statelessly, so leave checkpointing off to avoid keeping
    # every patient's intermediate state in memory
    return build_graph(checkpointer=None)


def warm_up_search(search: TrialSearch) -> None:
    """Run one dummy search and rerank so cold-start costs stay out of patient timings."""
    search.get_trials_for_patient(["warm up"], "warm up", age_years=None, sex=None, count=1)


def match_with_retrieval(patient_note: str) -> Matches:
    """Search with the full note, using the same search and reranker as the agent."""
    start = time.perf_counter()
    ranking = get_trial_search().get_trials_for_patient(
        [patient_note], patient_note, age_years=None, sex=None, count=MAX_K
    )
    return Matches(ranking, (time.perf_counter() - start) * 1000)


def match_with_agent(patient_note: str, settings: AgentSettings) -> Matches:
    """Run the whole agent and return its ranking and escalation counts."""
    ranking: list[RankedTrial] = []
    search_start: float = 0.0
    search_ms: float = 0.0
    judged_criteria: int = 0
    escalated_criteria: int = 0
    escalated_calls: int = 0
    # "updates" gives each step's output as it finishes, which lets us time the search
    # step alone: it starts when plan_queries finishes
    inputs: dict[str, Any] = {"patient_note": patient_note, "settings": settings}
    for update in get_agent_graph().stream(inputs, stream_mode="updates"):
        if "plan_queries" in update:
            search_start = time.perf_counter()
        elif "search_trials" in update:
            search_ms = (time.perf_counter() - search_start) * 1000.0
        elif "judge_criteria" in update:
            judged_criteria += len(update["judge_criteria"].get("verdicts", []))
        elif "escalate_criteria" in update:
            escalated_calls += 1
            escalated_criteria += len(update["escalate_criteria"].get("verdicts", []))
        elif "rank_trials" in update:
            ranking = update["rank_trials"]["ranking"]

    nct_ids: list[str] = []
    for trial in ranking:
        nct_ids.append(trial.nct_id)
    return Matches(
        ranking=nct_ids,
        search_ms=search_ms,
        judged_criteria=judged_criteria,
        escalated_criteria=escalated_criteria,
        escalated_calls=escalated_calls,
    )


def pick_patients(patients: dict[str, str], count: int | None) -> dict[str, str]:
    """Return count patients spread evenly over the list, or all of them if None."""
    if count is None or count >= len(patients):
        return patients
    patient_ids = list(patients)
    # Take every 15th patient, for example, to get 5 of 75
    step = len(patient_ids) // count
    evenly_spaced_ids = patient_ids[::step]
    picked_ids = evenly_spaced_ids[:count]  # can be a few too many, so trim
    return {patient_id : patients[patient_id] for patient_id in picked_ids}


def score_system(
    system: str,
    patients: dict[str, str],
    labels: dict[str, Labels],
    baseline: ConfigScore | None,
) -> ConfigScore:
    """Find trials for every patient with one system, and score them."""
    settings = parse_system(system)
    rankings: dict[str, list[str]] = {}
    times_ms: list[float] = []
    total_judged_criteria: int = 0
    total_escalated_criteria: int = 0
    total_escalated_calls: int = 0
    for i, (patient_id, patient_note) in enumerate(patients.items(), start=1):
        print(f"\r{system}: patient {i} of {len(patients)}", end="", flush=True)
        if settings is None:
            matches = match_with_retrieval(patient_note)
        else:
            matches = match_with_agent(patient_note, settings)
        rankings[patient_id] = matches.ranking
        times_ms.append(matches.search_ms)
        total_judged_criteria += matches.judged_criteria
        total_escalated_criteria += matches.escalated_criteria
        total_escalated_calls += matches.escalated_calls
    print()
    if settings is not None and settings.use_routing and total_judged_criteria > 0:
        escalation_pct: float = (total_escalated_criteria / total_judged_criteria) * 100.0
        print(
            f"  routing ({settings.frontier_model}): escalated "
            f"{total_escalated_criteria}/{total_judged_criteria} criteria "
            f"({escalation_pct:.1f}%) across {total_escalated_calls} trial calls"
        )
    return score_config(system, rankings, labels, times_ms, baseline)


def read_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description="Score retrieval and the agent on TREC patients.")
    parser.add_argument(
        "systems", nargs="+", type=check_system, metavar="SYSTEM",
        help="retrieval, or agent with any of +filter, +judge and +route; the first is the baseline",
    )
    parser.add_argument(
        "--year", type=int, choices=[2021, 2022], default=2021, help="which TREC patients to score"
    )
    parser.add_argument(
        "--patients", type=int, metavar="N", help="score only N patients, for a quick check"
    )
    parser.add_argument("--save", metavar="NOTE", help="append the scores to eval/results.csv")
    options = parser.parse_args(arguments)
    if options.patients is not None and options.patients < 2:
        parser.error("--patients must be at least 2, to work out the error")
    return options


def main() -> None:
    """Score each system on the same patients, then print or save the results."""
    options = read_arguments()

    # 1. Load the search and the patients, then warm up the models before timing starts
    search = get_trial_search()
    warm_up_search(search)
    indexed_trials: set[str] = search.indexed_trial_ids()
    all_patients, all_labels = load_judged_patients(indexed_trials, options.year)
    patients = pick_patients(all_patients, options.patients)
    labels: dict[str, Labels] = {}
    for patient_id in patients:
        labels[patient_id] = all_labels[patient_id]
    print(f"Index: {len(indexed_trials)} trials. Scoring {len(patients)} patients.")

    # 2. Reuse Gemini's saved answers instead of asking the same question again
    set_llm_cache(SavedAnswers(LLM_CACHE_FILE))

    # 3. Score each system. The first one is what the others are compared with
    scores: list[ConfigScore] = []
    for system in options.systems:
        baseline = scores[0] if scores else None
        scores.append(score_system(system, patients, labels, baseline))

    # 4. Report
    print()
    print_table(scores, len(indexed_trials))
    if options.save is not None:
        note = f"{options.year}, {options.save}"
        save_scores(
            scores, note, len(indexed_trials), search.chunk_count, len(patients), RESULTS_FILE
        )


if __name__ == "__main__":
    main()
