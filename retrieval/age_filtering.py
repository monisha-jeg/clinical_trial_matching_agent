"""Demographic eligibility filtering (age and sex) against the trials SQLite database.

Depends only on the Python standard library so age/sex filtering logic can be
imported and unit-tested without loading embedding or reranking models.
"""
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from retrieval.models import DATABASE

# How many of each unit make a year, for ages such as "18 Years" or "6 Months"
UNITS_PER_YEAR: dict[str, float] = {
    "year": 1.0,
    "month": 12.0,
    "week": 52.18,
    "day": 365.25,
    "hour": 365.25 * 24.0,
    "minute": 365.25 * 24.0 * 60.0,
}

# Allow 1% for rounding: the model writes 7 months as 0.5833 years, slightly below an
# exact 7/12. A fixed allowance would be too loose for newborns, whose limits are in days.
AGE_TOLERANCE: float = 0.01


def age_in_years(age_text: str) -> float | None:
    """Turn an age limit such as "6 Months" into years, or None if there is no limit."""
    if age_text in ("", "N/A"):
        return None
    number_text, unit_text = age_text.split()
    singular_unit: str = unit_text.lower().removesuffix("s")
    return float(number_text) / UNITS_PER_YEAR[singular_unit]


def accepts_patient(
    min_age: str,
    max_age: str,
    trial_sex: str,
    age_years: float | None,
    sex: str | None,
) -> bool:
    """Return whether a trial's age and sex limits allow the patient.

    Anything unknown about the patient or the trial counts as allowed.
    """
    if sex is not None and trial_sex in ("Female", "Male"):
        if trial_sex.lower() != sex:
            return False

    if age_years is not None:
        youngest: float | None = age_in_years(min_age)
        oldest: float | None = age_in_years(max_age)
        if youngest is not None and age_years < youngest * (1.0 - AGE_TOLERANCE):
            return False
        if oldest is not None and age_years > oldest * (1.0 + AGE_TOLERANCE):
            return False
    return True


def keep_allowed_trials(
    ranking: Sequence[str],
    age_years: float | None,
    sex: str | None,
    database_path: Path = DATABASE,
) -> list[str]:
    """Return the ranking without trials whose age or sex limits rule the patient out."""
    # Opened on each call because SQLite connections cannot be shared between threads
    database: sqlite3.Connection = sqlite3.connect(database_path)
    allowed_trials: list[str] = []
    try:
        for nct_id in ranking:
            row = database.execute(
                "SELECT min_age, max_age, sex FROM trials WHERE nct_id = ?",
                (nct_id,),
            ).fetchone()
            if row is None:
                continue
            min_age: str = row[0]
            max_age: str = row[1]
            trial_sex: str = row[2]
            if accepts_patient(min_age, max_age, trial_sex, age_years, sex):
                allowed_trials.append(nct_id)
    finally:
        database.close()
    return allowed_trials
