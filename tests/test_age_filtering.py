"""Unit tests for retrieval/age_filtering.py.

Uses only the Python standard library and a temporary SQLite database so these
tests run fast in CI without ML dependencies or data/trials.db.
"""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from retrieval.age_filtering import (
    accepts_patient,
    age_in_years,
    keep_allowed_trials,
)


class TestAgeInYears(unittest.TestCase):
    """Tests for parsing ClinicalTrials.gov age strings into years."""

    def test_missing_or_na_returns_none(self) -> None:
        """Empty strings and 'N/A' indicate no age limit."""
        self.assertIsNone(age_in_years(""))
        self.assertIsNone(age_in_years("N/A"))

    def test_parses_singular_and_plural_units(self) -> None:
        """Both singular ('1 Year') and plural ('18 Years', '6 Months') units convert accurately."""
        eighteen_years: float | None = age_in_years("18 Years")
        one_year: float | None = age_in_years("1 Year")
        six_months: float | None = age_in_years("6 Months")
        one_week: float | None = age_in_years("1 Week")
        thirty_days: float | None = age_in_years("30 Days")

        self.assertIsNotNone(eighteen_years)
        self.assertIsNotNone(one_year)
        self.assertIsNotNone(six_months)
        self.assertIsNotNone(one_week)
        self.assertIsNotNone(thirty_days)

        assert eighteen_years is not None
        assert one_year is not None
        assert six_months is not None
        assert one_week is not None
        assert thirty_days is not None

        self.assertAlmostEqual(eighteen_years, 18.0, places=6)
        self.assertAlmostEqual(one_year, 1.0, places=6)
        self.assertAlmostEqual(six_months, 0.5, places=6)
        self.assertAlmostEqual(one_week, 1.0 / 52.18, places=6)
        self.assertAlmostEqual(thirty_days, 30.0 / 365.25, places=6)


class TestAcceptsPatient(unittest.TestCase):
    """Tests for demographic eligibility checks on a single trial."""

    def test_sex_filtering(self) -> None:
        """Sex-restricted trials reject the opposite sex and allow matching or unknown sex."""
        self.assertTrue(
            accepts_patient("18 Years", "65 Years", "Female", age_years=30.0, sex="female")
        )
        self.assertFalse(
            accepts_patient("18 Years", "65 Years", "Female", age_years=30.0, sex="male")
        )
        self.assertTrue(
            accepts_patient("18 Years", "65 Years", "All", age_years=30.0, sex="male")
        )
        # Unknown patient sex should not rule out a trial
        self.assertTrue(
            accepts_patient("18 Years", "65 Years", "Female", age_years=30.0, sex=None)
        )

    def test_age_bounds_and_unknown_age(self) -> None:
        """Patients outside min/max bounds are rejected; unknown limits or ages are allowed."""
        self.assertTrue(
            accepts_patient("18 Years", "65 Years", "All", age_years=18.0, sex="female")
        )
        self.assertFalse(
            accepts_patient("18 Years", "65 Years", "All", age_years=17.0, sex="female")
        )
        self.assertFalse(
            accepts_patient("18 Years", "65 Years", "All", age_years=70.0, sex="female")
        )
        # Missing upper or lower bound means open-ended
        self.assertTrue(
            accepts_patient("18 Years", "N/A", "All", age_years=95.0, sex="male")
        )
        self.assertTrue(
            accepts_patient("N/A", "12 Years", "All", age_years=5.0, sex="male")
        )
        # Unknown patient age should not rule out a trial
        self.assertTrue(
            accepts_patient("18 Years", "65 Years", "All", age_years=None, sex="male")
        )

    def test_age_rounding_tolerance(self) -> None:
        """Values slightly below min_age due to decimal rounding (e.g., 7 months) stay allowed."""
        # 7 / 12 = 0.583333..., so 0.5833 is slightly below exact 7 months but within 1% tolerance
        self.assertTrue(
            accepts_patient("7 Months", "5 Years", "All", age_years=0.5833, sex=None)
        )
        # Clearly below 1% tolerance (0.5833 * 0.99 ~= 0.5775) should be rejected
        self.assertFalse(
            accepts_patient("7 Months", "5 Years", "All", age_years=0.55, sex=None)
        )


class TestKeepAllowedTrials(unittest.TestCase):
    """Tests for filtering a ranked list of NCT IDs against a SQLite trials table."""

    def test_filters_ineligible_and_missing_trials_preserving_order(self) -> None:
        """Only matching trials present in SQLite remain, in their original rank order."""
        # Build a tiny temporary SQLite DB with the same columns queried by keep_allowed_trials
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path: Path = Path(temp_dir) / "trials.db"
            connection: sqlite3.Connection = sqlite3.connect(db_path)
            try:
                connection.execute(
                    """
                    CREATE TABLE trials (
                        nct_id TEXT PRIMARY KEY,
                        min_age TEXT,
                        max_age TEXT,
                        sex TEXT
                    )
                    """
                )
                sample_rows: list[tuple[str, str, str, str]] = [
                    ("NCT0001", "18 Years", "65 Years", "All"),      # allowed
                    ("NCT0002", "18 Years", "65 Years", "Female"),   # excluded by sex
                    ("NCT0003", "50 Years", "80 Years", "All"),      # excluded by min_age
                    ("NCT0004", "N/A", "N/A", "Male"),               # allowed
                ]
                connection.executemany(
                    "INSERT INTO trials (nct_id, min_age, max_age, sex) VALUES (?, ?, ?, ?)",
                    sample_rows,
                )
                connection.commit()
            finally:
                connection.close()

            ranking: list[str] = ["NCT0004", "NCT0002", "NCT9999", "NCT0001", "NCT0003"]
            filtered: list[str] = keep_allowed_trials(
                ranking=ranking,
                age_years=35.0,
                sex="male",
                database_path=db_path,
            )

            # NCT0004 and NCT0001 pass and keep their original order; NCT9999 is missing
            self.assertEqual(filtered, ["NCT0004", "NCT0001"])


if __name__ == "__main__":
    unittest.main()
