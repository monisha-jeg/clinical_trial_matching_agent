"""Keeps Gemini's answers on disk, so evaluate.py can repeat a run without new calls.

Switch it on once, and every LangChain model call in the program uses it:

  set_llm_cache(SavedAnswers(Path("data/llm_cache.db")))
"""
import sqlite3
import warnings
from collections.abc import Sequence
from pathlib import Path
from threading import Lock

from langchain_core._api import LangChainBetaWarning
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads
from langchain_core.outputs import ChatGeneration

# LangChain warns on every run that loading saved answers is a beta feature
warnings.filterwarnings("ignore", category=LangChainBetaWarning)


class SavedAnswers(BaseCache):
    """Keeps Gemini's answers in a SQLite file, so the same question is asked once.

    LangChain calls lookup before each request and update after it. llm_string holds
    the model, settings and answer schema, so changing any of them asks again.
    """

    def __init__(self, file: Path) -> None:
        """Remember the file, creating it on first use."""
        self.file: Path = file
        # Parallel judge_criteria threads share this cache; serialize SQLite access
        # so concurrent lookups and writes cannot raise "database is locked"
        self.lock: Lock = Lock()
        self.run_sql(
            "CREATE TABLE IF NOT EXISTS answers "
            "(prompt TEXT, llm_string TEXT, answer TEXT, PRIMARY KEY (prompt, llm_string))"
        )

    def run_sql(self, sql: str, values: Sequence[str] = ()) -> list[tuple[str]]:
        """Run one statement, save any change straight away, and return the rows."""
        # LangChain calls this class from several threads, and SQLite connections
        # cannot be shared between threads, so open one each time under the lock
        with self.lock:
            database = sqlite3.connect(self.file, timeout=30.0)
            try:
                rows = database.execute(sql, values).fetchall()
                database.commit()
                return rows
            finally:
                database.close()

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """Return the saved answer, or None if this question is new."""
        rows = self.run_sql(
            "SELECT answer FROM answers WHERE prompt = ? AND llm_string = ?", (prompt, llm_string)
        )
        if not rows:
            return None
        saved_answer = rows[0][0]
        return [loads(saved_answer, allowed_objects="core")]

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """Save an answer, unless it was cut off or blocked."""
        generation = return_val[0]
        assert isinstance(generation, ChatGeneration)
        if generation.message.response_metadata.get("finish_reason") != "STOP":
            return
        self.run_sql(
            "INSERT OR REPLACE INTO answers VALUES (?, ?, ?)",
            (prompt, llm_string, dumps(generation)),
        )

    def clear(self, **kwargs: object) -> None:
        """Delete every saved answer."""
        self.run_sql("DELETE FROM answers")
