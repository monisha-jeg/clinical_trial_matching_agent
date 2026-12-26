"""The language model used by the agent's LLM steps: Gemini, through LangChain.

Needs a Gemini API key from https://aistudio.google.com in a .env file in the repo
root: GOOGLE_API_KEY=your-key

  facts = get_model().ask("Extract facts about the patient.", note, PatientFacts)
"""
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel

# Read the API key from .env in the repo root (one level above agent/)
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# Flash-Lite reportedly allows about 500 free requests a day; the larger Flash
# models allow about 20. Your own limits are shown in Google AI Studio.
MODEL_NAME: str = "gemini-3.5-flash-lite"
MAX_OUTPUT_TOKENS: int = 16_000  # includes the model's thinking, not just the answer
REQUEST_TIMEOUT_SECONDS: float = 120
CALLS_PER_SECOND: float = 12 / 60  # the free tier reportedly allows about 15 a minute


class BadAnswerError(ValueError):
    """Gemini replied, but the answer was blocked, cut off or in the wrong shape."""


class GeminiModel:
    """Asks Gemini questions and returns each answer as a Pydantic object."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        """Set up the model. Raises an error if there is no API key."""
        # Waits before a call when needed. Each GeminiModel has its own limiter, so share
        # one per model name by using get_model()
        rate_limiter = InMemoryRateLimiter(requests_per_second=CALLS_PER_SECOND)
        self.chat_model: ChatGoogleGenerativeAI = ChatGoogleGenerativeAI(
            model=model_name,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            timeout=REQUEST_TIMEOUT_SECONDS,
            rate_limiter=rate_limiter,
        )

    def ask[Answer: BaseModel](
        self, instructions: str, content: str, answer_type: type[Answer]
    ) -> Answer:
        """Send one request and return the answer as an answer_type object.

        Raises BadAnswerError if the answer is blocked, cut off, or does not fit
        answer_type. Other errors, such as a used-up quota, are passed on as they are.
        """
        # "json_schema" makes the API itself keep the answer to the schema's shape.
        # include_raw also returns the full reply, which says why the model stopped.
        structured_model = self.chat_model.with_structured_output(
            answer_type, method="json_schema", include_raw=True
        )
        messages = [SystemMessage(instructions), HumanMessage(content)]
        result = structured_model.invoke(messages)
        # LangChain's type hints allow other types, but include_raw always gives a dict
        assert isinstance(result, dict)

        # Check this first: LangChain repairs cut-off JSON, which would hide missing
        # data. "STOP" means the model finished normally. Other values include
        # "MAX_TOKENS" (cut off) and "SAFETY" (blocked).
        finish_reason = result["raw"].response_metadata.get("finish_reason")
        if finish_reason != "STOP":
            raise BadAnswerError(f"Gemini did not finish its answer: {finish_reason}")
        if result["parsing_error"] is not None:
            raise BadAnswerError(str(result["parsing_error"])) from result["parsing_error"]

        answer: Answer = result["parsed"]
        return answer


# One GeminiModel per model name, filled in by get_model
models: dict[str, GeminiModel] = {}
models_lock: Lock = Lock()


def get_model(model_name: str = MODEL_NAME) -> GeminiModel:
    """Return the model, creating it on the first call and reusing it after that."""
    # The lock makes parallel steps take turns here. Without it (or with @cache), each
    # could create its own model, and separate rate limiters would not add up
    with models_lock:
        if model_name not in models:
            models[model_name] = GeminiModel(model_name)
        return models[model_name]
