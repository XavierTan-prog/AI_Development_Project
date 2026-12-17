"""Shared test helpers. pytest loads this file automatically.

No test calls the real Groq API: FakeGroq stands in for the client and returns
replies (or raises errors) from a script you give it.
"""
import json
from types import SimpleNamespace

import groq
import httpx
import pytest

from app import attempt_log, fallback
from app.model_roster import roster

REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def make_question(i: int = 0, **changes) -> dict:
    """A valid question dict, different for each i. Pass fields to change, e.g. answer_index=5."""
    question = {
        "question": f"Which gas do plants absorb in experiment number {i}?",
        "options": [f"Carbon dioxide {i}", "Oxygen", "Nitrogen", "Helium"],
        "answer_index": 0,
        "explanation": "Plants take in carbon dioxide for photosynthesis.",
    }
    question.update(changes)
    return question


def quiz_json(n: int, first: dict | None = None) -> str:
    """A JSON reply with n valid questions, optionally replacing the first one."""
    questions = [make_question(i) for i in range(n)]
    if first is not None:
        questions[0] = first
    return json.dumps({"questions": questions})


def status_error(cls, status: int, message: str = "error", headers: dict | None = None, body=None):
    """Build a real Groq SDK error, e.g. status_error(groq.RateLimitError, 429)."""
    response = httpx.Response(status, headers=headers or {}, request=REQUEST)
    return cls(message, response=response, body=body)


def invalid_json_error(failed_generation: str = '{"questions": [{"question": "\\lim', wrapped: bool = True):
    """The 400 Groq returns when JSON mode is on but the model's reply isn't valid JSON."""
    details = {
        "message": "Failed to generate JSON. Please adjust your prompt.",
        "type": "invalid_request_error",
        "code": "json_validate_failed",
        "failed_generation": failed_generation,
    }
    return status_error(groq.BadRequestError, 400, "Error code: 400", body={"error": details} if wrapped else details)


def connection_error():
    return groq.APIConnectionError(request=REQUEST)


def timeout_error():
    return groq.APITimeoutError(request=REQUEST)


class CutOff(str):
    """A reply that Groq stopped at max_completion_tokens (finish_reason "length").
    Use it in FakeGroq's outcomes like a normal string reply."""


def rate_limit_error(limit_type="TPM", limit=8000, used=2051, requested=6982, retry_after="3"):
    """A 429 with the details Groq puts in its message."""
    names = {"TPM": "tokens per minute", "RPM": "requests per minute", "TPD": "tokens per day", "RPD": "requests per day"}
    message = (
        "Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` in organization "
        f"`org_test` service tier `on_demand` on {names[limit_type]} ({limit_type}): Limit {limit}, Used {used}, "
        f"Requested {requested}. Please try again in {retry_after}s.', 'type': 'tokens', 'code': 'rate_limit_exceeded'}}}}"
    )
    return status_error(groq.RateLimitError, 429, message, headers={"retry-after": retry_after})


class FakeGroq:
    """Stands in for the Groq client.

    Give it the outcomes in order: a string is returned as the reply text
    (a CutOff string as a reply cut off at the length cap), an exception is
    raised. It records each request so tests can check what was sent.
    """

    def __init__(self, *outcomes, tokens: int = 1000, reasoning_tokens: int | None = None):
        self.outcomes = list(outcomes)
        self.requests = []
        self.tokens = tokens
        self.reasoning_tokens = reasoning_tokens
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if not self.outcomes:
            raise AssertionError("FakeGroq was called more times than the test expected")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        usage = SimpleNamespace(
            prompt_tokens=200,
            completion_tokens=self.tokens - 200,
            total_tokens=self.tokens,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=self.reasoning_tokens),
        )
        finish_reason = "length" if isinstance(outcome, CutOff) else "stop"
        choice = SimpleNamespace(message=SimpleNamespace(content=str(outcome)), finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice], usage=usage)

    @property
    def calls(self) -> int:
        return len(self.requests)

    def user_prompt(self, call: int) -> str:
        """The user message sent on a given call (0 = first)."""
        return self.requests[call]["messages"][1]["content"]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Runs around every test: writes the attempt log to a temporary file
    (never your real logs/ folder), sets a fake model name with no backup
    models, and makes sure no model is resting."""
    log_file = tmp_path / "quiz_attempts.jsonl"
    monkeypatch.setattr(attempt_log, "LOG_FILE", log_file)
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    monkeypatch.setenv("GROQ_BACKUP_MODELS", "")  # one model unless a test adds backups
    roster.clear()
    yield log_file
    roster.clear()  # forget models that rested during the test
    fallback.load_fallback_bank.cache_clear()  # in case a test swapped the fallback file


@pytest.fixture
def log_file(isolated_env):
    """The temporary attempt-log file for this test."""
    return isolated_env


class Waits(list):
    """A list of the waits the code asked for. Its sleep() records instead of sleeping."""

    def sleep(self, seconds: float) -> None:
        self.append(seconds)


@pytest.fixture
def waits():
    """A fake sleep, so retry tests run instantly. Pass waits.sleep as
    generate_quiz's sleep, then check the list for the waits it asked for."""
    return Waits()


# ---- helpers for the web pages ----------------------------------------------


def make_quiz(level: str = "easy", topic: str = "Volcanoes", source: str = "ai"):
    """A valid quiz for a level. The correct answer is always option 0
    ("Carbon dioxide <n>"), so tests know which choice is right."""
    from app.config import FALLBACK_GENERAL_TOPIC, LEVELS
    from app.validators import validate_quiz

    count = LEVELS[level]["num_questions"]
    quiz = validate_quiz({"questions": [make_question(i) for i in range(count)]}, topic, level)
    quiz.source = source
    if source == "fallback":
        quiz.topic = FALLBACK_GENERAL_TOPIC
        quiz.fallback_reason = "Groq rate limit reached (429)."
    return quiz


class FakeGenerator:
    """Stands in for generate_quiz() in the web app. Records each call and
    returns make_quiz(); set .source = "fallback" or .error = SomeError() to change that."""

    def __init__(self):
        self.calls = []
        self.source = "ai"
        self.error = None

    def __call__(self, topic, level):
        self.calls.append((topic, level))
        if self.error:
            raise self.error
        return make_quiz(level, topic, self.source)


@pytest.fixture
def fake_generator(monkeypatch):
    """Replaces the web app's quiz generator, so page tests never call Groq."""
    generator = FakeGenerator()
    monkeypatch.setattr("app.routes.generate_quiz", generator)
    return generator


@pytest.fixture
def client(fake_generator):
    """A browser stand-in for the game, with an empty session and no games stored."""
    from app import create_app
    from app.game_state import games

    app = create_app({"TESTING": True, "SECRET_KEY": "test-secret"})
    yield app.test_client()
    games.clear()
