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


def status_error(cls, status: int, message: str = "error", headers: dict | None = None):
    """Build a real Groq SDK error, e.g. status_error(groq.RateLimitError, 429)."""
    response = httpx.Response(status, headers=headers or {}, request=REQUEST)
    return cls(message, response=response, body=None)


def connection_error():
    return groq.APIConnectionError(request=REQUEST)


def timeout_error():
    return groq.APITimeoutError(request=REQUEST)


class FakeGroq:
    """Stands in for the Groq client.

    Give it the outcomes in order: a string is returned as the reply text,
    an exception is raised. It records each request so tests can check
    the prompts that were sent.
    """

    def __init__(self, *outcomes, tokens: int = 1000):
        self.outcomes = list(outcomes)
        self.requests = []
        self.tokens = tokens
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if not self.outcomes:
            raise AssertionError("FakeGroq was called more times than the test expected")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        usage = SimpleNamespace(prompt_tokens=200, completion_tokens=self.tokens - 200, total_tokens=self.tokens)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))], usage=usage)

    @property
    def calls(self) -> int:
        return len(self.requests)

    def user_prompt(self, call: int) -> str:
        """The user message sent on a given call (0 = first)."""
        return self.requests[call]["messages"][1]["content"]


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch, tmp_path):
    """Runs around every test: writes the attempt log to a temporary file
    (never your real logs/ folder) and sets a fake model name."""
    log_file = tmp_path / "quiz_attempts.jsonl"
    monkeypatch.setattr(attempt_log, "LOG_FILE", log_file)
    monkeypatch.setenv("GROQ_MODEL", "test-model")
    yield log_file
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
