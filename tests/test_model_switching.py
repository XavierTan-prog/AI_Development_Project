"""Tests for switching between AI models (app/model_roster.py and the loop in quiz_generator.py).

Setup used here: main model "main", backups "backup-a" and "backup-b".
FakeGroq replies in order, whichever model was asked; each request records its model.
"""
import groq
import pytest

from app.attempt_log import read_log
from app.config import ATTEMPTS_PER_MODEL, DEFAULT_BACKUP_MODELS, MODEL_REST_SECONDS
from app.model_roster import ModelRoster, model_order, roster
from app.quiz_generator import generate_quiz
from conftest import FakeGroq, connection_error, invalid_json_error, make_question, quiz_json, status_error

GOOD = quiz_json(5)
BAD = quiz_json(5, first=make_question(0, answer_index=9))


def rate_limit(retry_after="20"):
    return status_error(groq.RateLimitError, 429, "rate limited", headers={"retry-after": retry_after})


@pytest.fixture
def three_models(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "main")
    monkeypatch.setenv("GROQ_BACKUP_MODELS", "backup-a, backup-b")


@pytest.fixture
def clock(monkeypatch):
    """A fake clock for the shared roster, so rests can expire instantly."""

    class Clock:
        now = 1000.0

        def __call__(self):
            return self.now

    fake = Clock()
    monkeypatch.setattr(roster, "clock", fake)
    return fake


def quiz(client, waits, **kwargs):
    return generate_quiz("Plants", "easy", client=client, sleep=waits.sleep, **kwargs)


def models_asked(client):
    return [request["model"] for request in client.requests]


# ---- the order of models ----------------------------------------------------


def test_main_model_first_then_backups(three_models):
    assert model_order() == ["main", "backup-a", "backup-b"]


def test_default_backups_when_not_set(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "main")
    monkeypatch.delenv("GROQ_BACKUP_MODELS")
    assert model_order() == ["main", *DEFAULT_BACKUP_MODELS]
    assert DEFAULT_BACKUP_MODELS == ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def test_empty_setting_means_no_backups(monkeypatch):
    monkeypatch.setenv("GROQ_BACKUP_MODELS", "")
    assert model_order() == ["test-model"]


def test_duplicates_and_blanks_are_ignored(monkeypatch):
    monkeypatch.setenv("GROQ_MODEL", "main")
    monkeypatch.setenv("GROQ_BACKUP_MODELS", " main , ,backup-a,backup-a ")
    assert model_order() == ["main", "backup-a"]


def test_no_models_at_all_falls_back(monkeypatch, waits):
    monkeypatch.delenv("GROQ_MODEL")
    result = quiz(FakeGroq(), waits)
    assert result.source == "fallback" and "GROQ_MODEL is missing" in result.fallback_reason


# ---- when the game switches -------------------------------------------------


def test_main_model_writes_the_quiz_when_it_works(three_models, waits):
    client = FakeGroq(GOOD)
    result = quiz(client, waits)
    assert result.source == "ai" and result.model == "main" and models_asked(client) == ["main"]


def test_rate_limit_switches_straight_away(three_models, waits):
    client = FakeGroq(rate_limit(), GOOD)
    result = quiz(client, waits)
    assert result.model == "backup-a" and models_asked(client) == ["main", "backup-a"]
    assert waits == []  # no waiting for the rate-limited model
    assert roster.is_resting("main")


def test_model_problem_switches(three_models, waits):
    client = FakeGroq(status_error(groq.NotFoundError, 404), GOOD)
    assert quiz(client, waits).model == "backup-a"
    assert models_asked(client) == ["main", "backup-a"]


def test_rejected_setting_switches(three_models, waits):
    rejected = status_error(
        groq.BadRequestError, 400, "bad",
        body={"error": {"message": "`reasoning_effort` must be one of `low`, `medium`, or `high`"}},
    )
    client = FakeGroq(rejected, GOOD)
    assert quiz(client, waits).model == "backup-a"
    assert "reasoning_effort" in read_log()[0]["error"]  # the short reason, not the whole response


def test_two_invalid_quizzes_switch_with_a_fresh_prompt(three_models, waits):
    client = FakeGroq(*[BAD] * ATTEMPTS_PER_MODEL, GOOD)
    result = quiz(client, waits)
    assert result.model == "backup-a"
    assert models_asked(client) == ["main"] * ATTEMPTS_PER_MODEL + ["backup-a"]
    assert "previous attempt was rejected" in client.user_prompt(1)  # main's retry gets feedback
    assert "previous attempt was rejected" not in client.user_prompt(ATTEMPTS_PER_MODEL)  # new model starts fresh


def test_invalid_json_twice_switches(three_models, waits):
    client = FakeGroq(*[invalid_json_error()] * ATTEMPTS_PER_MODEL, GOOD)
    assert quiz(client, waits).model == "backup-a"


def test_network_problems_retry_then_switch(three_models, waits):
    client = FakeGroq(*[connection_error()] * ATTEMPTS_PER_MODEL, GOOD)
    assert quiz(client, waits).model == "backup-a"
    assert len(waits) == ATTEMPTS_PER_MODEL - 1  # waited between main's tries, not before switching


def test_bad_api_key_does_not_switch(three_models, waits):
    client = FakeGroq(status_error(groq.AuthenticationError, 401), GOOD)
    result = quiz(client, waits)
    assert result.source == "fallback" and models_asked(client) == ["main"]  # same key for every model


def test_every_model_failing_falls_back(three_models, waits):
    client = FakeGroq(rate_limit(), status_error(groq.NotFoundError, 404), *[BAD] * ATTEMPTS_PER_MODEL)
    result = quiz(client, waits)
    assert result.source == "fallback"
    assert models_asked(client) == ["main", "backup-a"] + ["backup-b"] * ATTEMPTS_PER_MODEL
    for model in ("main:", "backup-a:", "backup-b:"):
        assert model in result.fallback_reason  # what went wrong with each


def test_attempt_numbers_count_across_models(three_models, waits):
    quiz(FakeGroq(rate_limit(), BAD, GOOD), waits)
    attempts = [r for r in read_log() if r["type"] == "attempt"]
    assert [(a["attempt"], a["model"], a["outcome"]) for a in attempts] == [
        (1, "main", "rate_limited"), (2, "backup-a", "validation_error"), (3, "backup-a", "ok"),
    ]
    assert read_log()[-1]["model"] == "backup-a"  # the result records who wrote the quiz


# ---- resting after a rate limit ---------------------------------------------


def test_resting_model_is_skipped_by_the_next_quiz(three_models, waits, clock):
    quiz(FakeGroq(rate_limit("20"), GOOD), waits)
    client = FakeGroq(GOOD)
    assert quiz(client, waits).model == "backup-a" and models_asked(client) == ["backup-a"]


def test_main_model_is_used_again_after_its_rest(three_models, waits, clock):
    quiz(FakeGroq(rate_limit("20"), GOOD), waits)
    clock.now += 21
    client = FakeGroq(GOOD)
    assert quiz(client, waits).model == "main"


def test_rest_without_a_wait_time_uses_the_default(three_models, waits, clock):
    quiz(FakeGroq(status_error(groq.RateLimitError, 429, "no wait time given"), GOOD), waits)
    clock.now += MODEL_REST_SECONDS - 1
    assert roster.is_resting("main")
    clock.now += 2
    assert not roster.is_resting("main")


def test_all_models_resting_falls_back_without_asking(three_models, waits, clock):
    for model in ("main", "backup-a", "backup-b"):
        roster.rest(model, 30)
    client = FakeGroq()
    result = quiz(client, waits)
    assert result.source == "fallback" and client.calls == 0
    assert "resting" in result.fallback_reason


def test_roster_on_its_own():
    times = iter([0.0, 5.0, 11.0])
    r = ModelRoster(clock=lambda: next(times))
    r.rest("m", 10)                # rests until 10
    assert r.is_resting("m")       # at 5
    assert not r.is_resting("m")   # at 11
