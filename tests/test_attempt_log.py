"""Tests for app/attempt_log.py: what gets recorded when quizzes are generated."""
import groq

from app.attempt_log import read_log
from app.config import LOG_REPLY_CHARS
from app.quiz_generator import generate_quiz
from app.config import LEVELS
from conftest import CutOff, FakeGroq, invalid_json_error, make_question, quiz_json, rate_limit_error, status_error

GOOD = quiz_json(5)
BAD = quiz_json(5, first=make_question(0, answer_index=7))


def run(client, waits, **kwargs):
    return generate_quiz("Plants", "easy", client=client, sleep=waits.sleep, **kwargs)


def test_success_logs_one_attempt_and_a_result(waits):
    run(FakeGroq(GOOD, tokens=1500), waits)
    attempt, result = read_log()
    assert attempt["type"] == "attempt" and attempt["outcome"] == "ok" and attempt["attempt"] == 1
    assert attempt["usage"]["total_tokens"] == 1500
    assert attempt["model"] == "test-model" and attempt["duration_ms"] >= 0
    assert result["type"] == "result" and result["source"] == "ai"
    assert attempt["run_id"] == result["run_id"]


def test_validation_error_saves_the_ai_reply(waits):
    run(FakeGroq(BAD, GOOD), waits)
    failed, ok, result = read_log()
    assert failed["outcome"] == "validation_error"
    assert "answer_index" in failed["error"]
    assert failed["reply"] == BAD and failed["reply_truncated"] is False
    assert ok["outcome"] == "ok" and "reply" not in ok  # replies only kept for failures


def test_long_replies_are_cut(waits):
    long_reply = BAD + " " * (LOG_REPLY_CHARS * 2)
    run(FakeGroq(long_reply, GOOD), waits)
    failed = read_log()[0]
    assert len(failed["reply"]) == LOG_REPLY_CHARS and failed["reply_truncated"] is True


def test_rate_limit_is_logged_and_does_not_wait(waits):
    run(FakeGroq(status_error(groq.RateLimitError, 429, headers={"retry-after": "2"})), waits)
    limited = read_log()[0]
    assert limited["outcome"] == "rate_limited" and limited["wait_seconds"] is None
    assert waits == []  # the model rests instead; the game doesn't wait


def test_fallback_is_logged_with_reason(waits):
    run(FakeGroq(status_error(groq.AuthenticationError, 401)), waits)
    attempt, result = read_log()
    assert attempt["outcome"] == "permanent_error"
    assert result["source"] == "fallback" and "API key" in result["fallback_reason"]


def test_each_quiz_gets_its_own_run_id(waits):
    run(FakeGroq(GOOD), waits)
    run(FakeGroq(GOOD), waits)
    assert len({r["run_id"] for r in read_log()}) == 2


def test_api_key_is_never_logged(waits, monkeypatch, log_file):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
    run(FakeGroq(BAD, GOOD), waits)
    assert "gsk_secret_value" not in log_file.read_text(encoding="utf-8")


def test_unwritable_log_does_not_stop_the_game(waits, monkeypatch, tmp_path):
    from app import attempt_log

    monkeypatch.setattr(attempt_log, "LOG_FILE", tmp_path)  # a folder, so writing fails
    assert run(FakeGroq(GOOD), waits).source == "ai"


def test_invalid_json_logs_what_the_model_wrote(waits):
    run(FakeGroq(invalid_json_error('{"questions": [{"question": "\\\\frac'), GOOD), waits)
    failed = read_log()[0]
    assert failed["outcome"] == "validation_error" and "not valid JSON" in failed["error"]
    assert failed["reply"].startswith('{"questions"')


def test_settings_are_logged(waits):
    run(FakeGroq(GOOD), waits)
    attempt = read_log()[0]
    assert attempt["model"] == "test-model"
    assert attempt["reasoning_effort"] is None  # test-model isn't in config.MODEL_SETTINGS
    assert attempt["max_completion_tokens"] == LEVELS["easy"]["max_completion_tokens"]


def test_reasoning_tokens_are_logged(waits):
    run(FakeGroq(GOOD, tokens=1500, reasoning_tokens=400), waits)
    assert read_log()[0]["usage"]["reasoning_tokens"] == 400


def test_rate_limit_details_are_logged(waits):
    run(FakeGroq(rate_limit_error(used=2051, requested=6982), GOOD), waits)
    limited = read_log()[0]
    assert limited["outcome"] == "rate_limited"
    assert limited["rate_limit"] == {
        "limit_type": "TPM", "limit_name": "tokens per minute", "limit": 8000, "used": 2051, "requested": 6982,
    }


def test_cut_off_reply_is_logged_with_its_tokens(waits):
    run(FakeGroq(CutOff(GOOD[:200]), GOOD, tokens=1400), waits)
    cut = read_log()[0]
    assert cut["outcome"] == "validation_error" and "cut off" in cut["error"]
    assert cut["usage"]["total_tokens"] == 1400 and cut["reply"] == GOOD[:200]
