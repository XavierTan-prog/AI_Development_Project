"""Tests for app/errors.py: sorting Groq's errors and deciding how long to wait."""
import groq
import pytest

from app.config import BACKOFF_BASE, MAX_RETRY_WAIT
from app.errors import (
    QuizGenerationError,
    TemporaryAPIError,
    backoff_delay,
    retry_after_seconds,
    seconds_to_wait,
    translate_groq_error,
)
from app.errors import QuizValidationError, rate_limit_details
from conftest import connection_error, invalid_json_error, rate_limit_error, status_error, timeout_error

# ---- translate_groq_error ------------------------------------------------


@pytest.mark.parametrize(
    "make_error, kind",
    [
        (lambda: status_error(groq.RateLimitError, 429), "rate_limited"),
        (timeout_error, "timeout"),
        (connection_error, "connection_error"),
        (lambda: status_error(groq.InternalServerError, 500), "server_error"),
        (lambda: status_error(groq.InternalServerError, 503), "server_error"),
    ],
)
def test_temporary_errors(make_error, kind):
    result = translate_groq_error(make_error(), "test-model")
    assert isinstance(result, TemporaryAPIError)
    assert result.kind == kind


@pytest.mark.parametrize(
    "make_error, message",
    [
        (lambda: status_error(groq.AuthenticationError, 401), "GROQ_API_KEY"),
        (lambda: status_error(groq.NotFoundError, 404), 'model "test-model"'),
        (lambda: status_error(groq.BadRequestError, 400, "bad input"), "refused the request"),
        (lambda: status_error(groq.PermissionDeniedError, 403), "refused the request"),
    ],
)
def test_permanent_errors(make_error, message):
    result = translate_groq_error(make_error(), "test-model")
    assert isinstance(result, QuizGenerationError)
    assert not isinstance(result, TemporaryAPIError)  # must not be retried
    assert message in str(result)


def test_rate_limit_keeps_the_wait_time():
    err = status_error(groq.RateLimitError, 429, headers={"retry-after": "7"})
    assert translate_groq_error(err, "m").retry_after == 7


# ---- retry_after_seconds -------------------------------------------------


@pytest.mark.parametrize(
    "message, headers, expected",
    [
        ("rate limited", {"retry-after": "3"}, 3.0),
        ("rate limited", {"retry-after": "2.5"}, 2.5),
        ("Please try again in 5.289s. Visit ...", {}, 5.289),
        ("Please try again in 1m30s.", {}, 90.0),
        ("Please try again in 2h3m4.5s.", {}, 7384.5),
        ("rate limited", {"retry-after": "soon"}, None),
        ("rate limited", {}, None),
    ],
)
def test_retry_after_seconds(message, headers, expected):
    err = status_error(groq.RateLimitError, 429, message, headers)
    assert retry_after_seconds(err) == expected


# ---- backoff_delay and seconds_to_wait -----------------------------------


@pytest.mark.parametrize("attempt", [1, 2, 3])
def test_backoff_doubles_each_time(attempt):
    expected = BACKOFF_BASE * 2 ** (attempt - 1)
    for _ in range(20):  # randomness: check it's always in range
        assert expected <= backoff_delay(attempt) <= expected + 0.5


def test_wait_uses_groqs_time_when_given():
    err = TemporaryAPIError("429", "rate_limited", retry_after=4)
    assert seconds_to_wait(err, attempt=1) == 4


def test_wait_falls_back_to_backoff():
    err = TemporaryAPIError("timeout", "timeout")
    assert BACKOFF_BASE <= seconds_to_wait(err, attempt=1) <= BACKOFF_BASE + 0.5


def test_too_long_a_wait_gives_up():
    err = TemporaryAPIError("429", "rate_limited", retry_after=MAX_RETRY_WAIT + 1)
    with pytest.raises(QuizGenerationError, match="daily limit"):
        seconds_to_wait(err, attempt=1)


# ---- invalid JSON from the model (400 json_validate_failed) --------------


@pytest.mark.parametrize("wrapped", [True, False])
def test_invalid_json_becomes_a_validation_error(wrapped):
    result = translate_groq_error(invalid_json_error("half a quiz", wrapped=wrapped), "m")
    assert isinstance(result, QuizValidationError)  # so the game retries with feedback
    assert "not valid JSON" in str(result) and "LaTeX" in str(result)
    assert result.reply == "half a quiz"


def test_other_400s_are_still_permanent():
    body = {"error": {"code": "invalid_value", "message": "bad"}}
    result = translate_groq_error(status_error(groq.BadRequestError, 400, "bad", body=body), "m")
    assert isinstance(result, QuizGenerationError) and not isinstance(result, TemporaryAPIError)


# ---- 429 details -----------------------------------------------------------


@pytest.mark.parametrize(
    "limit_type, name",
    [("TPM", "tokens per minute"), ("RPM", "requests per minute"), ("TPD", "tokens per day"), ("RPD", "requests per day")],
)
def test_rate_limit_details_are_read(limit_type, name):
    err = rate_limit_error(limit_type, limit=8000, used=2051, requested=6982)
    assert rate_limit_details(err) == {
        "limit_type": limit_type, "limit_name": name, "limit": 8000, "used": 2051, "requested": 6982,
    }


def test_rate_limit_without_numbers_has_no_details():
    assert rate_limit_details(status_error(groq.RateLimitError, 429, "slow down")) is None


def test_rate_limit_error_carries_details_and_explains_them():
    result = translate_groq_error(rate_limit_error(used=2051, requested=6982), "m")
    assert result.rate_limit["requested"] == 6982
    assert "tokens per minute (TPM): used 2,051 of 8,000, this request needed 6,982" in str(result)
    assert result.retry_after == 3
