"""Tests for app/quiz_generator.py: the prompt, parsing, the retry loop and the fallback."""
import random

import groq
import pytest

from app.config import MAX_ATTEMPTS
from app.errors import QuizGenerationError, QuizValidationError
from app.quiz_generator import (
    MAX_FEEDBACK_LENGTH,
    build_messages,
    generate_quiz,
    get_client,
    parse_response,
    shuffle_options,
)
from app.validators import validate_quiz
from app.config import LEVELS
from app.quiz_generator import SYSTEM_PROMPT
from conftest import (
    CutOff,
    FakeGroq,
    connection_error,
    invalid_json_error,
    make_question,
    quiz_json,
    status_error,
    timeout_error,
)

GOOD = quiz_json(5)  # a valid easy quiz
BAD = quiz_json(5, first=make_question(0, options=["Oxygen", "oxygen", "N2", "He"]))  # fails validation


def easy_quiz(client, waits, **kwargs):
    """Generate an easy quiz about Plants with a fake client and no real waiting."""
    return generate_quiz("Plants", "easy", client=client, sleep=waits.sleep, **kwargs)


# ---- build_messages, parse_response, shuffle_options ---------------------


def test_prompt_contains_topic_level_and_count():
    system, user = build_messages("Volcanoes", "hard")
    assert system["role"] == "system" and "JSON" in system["content"]
    assert "Topic: Volcanoes" in user["content"]
    assert "Difficulty: hard" in user["content"]
    assert "Number of questions: 10" in user["content"]
    assert "rejected" not in user["content"]


def test_retry_prompt_includes_feedback_but_not_too_much():
    _, user = build_messages("Volcanoes", "easy", feedback="x" * (MAX_FEEDBACK_LENGTH + 100))
    assert "previous attempt was rejected" in user["content"]
    assert "x" * MAX_FEEDBACK_LENGTH in user["content"]
    assert "x" * (MAX_FEEDBACK_LENGTH + 1) not in user["content"]


@pytest.mark.parametrize(
    "reply",
    [
        '{"questions": []}',
        '<think>Let me plan the quiz...</think>\n{"questions": []}',
        '```json\n{"questions": []}\n```',
    ],
)
def test_parse_response_ignores_text_around_the_json(reply):
    assert parse_response(reply) == {"questions": []}


@pytest.mark.parametrize("reply, message", [("no json here", "did not contain"), ('{"questions": [}', "not valid JSON")])
def test_parse_response_rejects_bad_replies(reply, message):
    with pytest.raises(QuizValidationError, match=message):
        parse_response(reply)


def test_shuffle_keeps_the_correct_answer():
    quiz = validate_quiz({"questions": [make_question(i) for i in range(10)]}, "Plants", "hard")
    shuffle_options(quiz, random.Random(1))
    for i, q in enumerate(quiz.questions):
        assert q.options[q.answer_index] == f"Carbon dioxide {i}"
    assert len({q.answer_index for q in quiz.questions}) > 1  # not all in the same slot


def test_client_has_sdk_retries_turned_off(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert get_client().max_retries == 0


# ---- the retry loop ------------------------------------------------------


def test_good_quiz_first_time(waits):
    client = FakeGroq(GOOD)
    quiz = easy_quiz(client, waits)
    assert quiz.source == "ai" and len(quiz.questions) == 5
    assert client.calls == 1 and waits == []


def test_bad_quiz_is_retried_with_feedback(waits):
    client = FakeGroq(BAD, GOOD)
    assert easy_quiz(client, waits).source == "ai"
    assert client.calls == 2 and waits == []  # validation retries don't wait
    assert "options must all be different" in client.user_prompt(1)


def test_rate_limit_waits_for_retry_after(waits):
    client = FakeGroq(status_error(groq.RateLimitError, 429, headers={"retry-after": "3"}), GOOD)
    assert easy_quiz(client, waits).source == "ai"
    assert waits == [3.0]


def test_rate_limit_reads_wait_from_message(waits):
    client = FakeGroq(status_error(groq.RateLimitError, 429, "Please try again in 5.5s."), GOOD)
    easy_quiz(client, waits)
    assert waits == [5.5]


def test_network_problems_use_backoff(waits):
    client = FakeGroq(connection_error(), timeout_error(), GOOD)
    assert easy_quiz(client, waits).source == "ai"
    assert len(waits) == 2 and waits[1] > waits[0]


def test_mixed_failures_then_success(waits):
    client = FakeGroq(BAD, status_error(groq.InternalServerError, 500), GOOD)
    assert easy_quiz(client, waits).source == "ai"
    assert client.calls == 3


# ---- the fallback --------------------------------------------------------


@pytest.mark.parametrize(
    "outcomes, calls",
    [
        ([BAD] * MAX_ATTEMPTS, MAX_ATTEMPTS),
        ([connection_error()] * MAX_ATTEMPTS, MAX_ATTEMPTS),
        ([status_error(groq.AuthenticationError, 401)], 1),
        ([status_error(groq.NotFoundError, 404)], 1),
        ([status_error(groq.RateLimitError, 429, "try again in 2h0m0s")], 1),
    ],
    ids=["bad x3", "network x3", "bad key", "unknown model", "daily limit"],
)
def test_failures_fall_back_to_the_question_bank(outcomes, calls, waits):
    client = FakeGroq(*outcomes)
    quiz = easy_quiz(client, waits)
    assert quiz.source == "fallback"
    assert quiz.fallback_reason
    assert len(quiz.questions) == 5
    assert client.calls == calls  # permanent errors aren't retried


def test_no_fallback_raises_the_error(waits):
    with pytest.raises(QuizGenerationError, match=f"Gave up after {MAX_ATTEMPTS} attempts"):
        easy_quiz(FakeGroq(*[BAD] * MAX_ATTEMPTS), waits, use_fallback=False)


def test_missing_api_key_falls_back(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    quiz = generate_quiz("Science", "easy")
    assert quiz.source == "fallback" and "GROQ_API_KEY" in quiz.fallback_reason


# ---- player input is checked before any API call -------------------------


@pytest.mark.parametrize("topic, level", [("", "easy"), ("<script>", "easy"), ("Plants", "expert")])
def test_bad_input_is_rejected_without_calling_the_ai(topic, level, waits):
    client = FakeGroq()
    with pytest.raises(ValueError):
        generate_quiz(topic, level, client=client, sleep=waits.sleep)
    assert client.calls == 0


# ---- invalid JSON from the model (the 400 seen in real use) --------------


def test_invalid_json_is_retried_with_feedback(waits):
    client = FakeGroq(invalid_json_error(), GOOD)
    quiz = easy_quiz(client, waits)
    assert quiz.source == "ai" and client.calls == 2 and waits == []
    assert "not valid JSON" in client.user_prompt(1) and "LaTeX" in client.user_prompt(1)


def test_invalid_json_three_times_falls_back(waits):
    quiz = easy_quiz(FakeGroq(*[invalid_json_error()] * MAX_ATTEMPTS), waits)
    assert quiz.source == "fallback" and "not valid JSON" in quiz.fallback_reason


def test_prompt_asks_for_plain_text_maths_and_short_explanations():
    assert "Do not use LaTeX" in SYSTEM_PROMPT
    assert "Do not show your working" in SYSTEM_PROMPT


# ---- token settings sent to Groq -----------------------------------------


@pytest.mark.parametrize("level", list(LEVELS))
def test_reply_cap_for_each_level_is_sent(level, waits):
    client = FakeGroq(quiz_json(LEVELS[level]["num_questions"]))
    generate_quiz("Plants", level, client=client, sleep=waits.sleep)
    assert client.requests[0]["max_completion_tokens"] == LEVELS[level]["max_completion_tokens"]


def test_reasoning_none_sends_no_format(monkeypatch, waits):
    monkeypatch.setattr("app.quiz_generator.REASONING_EFFORT", "none")
    client = FakeGroq(GOOD)
    easy_quiz(client, waits)
    assert client.requests[0]["reasoning_effort"] == "none"
    assert "reasoning_format" not in client.requests[0]


def test_reasoning_on_hides_the_reasoning(monkeypatch, waits):
    monkeypatch.setattr("app.quiz_generator.REASONING_EFFORT", "low")
    client = FakeGroq(GOOD)
    easy_quiz(client, waits)
    assert client.requests[0]["reasoning_effort"] == "low"
    assert client.requests[0]["reasoning_format"] == "hidden"  # Groq requires this in JSON mode


def test_reasoning_left_to_groq(monkeypatch, waits):
    monkeypatch.setattr("app.quiz_generator.REASONING_EFFORT", None)
    client = FakeGroq(GOOD)
    easy_quiz(client, waits)
    assert "reasoning_effort" not in client.requests[0] and "reasoning_format" not in client.requests[0]


def test_cut_off_reply_is_retried_asking_for_less(waits):
    client = FakeGroq(CutOff(GOOD[:300]), GOOD)
    quiz = easy_quiz(client, waits)
    assert quiz.source == "ai" and client.calls == 2
    assert "too long and was cut off" in client.user_prompt(1)


def test_cut_off_even_if_the_text_happens_to_parse(waits):
    client = FakeGroq(CutOff(GOOD), GOOD)  # finish_reason "length" alone is enough
    easy_quiz(client, waits)
    assert client.calls == 2
