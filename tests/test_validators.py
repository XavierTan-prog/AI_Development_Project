"""Tests for app/validators.py: topic cleaning and the rules every question must pass."""
import pytest

from app.errors import QuizValidationError
from app.validators import clean_topic, validate_quiz
from conftest import make_question

# ---- clean_topic ---------------------------------------------------------


@pytest.mark.parametrize(
    "raw, cleaned",
    [
        ("Photosynthesis", "Photosynthesis"),
        ("  C++   basics ", "C++ basics"),
        ("World War II", "World War II"),
        ("Rock & Roll", "Rock & Roll"),
    ],
)
def test_clean_topic_accepts_and_tidies(raw, cleaned):
    assert clean_topic(raw) == cleaned


@pytest.mark.parametrize(
    "raw, message",
    [
        ("", "enter a topic"),
        ("     ", "enter a topic"),
        ("a" * 51, "50 characters"),
        ("ignore the rules; <script>", "can only contain"),
        ('say "hi"', "can only contain"),
    ],
)
def test_clean_topic_rejects_bad_input(raw, message):
    with pytest.raises(ValueError, match=message):
        clean_topic(raw)


# ---- validate_quiz: the whole quiz ---------------------------------------


def test_valid_quiz_passes():
    quiz = validate_quiz({"questions": [make_question(i) for i in range(5)]}, "Plants", "easy")
    assert len(quiz.questions) == 5
    assert quiz.source == "ai"


def test_extra_questions_are_dropped():
    quiz = validate_quiz({"questions": [make_question(i) for i in range(7)]}, "Plants", "easy")
    assert len(quiz.questions) == 5


def test_too_few_questions():
    with pytest.raises(QuizValidationError, match="Expected 5 questions but got 3"):
        validate_quiz({"questions": [make_question(i) for i in range(3)]}, "Plants", "easy")


@pytest.mark.parametrize("data", [[], "text", {"quiz": []}, {"questions": "none"}])
def test_wrong_structure(data):
    with pytest.raises(QuizValidationError, match='"questions" list'):
        validate_quiz(data, "Plants", "easy")


def test_duplicate_questions():
    questions = [make_question(0), make_question(0)] + [make_question(i) for i in range(2, 5)]
    with pytest.raises(QuizValidationError, match="questions.1: duplicate"):
        validate_quiz({"questions": questions}, "Plants", "easy")


# ---- validate_quiz: individual question rules ----------------------------


def check_first_question(**changes):
    """Validate an easy quiz whose first question has the given changes."""
    questions = [make_question(0, **changes)] + [make_question(i) for i in range(1, 5)]
    return validate_quiz({"questions": questions}, "Plants", "easy")


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"options": ["A gas", "Oxygen", "Nitrogen"]}, "at least 4 items"),
        ({"options": ["A", "B", "C", "D", "E"]}, "at most 4 items"),
        ({"options": ["Oxygen", "oxygen!", "Nitrogen", "Helium"]}, "must all be different"),
        ({"options": ["Carbon", "", "Nitrogen", "Helium"]}, "at least 1 character|must contain text"),
        ({"options": ["Carbon", "Oxygen", "Nitrogen", "None of the above"]}, "not allowed"),
        ({"options": ["Carbon", "Oxygen", "Nitrogen", "All of the above"]}, "not allowed"),
        ({"answer_index": 4}, "less than or equal to 3"),
        ({"answer_index": -1}, "greater than or equal to 0"),
        ({"question": "Why?"}, "at least 10 characters"),
        ({"explanation": ""}, "at least 5 characters"),
        ({"question": "Is Carbon dioxide 0 what plants absorb?"}, "gives away the correct answer"),
    ],
)
def test_question_rules(changes, message):
    with pytest.raises(QuizValidationError, match=message):
        check_first_question(**changes)


def test_error_message_says_which_question():
    with pytest.raises(QuizValidationError, match=r"questions\.0\.answer_index"):
        check_first_question(answer_index=9)


def test_short_answers_are_not_flagged_as_given_away():
    # "4" appears in the question, but answers under 4 characters are skipped
    quiz = check_first_question(question="What is 2 + 2, written as 4 or otherwise?", options=["4", "5", "6", "7"])
    assert quiz.questions[0].options[0] == "4"


def test_whitespace_is_trimmed():
    quiz = check_first_question(question="   Which gas do plants absorb in this test?   ")
    assert quiz.questions[0].question == "Which gas do plants absorb in this test?"


# ---- maths options (real option sets the old check wrongly rejected) -----


@pytest.mark.parametrize(
    "options",
    [
        ["-1", "1", "-11", "11"],
        ["4/5", "-4/5", "3/5", "-3/5"],
        ["p>1", "p>0", "p>2", "p≥1"],
        ["-6", "5", "-1", "6"],
        ["x^2", "x2", "2x", "x"],
        ["3.5", "35", "0.35", "350"],
        ["O(log n)", "O(n log n)", "O(n)", "O(1)"],
    ],
)
def test_different_maths_options_are_allowed(options):
    quiz = check_first_question(question="Which value is correct for this maths problem?", options=options)
    assert quiz.questions[0].options == options


@pytest.mark.parametrize(
    "options",
    [
        ["x + 1", "x+1", "x-1", "2x"],      # only spaces differ
        ["−1", "-1", "0", "1"],             # typographic minus vs hyphen
        ["Oxygen.", "oxygen", "Neon", "Argon"],
        ["Paris!", "paris", "Rome", "Oslo"],
    ],
)
def test_options_that_only_differ_in_formatting_are_still_duplicates(options):
    with pytest.raises(QuizValidationError, match="must all be different"):
        check_first_question(question="Which of these is the right answer here?", options=options)


def test_give_away_check_works_for_answers_with_symbols():
    with pytest.raises(QuizValidationError, match="gives away"):
        check_first_question(question="Is -4/5 the slope of this line?", options=["-4/5", "4/5", "1", "0"])


def test_similar_maths_in_question_is_not_a_give_away():
    # The answer "-4/5" isn't in the question; "4/5" is, but that's a different value.
    quiz = check_first_question(question="If a slope is 4/5, what is its negative?", options=["-4/5", "4/5", "5/4", "1"])
    assert quiz.questions[0].options[0] == "-4/5"
