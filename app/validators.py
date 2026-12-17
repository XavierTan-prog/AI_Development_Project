"""Checks that AI-generated quiz data is safe and well-formed before the game uses it."""
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from app.config import LEVELS, MAX_TOPIC_LENGTH
from app.errors import QuizValidationError

# Options that make a multiple-choice question ambiguous or lazy.
BANNED_OPTIONS = {
    "all of the above",
    "none of the above",
    "both a and b",
    "all of these",
    "none of these",
}

# Letters, digits, spaces and a few harmless symbols (so "C++" or "World War II" still work).
TOPIC_PATTERN = re.compile(r"^[\w\s\-'&+#.,()]+$")


# Symbols that change what an answer means, so they must survive normalising:
# "-1" isn't "1", "4/5" isn't "-4/5", "p>1" isn't "p≥1", "x^2" isn't "x2".
_MEANINGFUL_SYMBOLS = "+-*/^=<>≤≥≠≈%.,()√∞°"
_DROP = re.compile(rf"[^\w\s{re.escape(_MEANINGFUL_SYMBOLS)}]")  # anything else, e.g. ! ? ' " :
# An operator with a space on both sides, as in "x + 1". A sign with a space on one side
# only, as in "Is -4/5", is left alone, so it doesn't get glued to the word before it.
_SPACED_OPERATOR = re.compile(r"\s+([+\-*/^=<>≤≥≠≈])\s+")


def _normalise(text: str) -> str:
    """Reduce text to a plain, comparable form, keeping anything that changes its meaning.

    Lower-cases the text, drops punctuation that doesn't change the meaning
    ("Oxygen!" and "  oxygen" count as the same thing) and removes the spaces
    around an operator spaced on both sides ("x + 1" and "x+1" count as the same). Minus signs,
    fractions, comparisons and other maths symbols are kept, so "-1" and "1",
    or "p>1" and "p≥1", stay different. A full stop or comma at the very end
    is dropped ("Oxygen." is "oxygen"). Used by the duplicate-option,
    banned-option, give-away and duplicate-question checks.

    Args:
        text: Any string, e.g. a question or an option.

    Returns:
        The normalised string.
    """
    text = text.lower().replace("\u2212", "-")  # the typographic minus sign "−" is just "-"
    text = _DROP.sub(" ", text).replace("_", " ")
    text = _SPACED_OPERATOR.sub(r"\1", text)
    return " ".join(text.split()).rstrip(".,").strip()


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=10, max_length=300)
    options: list[str] = Field(min_length=4, max_length=4)
    answer_index: int = Field(ge=0, le=3)
    explanation: str = Field(min_length=5, max_length=500)

    @field_validator("options")
    @classmethod
    def check_options(cls, options: list[str]) -> list[str]:
        """Check the four answer options of one question.

        Pydantic runs this automatically after confirming there are exactly
        four options. It rejects empty options, options that are the same
        apart from case or punctuation, and lazy options such as
        "None of the above".

        Args:
            options: The question's four answer options.

        Returns:
            The options unchanged, if they pass.

        Raises:
            ValueError: If any check fails (Pydantic turns this into a ValidationError).
        """
        if any(not opt for opt in options):
            raise ValueError("every option must contain text")
        if len({_normalise(opt) for opt in options}) != len(options):
            raise ValueError("options must all be different")
        for opt in options:
            if _normalise(opt) in BANNED_OPTIONS:
                raise ValueError(f'option "{opt}" is not allowed')
        return options

    @model_validator(mode="after")
    def answer_not_given_away(self) -> "Question":
        """Make sure the question text doesn't contain its own correct answer.

        Pydantic runs this automatically once every field of the question is
        valid. Very short answers (under 4 characters, such as "4" or "Yes")
        are skipped, because they appear inside ordinary words too often.

        Returns:
            The question unchanged, if it passes.

        Raises:
            ValueError: If the correct option appears as a whole word or
                phrase in the question.
        """
        answer = _normalise(self.options[self.answer_index])
        # Only check answers long enough to be meaningful (skips "4", "Yes", etc.)
        # (?<!\w) and (?!\w) mean "not inside a longer word or number", and unlike \b
        # they also work for answers that start or end with a symbol, e.g. "-4/5".
        if len(answer) >= 4 and re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", _normalise(self.question)):
            raise ValueError("the question text gives away the correct answer")
        return self


class Quiz(BaseModel):
    """A complete quiz, ready for the game.

    Attributes:
        topic: What the quiz is about.
        level: "easy", "medium" or "hard".
        questions: The validated questions.
        source: "ai" if the model wrote it, "fallback" if it came from the
            pre-written question bank.
        fallback_reason: Why the fallback was used (None for AI quizzes).
            Useful for logs; the player only needs a short notice.
        model: The AI model that wrote the quiz (None for fallback quizzes).
    """

    topic: str
    level: str
    questions: list[Question]
    source: Literal["ai", "fallback"] = "ai"
    fallback_reason: str | None = None
    model: str | None = None


def clean_topic(topic: str) -> str:
    """Tidy a topic typed by the player and reject anything unsafe.

    Trims the ends, collapses repeated spaces, then checks the length limit
    from config.py and the allowed characters. Keeping topics short and plain
    makes it hard for a player to slip instructions into the AI prompt.

    Args:
        topic: The raw topic the player entered.

    Returns:
        The cleaned topic, e.g. "  C++   basics " becomes "C++ basics".

    Raises:
        ValueError: If the topic is empty, too long or contains disallowed
            characters. The message is safe to show the player.
    """
    topic = " ".join(str(topic).split())  # trim and collapse spaces
    if not topic:
        raise ValueError("Please enter a topic.")
    if len(topic) > MAX_TOPIC_LENGTH:
        raise ValueError(f"Topic must be {MAX_TOPIC_LENGTH} characters or fewer.")
    if not TOPIC_PATTERN.match(topic):
        raise ValueError("Topic can only contain letters, numbers, spaces and - ' & + # . , ( )")
    return topic


def _describe_errors(err: ValidationError) -> str:
    """Turn Pydantic's error list into one short, readable message.

    Each problem becomes "location: reason", e.g.
    "questions.2.options: options must all be different", joined with "; ".
    The message is short enough to send back to the AI when retrying.

    Args:
        err: The ValidationError Pydantic raised.

    Returns:
        A single string describing every problem found.
    """
    lines = []
    for e in err.errors():
        where = ".".join(str(part) for part in e["loc"])
        message = e["msg"].removeprefix("Value error, ")  # drop Pydantic's label
        lines.append(f"{where}: {message}")
    return "; ".join(lines)


def validate_quiz(data: dict, topic: str, level: str) -> Quiz:
    """Check the AI's parsed JSON and turn it into a Quiz object.

    Runs the checks in order:
      1. The data is an object with a "questions" list.
      2. There are at least as many questions as the level needs
         (extras are dropped).
      3. Every question passes the Question model's rules.
      4. No question repeats an earlier one.

    Args:
        data: The JSON from the AI, already parsed into a dict.
        topic: The cleaned topic the quiz is about.
        level: The difficulty key from config.LEVELS ("easy", "medium", "hard").

    Returns:
        A validated Quiz, ready for the game to use.

    Raises:
        QuizValidationError: If any check fails, with a message saying which
            question and why.
    """
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise QuizValidationError('Response must be a JSON object with a "questions" list.')

    expected = LEVELS[level]["num_questions"]
    questions = data["questions"]
    if len(questions) < expected:
        raise QuizValidationError(f"Expected {expected} questions but got {len(questions)}.")
    questions = questions[:expected]  # extra questions are harmless; keep the first N

    try:
        quiz = Quiz(topic=topic, level=level, questions=questions)
    except ValidationError as err:
        raise QuizValidationError(_describe_errors(err)) from err

    seen = set()
    for i, q in enumerate(quiz.questions):
        key = _normalise(q.question)
        if key in seen:
            raise QuizValidationError(f"questions.{i}: duplicate of an earlier question")
        seen.add(key)

    return quiz
