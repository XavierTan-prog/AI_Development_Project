"""The fallback question bank: pre-written questions the game uses when the AI
can't produce a quiz (rate limit, network down, bad output three times in a row).

The questions live in app/data/fallback_questions.json, grouped by topic:
    {"Mathematics": [question, ...], "Science": [...], ..., "General Knowledge": [...]}
Each question has the same shape the AI must produce. In the file the correct
answer is always the first option (answer_index 0) to make it easy to edit;
the options are shuffled before the player sees them.
"""
import json
import random
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError

from app.config import FALLBACK_GENERAL_TOPIC, LEVELS, PRESET_TOPICS
from app.errors import QuizGenerationError
from app.validators import Question, Quiz

FALLBACK_FILE = Path(__file__).parent / "data" / "fallback_questions.json"


def _load_pool(topic: str, items: list) -> list[Question]:
    """Validate one topic's questions from the fallback file.

    The fallback questions go through the same Question rules as the AI's
    questions, so a typo in the JSON file is caught when the game starts
    instead of in front of a player.

    Args:
        topic: The topic name, for error messages.
        items: The raw question dicts for that topic.

    Returns:
        The validated questions.

    Raises:
        QuizGenerationError: If a question breaks a rule, two questions are
            the same, or there are too few questions for the hardest level.
    """
    questions = []
    for i, item in enumerate(items):
        try:
            questions.append(Question.model_validate(item))
        except ValidationError as err:
            problem = err.errors()[0]["msg"].removeprefix("Value error, ")
            raise QuizGenerationError(f'Fallback question "{topic}" #{i + 1} is invalid: {problem}') from err

    texts = [q.question.strip().lower() for q in questions]
    if len(set(texts)) != len(texts):
        raise QuizGenerationError(f'Fallback topic "{topic}" contains the same question twice.')

    needed = max(cfg["num_questions"] for cfg in LEVELS.values())
    if len(questions) < needed:
        raise QuizGenerationError(
            f'Fallback topic "{topic}" has {len(questions)} questions but the hardest level needs {needed}.'
        )
    return questions


@lru_cache(maxsize=1)
def load_fallback_bank() -> dict[str, list[Question]]:
    """Read and check the whole fallback file.

    The result is cached, so the file is only read once while the game runs.
    Every preset topic and the general topic must have a pool.

    Returns:
        A dict mapping each topic name to its validated questions.

    Raises:
        QuizGenerationError: If the file is missing, isn't valid JSON, is
            missing a required topic, or contains an invalid question.
    """
    try:
        raw = json.loads(FALLBACK_FILE.read_text(encoding="utf-8"))
    except FileNotFoundError as err:
        raise QuizGenerationError(f"Fallback question file not found: {FALLBACK_FILE}") from err
    except json.JSONDecodeError as err:
        raise QuizGenerationError(f"Fallback question file isn't valid JSON (line {err.lineno}): {err.msg}") from err

    missing = [t for t in [*PRESET_TOPICS, FALLBACK_GENERAL_TOPIC] if t not in raw]
    if missing:
        raise QuizGenerationError(f"Fallback question file has no questions for: {', '.join(missing)}")

    return {topic: _load_pool(topic, items) for topic, items in raw.items()}


def fallback_quiz(topic: str, level: str, rng: random.Random | None = None) -> Quiz:
    """Build a quiz from the fallback bank.

    Uses the pool whose name matches the topic (ignoring capitals), or the
    general pool for any other topic. The quiz's topic is set to the pool
    actually used, so the game can tell the player honestly what they got.
    Questions are copied, so shuffling them later can't change the bank.

    Args:
        topic: The cleaned topic the player chose.
        level: The difficulty key from config.LEVELS; decides how many
            questions are picked.
        rng: Optional random generator; pass a seeded one in tests to get
            the same questions every time.

    Returns:
        A Quiz with source "fallback". Its options are not shuffled yet.

    Raises:
        QuizGenerationError: If the fallback file itself is broken.
    """
    rng = rng or random.Random()
    bank = load_fallback_bank()
    pool_name = next((name for name in bank if name.lower() == topic.lower()), FALLBACK_GENERAL_TOPIC)
    picked = rng.sample(bank[pool_name], LEVELS[level]["num_questions"])
    return Quiz(
        topic=pool_name,
        level=level,
        questions=[q.model_copy(deep=True) for q in picked],
        source="fallback",
    )
