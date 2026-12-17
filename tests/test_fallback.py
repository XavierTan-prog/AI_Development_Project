"""Tests for app/fallback.py and the real fallback question file."""
import json
import random

import pytest

from app import fallback
from app.config import FALLBACK_GENERAL_TOPIC, LEVELS, PRESET_TOPICS
from app.errors import QuizGenerationError
from app.fallback import fallback_quiz, load_fallback_bank
from app.quiz_generator import shuffle_options

# ---- the real question file ----------------------------------------------


def test_real_file_loads_and_every_topic_has_enough_questions():
    bank = load_fallback_bank()
    hardest = max(cfg["num_questions"] for cfg in LEVELS.values())
    for topic in [*PRESET_TOPICS, FALLBACK_GENERAL_TOPIC]:
        assert len(bank[topic]) >= hardest, topic


# ---- fallback_quiz -------------------------------------------------------


@pytest.mark.parametrize(
    "topic, pool",
    [
        ("Science", "Science"),
        ("science", "Science"),
        ("HISTORY", "History"),
        ("Photosynthesis", FALLBACK_GENERAL_TOPIC),
        ("C++ basics", FALLBACK_GENERAL_TOPIC),
    ],
)
def test_topic_picks_the_right_pool(topic, pool):
    assert fallback_quiz(topic, "easy").topic == pool


@pytest.mark.parametrize("level", list(LEVELS))
def test_right_number_of_questions(level):
    quiz = fallback_quiz("Science", level)
    assert len(quiz.questions) == LEVELS[level]["num_questions"]
    assert quiz.source == "fallback"


def test_no_repeated_questions_in_a_quiz():
    quiz = fallback_quiz("Geography", "hard")
    texts = [q.question for q in quiz.questions]
    assert len(set(texts)) == len(texts)


def test_seeded_random_gives_the_same_quiz():
    a = fallback_quiz("History", "medium", rng=random.Random(42))
    b = fallback_quiz("History", "medium", rng=random.Random(42))
    assert [q.question for q in a.questions] == [q.question for q in b.questions]


def test_shuffling_a_fallback_quiz_does_not_change_the_bank():
    before = [(q.options[:], q.answer_index) for q in load_fallback_bank()["Science"]]
    for _ in range(10):
        shuffle_options(fallback_quiz("Science", "hard"))
    after = [(q.options[:], q.answer_index) for q in load_fallback_bank()["Science"]]
    assert before == after


# ---- broken fallback files -----------------------------------------------


@pytest.fixture
def real_bank_json():
    """A copy of the real file's contents, to break in different ways."""
    return json.loads(fallback.FALLBACK_FILE.read_text(encoding="utf-8"))


def use_file(monkeypatch, tmp_path, content: str):
    """Point the fallback module at a temporary file with this content."""
    path = tmp_path / "fallback.json"
    path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(fallback, "FALLBACK_FILE", path)
    load_fallback_bank.cache_clear()


def test_missing_file(monkeypatch, tmp_path):
    monkeypatch.setattr(fallback, "FALLBACK_FILE", tmp_path / "nope.json")
    load_fallback_bank.cache_clear()
    with pytest.raises(QuizGenerationError, match="not found"):
        load_fallback_bank()


def test_invalid_json(monkeypatch, tmp_path):
    use_file(monkeypatch, tmp_path, "{oops")
    with pytest.raises(QuizGenerationError, match="isn't valid JSON"):
        load_fallback_bank()


def test_missing_topic(monkeypatch, tmp_path, real_bank_json):
    del real_bank_json["History"]
    use_file(monkeypatch, tmp_path, json.dumps(real_bank_json))
    with pytest.raises(QuizGenerationError, match="no questions for: History"):
        load_fallback_bank()


def test_invalid_question(monkeypatch, tmp_path, real_bank_json):
    real_bank_json["Science"][2]["options"][1] = real_bank_json["Science"][2]["options"][0]
    use_file(monkeypatch, tmp_path, json.dumps(real_bank_json))
    with pytest.raises(QuizGenerationError, match='"Science" #3 is invalid: options must all be different'):
        load_fallback_bank()


def test_duplicate_question(monkeypatch, tmp_path, real_bank_json):
    real_bank_json["Mathematics"].append(real_bank_json["Mathematics"][0])
    use_file(monkeypatch, tmp_path, json.dumps(real_bank_json))
    with pytest.raises(QuizGenerationError, match="same question twice"):
        load_fallback_bank()


def test_too_few_questions(monkeypatch, tmp_path, real_bank_json):
    real_bank_json["Programming"] = real_bank_json["Programming"][:7]
    use_file(monkeypatch, tmp_path, json.dumps(real_bank_json))
    with pytest.raises(QuizGenerationError, match="has 7 questions but the hardest level needs 10"):
        load_fallback_bank()
