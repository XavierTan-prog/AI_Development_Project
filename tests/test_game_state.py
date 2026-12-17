"""Tests for app/game_state.py: scoring, moving through a game, and the game store."""
import pytest

from app.game_state import Game, GameStore, needed_to_pass
from conftest import make_quiz


def new_game(level="easy") -> Game:
    return Game(id="g1", quiz=make_quiz(level), requested_topic="Volcanoes")


def play(game: Game, choices: list[int]) -> None:
    """Answer each question with the given choice (0 is always correct) and move on."""
    for i, choice in enumerate(choices):
        assert game.answer(i, choice)
        assert game.advance(i)


# ---- needed_to_pass and scoring ------------------------------------------


@pytest.mark.parametrize("level, needed", [("easy", 3), ("medium", 6), ("hard", 8)])
def test_needed_to_pass(level, needed):
    assert needed_to_pass(level) == needed


@pytest.mark.parametrize(
    "choices, score, won",
    [
        ([0, 0, 0, 0, 0], 5, True),
        ([0, 0, 0, 1, 2], 3, True),   # exactly the pass mark
        ([0, 0, 1, 1, 2], 2, False),  # one short
        ([1, 2, 3, 1, 2], 0, False),
    ],
)
def test_score_and_win(choices, score, won):
    game = new_game()
    play(game, choices)
    assert game.score == score and game.won is won
    assert game.is_finished and game.all_answered


# ---- moving through the questions ----------------------------------------


def test_answer_then_advance():
    game = new_game()
    assert not game.is_revealed
    assert game.answer(0, 2)
    assert game.is_revealed and game.answers == [2]
    assert game.advance(0)
    assert game.current == 1 and not game.is_revealed


def test_cannot_answer_twice():
    game = new_game()
    game.answer(0, 1)
    assert not game.answer(0, 0)
    assert game.answers == [1]


def test_cannot_answer_another_question():
    game = new_game()
    assert not game.answer(1, 0)  # skipping ahead
    play(game, [0])
    assert not game.answer(0, 0)  # going back
    assert game.answers == [0]


@pytest.mark.parametrize("choice", [-1, 4, 99])
def test_invalid_choice_is_ignored(choice):
    game = new_game()
    assert not game.answer(0, choice)
    assert game.answers == []


def test_cannot_advance_without_answering():
    game = new_game()
    assert not game.advance(0)
    assert game.current == 0


def test_cannot_advance_twice_from_one_question():
    game = new_game()
    game.answer(0, 0)
    assert game.advance(0)
    assert not game.advance(0)  # e.g. a double-click on "Next"
    assert game.current == 1


def test_nothing_happens_after_the_end():
    game = new_game()
    play(game, [0] * 5)
    assert not game.answer(5, 0) and not game.advance(5)


def test_review_lists_every_answer():
    game = new_game()
    play(game, [0, 1, 0, 0, 0])
    review = game.review()
    assert len(review) == 5
    assert review[0]["is_right"] and not review[1]["is_right"]
    assert review[1]["chosen"] == "Oxygen" and review[1]["correct"] == "Carbon dioxide 1"


# ---- the store -----------------------------------------------------------


class Clock:
    """A fake clock the tests can move forward."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_create_and_get():
    store = GameStore()
    game = store.create(make_quiz(), "Volcanoes")
    assert store.get(game.id) is game
    assert store.get("unknown") is None and store.get(None) is None


def test_ids_are_unique_and_hard_to_guess():
    store = GameStore()
    ids = {store.create(make_quiz(), "x").id for _ in range(50)}
    assert len(ids) == 50 and all(len(i) >= 20 for i in ids)


def test_games_expire():
    clock = Clock()
    store = GameStore(max_age=60, clock=clock)
    game = store.create(make_quiz(), "Volcanoes")
    clock.now += 59
    assert store.get(game.id) is game
    clock.now += 2
    assert store.get(game.id) is None


def test_expired_games_are_cleared_when_new_ones_start():
    clock = Clock()
    store = GameStore(max_age=60, clock=clock)
    store.create(make_quiz(), "a")
    clock.now += 61
    store.create(make_quiz(), "b")
    assert len(store) == 1


def test_oldest_game_removed_when_full():
    clock = Clock()
    store = GameStore(max_games=2, clock=clock)
    first = store.create(make_quiz(), "a")
    clock.now += 1
    second = store.create(make_quiz(), "b")
    clock.now += 1
    third = store.create(make_quiz(), "c")
    assert store.get(first.id) is None
    assert store.get(second.id) is second and store.get(third.id) is third


def test_delete():
    store = GameStore()
    game = store.create(make_quiz(), "a")
    store.delete(game.id)
    store.delete("not-there")
    assert store.get(game.id) is None
