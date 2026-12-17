"""Tests for app/game_state.py: scoring, moving through a game, and the game store."""
import pytest

from app.config import TIMER_GRACE_SECONDS
from app.game_state import NO_ANSWER, Game, GameStore, format_duration, needed_to_pass
from conftest import make_quiz


class Clock:
    """A fake clock the tests can move forward."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def new_game(level="easy", clock=None) -> Game:
    return Game(id="g1", quiz=make_quiz(level), requested_topic="Volcanoes", clock=clock or Clock())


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


@pytest.mark.parametrize("choice", [-2, 4, 99])  # -1 is NO_ANSWER, which is allowed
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


# ---- the timer -----------------------------------------------------------


@pytest.mark.parametrize("level, seconds", [("easy", 30), ("medium", 25), ("hard", 20)])
def test_time_limit_per_level(level, seconds):
    assert new_game(level).time_limit == seconds


def test_seconds_left_counts_down():
    clock = Clock()
    game = new_game(clock=clock)
    assert game.seconds_left == 30
    clock.now += 12
    assert game.seconds_left == 18
    clock.now += 100
    assert game.seconds_left == 0


def test_answer_in_time_counts():
    clock = Clock()
    game = new_game(clock=clock)
    clock.now += 29
    game.answer(0, 0)
    assert game.answers == [0] and game.score == 1


def test_answer_within_grace_still_counts():
    clock = Clock()
    game = new_game(clock=clock)
    clock.now += 30 + TIMER_GRACE_SECONDS - 0.5  # slow connection
    game.answer(0, 0)
    assert game.answers == [0]


def test_late_answer_counts_as_no_answer():
    clock = Clock()
    game = new_game(clock=clock)
    clock.now += 30 + TIMER_GRACE_SECONDS + 1
    assert game.answer(0, 0)  # the right answer, but too late
    assert game.answers == [NO_ANSWER] and game.score == 0 and game.timed_out


def test_browser_timer_can_send_no_answer():
    game = new_game()
    assert game.answer(0, NO_ANSWER)
    assert game.timed_out and game.score == 0


def test_expire_if_overdue():
    clock = Clock()
    game = new_game(clock=clock)
    assert not game.expire_if_overdue()
    clock.now += 60
    assert game.expire_if_overdue()
    assert game.answers == [NO_ANSWER] and game.is_revealed
    assert not game.expire_if_overdue()  # only once


def test_next_question_gets_a_fresh_timer():
    clock = Clock()
    game = new_game(clock=clock)
    clock.now += 25
    game.answer(0, 0)
    clock.now += 60  # reading the feedback doesn't use up the next question's time
    game.advance(0)
    assert game.seconds_left == 30
    clock.now += 10
    game.answer(1, 0)
    assert game.answers == [0, 0]


def test_time_taken_is_recorded_and_capped():
    clock = Clock()
    game = new_game(clock=clock)
    clock.now += 7
    game.answer(0, 0)
    game.advance(0)
    clock.now += 500  # e.g. left the tab open
    game.expire_if_overdue()
    assert game.times == [7, 30] and game.total_time == 37


def test_review_shows_timeouts():
    clock = Clock()
    game = new_game(clock=clock)
    clock.now += 99
    game.expire_if_overdue()
    item = game.review()[0]
    assert item["timed_out"] and item["chosen"] is None and not item["is_right"]


# ---- streaks and durations -----------------------------------------------


@pytest.mark.parametrize(
    "choices, streak, best",
    [
        ([], 0, 0),
        ([0], 1, 1),
        ([0, 0, 1], 0, 2),
        ([0, 1, 0, 0], 2, 2),
        ([0, 0, 0, 1, 0], 1, 3),
        ([0, 0, NO_ANSWER, 0], 1, 2),
    ],
)
def test_streaks(choices, streak, best):
    game = new_game()
    for i, choice in enumerate(choices):
        game.answer(i, choice)
        game.advance(i)
    assert game.streak == streak and game.best_streak == best


@pytest.mark.parametrize("seconds, text", [(0, "0s"), (45.4, "45s"), (60, "1m 0s"), (102, "1m 42s"), (725, "12m 5s")])
def test_format_duration(seconds, text):
    assert format_duration(seconds) == text
