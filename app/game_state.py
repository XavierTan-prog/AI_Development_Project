"""Games in progress: each player's quiz, their answers and where they are in it.

Games are kept on the server, never in the browser, so the correct answers
can't be read from the page or the cookie. The browser only holds a random
game ID in its session cookie.

They're stored in memory, which keeps things simple but means:
  - games are lost when the server restarts, and
  - the server must run as a single process (one gunicorn worker), because
    each process would have its own separate memory.
Swapping in a database later would only change the GameStore class.
"""
import math
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from app.config import GAME_MAX_AGE_SECONDS, LEVELS, MAX_GAMES, TIMER_GRACE_SECONDS
from app.validators import Question, Quiz

# Recorded as the answer when the player runs out of time.
NO_ANSWER = -1


def format_duration(seconds: float) -> str:
    """Write a number of seconds the way a person would, e.g. "45s" or "1m 42s"."""
    seconds = round(seconds)
    minutes, seconds = divmod(seconds, 60)
    return f"{minutes}m {seconds}s" if minutes else f"{seconds}s"


def needed_to_pass(level: str) -> int:
    """How many questions the player must get right to win at this level.

    The pass mark from config.py is rounded up, e.g. 70% of 8 questions
    needs 6 correct. (Rounding first avoids float errors such as
    5 × 0.6 = 3.0000000000000004 rounding up to 4.)

    Args:
        level: The difficulty key from config.LEVELS.

    Returns:
        The number of correct answers needed.
    """
    cfg = LEVELS[level]
    return math.ceil(round(cfg["num_questions"] * cfg["pass_mark"], 6))


@dataclass
class Game:
    """One player's round of the quiz.

    The player moves through the questions in order. For each one:
    show it -> they answer (answer is recorded, feedback shown) -> they click
    Next (move on). The question number sent with every form must match
    `current`, so pressing back, refreshing or double-clicking can't answer
    a question twice or skip one.

    Each question has a time limit (config.py). The clock starts when the
    question becomes current and is checked here on the server, so pausing
    the timer in the browser doesn't help: an answer that arrives later than
    the limit plus TIMER_GRACE_SECONDS is recorded as NO_ANSWER (time's up).

    Attributes:
        id: Random, hard-to-guess game ID (also stored in the session cookie).
        quiz: The validated quiz being played.
        requested_topic: The topic the player asked for. For a fallback quiz
            this can differ from quiz.topic (e.g. "Volcanoes" vs "General Knowledge").
        answers: The option index the player chose for each answered question.
        current: The index of the question on screen; equals the number of
            questions once the player moves past the last one.
        created_at: When the game started (seconds since the epoch).
        question_started_at: When the question on screen became current.
        times: Seconds the player took on each answered question.
        clock: Function returning the current time; tests pass a fake one.
    """

    id: str
    quiz: Quiz
    requested_topic: str
    answers: list[int] = field(default_factory=list)
    current: int = 0
    created_at: float | None = None
    question_started_at: float | None = None
    times: list[float] = field(default_factory=list)
    clock: Callable[[], float] = field(default=time.time, repr=False, compare=False)

    def __post_init__(self):
        """Start the clocks for the game and its first question."""
        now = self.clock()
        if self.created_at is None:
            self.created_at = now
        if self.question_started_at is None:
            self.question_started_at = now

    @property
    def total(self) -> int:
        """Number of questions in the quiz."""
        return len(self.quiz.questions)

    @property
    def question(self) -> Question:
        """The question on screen."""
        return self.quiz.questions[self.current]

    @property
    def is_revealed(self) -> bool:
        """True once the question on screen has been answered (feedback showing)."""
        return len(self.answers) > self.current

    @property
    def all_answered(self) -> bool:
        """True once every question has an answer."""
        return len(self.answers) == self.total

    @property
    def is_finished(self) -> bool:
        """True once the player has moved past the last question."""
        return self.current >= self.total

    @property
    def time_limit(self) -> int:
        """Seconds allowed for each question at this game's level."""
        return LEVELS[self.quiz.level]["seconds_per_question"]

    @property
    def seconds_left(self) -> float:
        """Seconds left on the question on screen (0 once answered or out of time)."""
        if self.is_finished or self.is_revealed:
            return 0.0
        return max(0.0, self.question_started_at + self.time_limit - self.clock())

    @property
    def is_overdue(self) -> bool:
        """True if the question on screen is unanswered and its time (plus grace) has run out."""
        if self.is_finished or self.is_revealed:
            return False
        return self.clock() > self.question_started_at + self.time_limit + TIMER_GRACE_SECONDS

    @property
    def timed_out(self) -> bool:
        """True if the question on screen was answered by running out of time."""
        return self.is_revealed and self.answers[self.current] == NO_ANSWER

    @property
    def streak(self) -> int:
        """How many questions in a row the player has got right, counting back from the last answer."""
        count = 0
        for choice, q in zip(reversed(self.answers), reversed(self.quiz.questions[: len(self.answers)])):
            if choice != q.answer_index:
                break
            count += 1
        return count

    @property
    def best_streak(self) -> int:
        """The longest run of right answers in this game."""
        best = run = 0
        for choice, q in zip(self.answers, self.quiz.questions):
            run = run + 1 if choice == q.answer_index else 0
            best = max(best, run)
        return best

    @property
    def total_time(self) -> float:
        """Seconds spent answering, added up over every question (not counting time reading feedback)."""
        return sum(self.times)

    @property
    def score(self) -> int:
        """Number of questions answered correctly so far."""
        return sum(choice == q.answer_index for choice, q in zip(self.answers, self.quiz.questions))

    @property
    def needed(self) -> int:
        """Correct answers needed to win this game's level."""
        return needed_to_pass(self.quiz.level)

    @property
    def won(self) -> bool:
        """True if the score reaches the level's pass mark."""
        return self.score >= self.needed

    def answer(self, question_index: int, choice: int) -> bool:
        """Record the player's answer to the question on screen.

        Ignored (returns False) if the form was for a different question,
        the question was already answered, or the choice isn't a valid option.
        An answer that arrives after the time limit (plus grace) is recorded
        as NO_ANSWER, whatever was chosen.

        Args:
            question_index: The question number the form was for (0-based).
            choice: The index of the option the player picked, or NO_ANSWER
                when the browser's timer ran out.

        Returns:
            True if an answer was recorded.
        """
        if self.is_finished or question_index != self.current or self.is_revealed:
            return False
        if choice != NO_ANSWER and not 0 <= choice < len(self.question.options):
            return False
        self._record(NO_ANSWER if self.is_overdue else choice)
        return True

    def expire_if_overdue(self) -> bool:
        """Record "time's up" for the question on screen if its time has run out.

        Called whenever the quiz page loads, so a player who ran out of time
        without JavaScript (or closed the tab) sees "Time's up!" when they return.

        Returns:
            True if the question was just marked as out of time.
        """
        if not self.is_overdue:
            return False
        self._record(NO_ANSWER)
        return True

    def _record(self, choice: int) -> None:
        """Save an answer and how long it took (never more than the time limit)."""
        self.answers.append(choice)
        self.times.append(min(self.clock() - self.question_started_at, self.time_limit))

    def advance(self, question_index: int) -> bool:
        """Move on from an answered question to the next one (or past the last).

        Ignored (returns False) if the form was for a different question or
        the question hasn't been answered yet.

        Args:
            question_index: The question number the form was for (0-based).

        Returns:
            True if the game moved on.
        """
        if self.is_finished or question_index != self.current or not self.is_revealed:
            return False
        self.current += 1
        self.question_started_at = self.clock()  # the next question's timer starts now
        return True

    def review(self) -> list[dict]:
        """Every answered question with the player's answer and the correct one, for the results page."""
        return [
            {
                "question": q.question,
                "chosen": None if choice == NO_ANSWER else q.options[choice],
                "timed_out": choice == NO_ANSWER,
                "correct": q.options[q.answer_index],
                "is_right": choice == q.answer_index,
                "explanation": q.explanation,
            }
            for choice, q in zip(self.answers, self.quiz.questions)
        ]


class GameStore:
    """Keeps games in memory, finds them by ID and removes old ones.

    A lock makes it safe for several requests at once (Flask can handle
    requests in parallel threads).
    """

    def __init__(self, max_age: float = GAME_MAX_AGE_SECONDS, max_games: int = MAX_GAMES, clock=time.time):
        """
        Args:
            max_age: Seconds after which a game is removed.
            max_games: The most games kept at once; the oldest go first.
            clock: Function returning the current time; tests pass a fake one.
        """
        self._games: dict[str, Game] = {}
        self._lock = threading.Lock()
        self.max_age = max_age
        self.max_games = max_games
        self.clock = clock

    def create(self, quiz: Quiz, requested_topic: str) -> Game:
        """Start a new game for a quiz and return it."""
        with self._lock:
            self._remove_old()
            game = Game(id=secrets.token_urlsafe(16), quiz=quiz, requested_topic=requested_topic,
                        clock=self.clock)
            self._games[game.id] = game
            while len(self._games) > self.max_games:  # drop the oldest
                oldest = min(self._games.values(), key=lambda g: g.created_at)
                del self._games[oldest.id]
            return game

    def get(self, game_id: str | None) -> Game | None:
        """Find a game by ID, or None if it doesn't exist or has expired."""
        if not game_id:
            return None
        with self._lock:
            game = self._games.get(game_id)
            if game and self.clock() - game.created_at > self.max_age:
                del self._games[game_id]
                return None
            return game

    def delete(self, game_id: str | None) -> None:
        """Remove a game (does nothing if it doesn't exist)."""
        with self._lock:
            self._games.pop(game_id, None)

    def clear(self) -> None:
        """Remove every game (used by the tests)."""
        with self._lock:
            self._games.clear()

    def __len__(self) -> int:
        return len(self._games)

    def _remove_old(self) -> None:
        """Remove every expired game. Call while holding the lock."""
        now = self.clock()
        for game_id in [gid for gid, g in self._games.items() if now - g.created_at > self.max_age]:
            del self._games[game_id]


# The one store the web app uses.
games = GameStore()
