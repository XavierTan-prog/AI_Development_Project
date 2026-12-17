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
from dataclasses import dataclass, field

from app.config import GAME_MAX_AGE_SECONDS, LEVELS, MAX_GAMES
from app.validators import Question, Quiz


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

    Attributes:
        id: Random, hard-to-guess game ID (also stored in the session cookie).
        quiz: The validated quiz being played.
        requested_topic: The topic the player asked for. For a fallback quiz
            this can differ from quiz.topic (e.g. "Volcanoes" vs "General Knowledge").
        answers: The option index the player chose for each answered question.
        current: The index of the question on screen; equals the number of
            questions once the player moves past the last one.
        created_at: When the game started (seconds since the epoch).
    """

    id: str
    quiz: Quiz
    requested_topic: str
    answers: list[int] = field(default_factory=list)
    current: int = 0
    created_at: float = field(default_factory=time.time)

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

        Args:
            question_index: The question number the form was for (0-based).
            choice: The index of the option the player picked.

        Returns:
            True if the answer was recorded.
        """
        if self.is_finished or question_index != self.current or self.is_revealed:
            return False
        if not 0 <= choice < len(self.question.options):
            return False
        self.answers.append(choice)
        return True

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
        return True

    def review(self) -> list[dict]:
        """Every answered question with the player's answer and the correct one, for the results page."""
        return [
            {
                "question": q.question,
                "chosen": q.options[choice],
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
                        created_at=self.clock())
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
