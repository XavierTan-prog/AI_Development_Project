"""Which AI models to try, in which order, and which are resting after a rate limit.

The order is GROQ_MODEL from .env, then the backups (GROQ_BACKUP_MODELS in .env, or
config.DEFAULT_BACKUP_MODELS if that isn't set). Groq counts its limits separately for
each model, so when one model is rate-limited, the next still has its own allowance.

After a 429, a model "rests": new quizzes skip it until Groq's wait time has passed,
so players don't wait for a request that's bound to be refused. Rests are kept in
memory, shared by every player (the server runs as one process).
"""
import os
import threading
import time

from app.config import DEFAULT_BACKUP_MODELS, MODEL_REST_SECONDS, MODEL_SETTINGS


def model_order() -> list[str]:
    """The models to try, main model first, without duplicates.

    Read from the environment on every call, so tests (and a restarted server)
    pick up changes to .env.

    Returns:
        Model names in order, e.g. ["qwen/qwen3.8-27b", "openai/gpt-oss-20b", ...].
        Empty if GROQ_MODEL isn't set and there are no backups.
    """
    backups = os.getenv("GROQ_BACKUP_MODELS")
    backup_list = DEFAULT_BACKUP_MODELS if backups is None else [m.strip() for m in backups.split(",")]
    order = []
    for model in [os.getenv("GROQ_MODEL", "").strip(), *backup_list]:
        if model and model not in order:
            order.append(model)
    return order


def model_settings(model: str) -> dict:
    """The extra request settings for a model from config.MODEL_SETTINGS ({} if not listed)."""
    return dict(MODEL_SETTINGS.get(model, {}))


class ModelRoster:
    """Remembers which models are resting after a rate limit.

    A lock makes it safe for several players' requests at once.
    """

    def __init__(self, clock=time.time):
        """
        Args:
            clock: Function returning the current time; tests pass a fake one.
        """
        self._resting_until: dict[str, float] = {}
        self._lock = threading.Lock()
        self.clock = clock

    def rest(self, model: str, seconds: float | None = None) -> float:
        """Mark a model as resting, e.g. after a 429.

        Args:
            model: The model's name.
            seconds: How long Groq asked us to wait; MODEL_REST_SECONDS if None.

        Returns:
            The number of seconds the model will rest.
        """
        seconds = MODEL_REST_SECONDS if seconds is None else max(seconds, 1)
        with self._lock:
            self._resting_until[model] = self.clock() + seconds
        return seconds

    def is_resting(self, model: str) -> bool:
        """True if the model is still resting."""
        with self._lock:
            return self.clock() < self._resting_until.get(model, 0)

    def available(self, models: list[str]) -> list[str]:
        """The models that aren't resting, in the same order."""
        return [m for m in models if not self.is_resting(m)]

    def clear(self) -> None:
        """Forget all rests (used by the tests)."""
        with self._lock:
            self._resting_until.clear()


# The one roster the game uses.
roster = ModelRoster()
