"""The attempt log: a permanent record of every AI attempt and every finished quiz.

Records are appended to logs/quiz_attempts.jsonl, one JSON object per line.
There are two kinds, linked by a shared run_id (one run = one quiz request):

    {"type": "attempt", "run_id": ..., "attempt": 1, "outcome": "validation_error", ...}
    {"type": "result",  "run_id": ..., "source": "ai", "fallback" or "none", ...}

Attempt outcomes: "ok", "validation_error", "rate_limited", "timeout",
"connection_error", "server_error" or "permanent_error".

The API key is never logged. Writing the log must never stop the game, so a
log file that can't be written only produces a warning.
"""
import json
import logging
import os
import uuid
from datetime import datetime, timezone

from app.config import LEVELS, LOG_FILE, LOG_REPLY_CHARS, MODEL_SETTINGS, TEMPERATURE

logger = logging.getLogger(__name__)


def new_run_id() -> str:
    """Make a short random ID that groups all the log records for one quiz.

    Returns:
        A 12-character hexadecimal string, e.g. "3f9a1c0b7d2e".
    """
    return uuid.uuid4().hex[:12]


def _usage_dict(usage) -> dict | None:
    """Copy the token counts out of Groq's usage object.

    Args:
        usage: response.usage from Groq (or None if it wasn't given).

    Returns:
        {"prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens"},
        or None. reasoning_tokens is the part of completion_tokens the model
        spent thinking, if Groq reports it (None otherwise).
    """
    if usage is None:
        return None
    details = getattr(usage, "completion_tokens_details", None)
    return {
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "total_tokens": getattr(usage, "total_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
    }


def _write(record: dict) -> None:
    """Append one record to the log file as a single JSON line.

    Adds a UTC timestamp and creates the logs/ folder if needed. If the file
    can't be written, logs a warning and carries on.

    Args:
        record: The fields to save.
    """
    record = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **record}
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as err:
        logger.warning("Couldn't write to the attempt log %s: %s", LOG_FILE, err)


def log_attempt(
    run_id: str,
    topic: str,
    level: str,
    attempt: int,
    outcome: str,
    *,
    duration_ms: int | None = None,
    error: str | None = None,
    wait_seconds: float | None = None,
    usage=None,
    reply: str | None = None,
    rate_limit: dict | None = None,
    model: str | None = None,
) -> None:
    """Record one attempt to get a quiz from the AI.

    Args:
        run_id: The ID shared by every record for this quiz (see new_run_id).
        topic: The cleaned topic.
        level: The difficulty key.
        attempt: 1 for the first try, 2 for the first retry, and so on.
        outcome: What happened (see this module's description).
        duration_ms: How long the attempt took, in milliseconds.
        error: The error message, if the attempt failed.
        wait_seconds: How long the game waited before the next attempt, if it retried.
        usage: response.usage from Groq, for the token counts.
        reply: The AI's raw reply. Only saved for validation errors, cut to
            LOG_REPLY_CHARS characters, so you can see what the model got wrong.
        rate_limit: For a 429, which limit was hit and Groq's numbers
            (limit, used, requested), from errors.rate_limit_details().
        model: The model this attempt asked (GROQ_MODEL from .env if None).

    Each record also notes the settings in force (temperature, the model's
    reasoning effort and the reply cap for the level), so different models
    and settings can be compared later in scripts/summarise_logs.py.
    """
    model = model or os.getenv("GROQ_MODEL")
    record = {
        "type": "attempt",
        "run_id": run_id,
        "topic": topic,
        "level": level,
        "model": model,
        "temperature": TEMPERATURE,
        "reasoning_effort": MODEL_SETTINGS.get(model, {}).get("reasoning_effort"),
        "max_completion_tokens": LEVELS.get(level, {}).get("max_completion_tokens"),
        "attempt": attempt,
        "outcome": outcome,
        "duration_ms": duration_ms,
        "error": error,
        "wait_seconds": round(wait_seconds, 2) if wait_seconds is not None else None,
        "usage": _usage_dict(usage),
        "rate_limit": rate_limit,
    }
    if reply is not None and outcome == "validation_error":
        record["reply"] = reply[:LOG_REPLY_CHARS]
        record["reply_truncated"] = len(reply) > LOG_REPLY_CHARS
    _write(record)


def log_result(
    run_id: str, topic: str, level: str, source: str, fallback_reason: str | None = None, model: str | None = None
) -> None:
    """Record how a quiz request finished.

    Args:
        run_id: The ID shared by every record for this quiz.
        topic: The topic of the quiz the player got (for a fallback quiz,
            the pool used, e.g. "General Knowledge").
        level: The difficulty key.
        source: "ai", "fallback", or "none" if the request failed and the
            fallback was turned off.
        fallback_reason: Why the AI didn't produce the quiz, if it didn't.
        model: The model that wrote the quiz (None if it came from the fallback bank).
    """
    _write({
        "type": "result",
        "run_id": run_id,
        "topic": topic,
        "level": level,
        "model": model,
        "source": source,
        "fallback_reason": fallback_reason,
    })


def read_log(path=None) -> list[dict]:
    """Read every record from the log file.

    Lines that aren't valid JSON (for example, a half-written last line) are skipped.

    Args:
        path: The log file to read; defaults to LOG_FILE.

    Returns:
        The records in the order they were written (empty if there's no file).
    """
    path = path or LOG_FILE
    if not os.path.exists(path):
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records
