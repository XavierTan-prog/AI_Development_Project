"""Everything about errors in one place: the game's exception types, how Groq's
errors are sorted into temporary or permanent, and how long to wait before
retrying.

The exceptions form two families:
    ValueError
    └── QuizValidationError     the AI's output was unusable (retry with feedback)
    QuizGenerationError         no quiz could be made, and retrying won't help
    ├── TemporaryAPIError       an API failure that may clear up (wait, then retry,
    │                           or for a rate limit, switch to the next model)
    └── ModelUnavailableError   this model can't handle the request (switch model)
"""
import random
import re

import groq

from app.config import BACKOFF_BASE, MAX_RETRY_WAIT, REQUEST_TIMEOUT


class QuizValidationError(ValueError):
    """Raised when the AI's output can't be used. The message is readable enough
    to send back to the model when retrying.

    Attributes:
        reply: What the model wrote, when it isn't available any other way
            (e.g. Groq rejected it before we received it), for the attempt log.
    """

    def __init__(self, message: str, reply: str | None = None):
        super().__init__(message)
        self.reply = reply


class QuizGenerationError(Exception):
    """Raised when a quiz can't be produced (API problem or unusable output).
    A plain QuizGenerationError is permanent: retrying won't help, and nor will
    switching to another model (e.g. a bad API key, used for every model)."""


class ModelUnavailableError(QuizGenerationError):
    """This model can't handle the request (unknown model, no permission, or a
    setting it rejects), but another model might, so the game switches to the
    next model instead of giving up."""


class TemporaryAPIError(QuizGenerationError):
    """An API failure that may go away on its own (rate limit, timeout, network
    or server error), so it's worth retrying.

    Attributes:
        kind: A short label for the attempt log: "rate_limited", "timeout",
            "connection_error" or "server_error".
        retry_after: Seconds Groq asked us to wait, or None if it didn't say.
        rate_limit: For a 429, which limit was hit and the numbers Groq gave
            (see rate_limit_details), or None.
    """

    def __init__(self, message: str, kind: str, retry_after: float | None = None, rate_limit: dict | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after
        self.rate_limit = rate_limit


# The message sent back to the model when its reply was cut off at max_completion_tokens.
TOO_LONG_FEEDBACK = (
    "Your reply was too long and was cut off. Keep each question short and each "
    "explanation to one short sentence."
)

# The message sent back to the model when Groq's JSON mode rejects its reply.
INVALID_JSON_FEEDBACK = (
    "Your reply was not valid JSON. Write maths in plain text (e.g. x^2, sqrt(x), pi) "
    "without LaTeX or backslashes, and keep each explanation to one or two short sentences."
)


def _error_details(err: groq.APIStatusError) -> dict:
    """The "error" object from Groq's error response, e.g. {"code": ..., "failed_generation": ...}.

    Returns an empty dict if the response didn't include one.
    """
    body = err.body
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        body = body["error"]
    return body if isinstance(body, dict) else {}


def translate_groq_error(err: groq.APIError, model: str) -> QuizGenerationError | QuizValidationError:
    """Turn an error from the Groq SDK into one of the game's own errors.

    One 400 error is special: "json_validate_failed" means JSON mode was on
    but the model wrote something that isn't valid JSON (in practice: LaTeX
    maths with backslashes, or a reply so long it was cut off). That's a bad
    quiz, not a bad request, so it becomes a QuizValidationError: the game
    retries and tells the model what to fix, just as for any invalid quiz.

    Other errors are sorted into three kinds:
      - Temporary (rate limit, timeout, network, Groq server error): returned
        as TemporaryAPIError. generate_quiz() switches model after a rate
        limit, and waits and retries the same model for the others.
      - About this model (unknown model, no permission, a rejected setting or
        other bad request): returned as ModelUnavailableError, so the game
        switches to the next model.
      - Permanent (bad API key, anything unexpected): returned as
        QuizGenerationError, because no model can fix them.

    The order of the checks matters: the specific Groq error types are
    subclasses of the general ones checked last.

    Args:
        err: The error the Groq SDK raised.
        model: The model name that was requested, for the error message.

    Returns:
        The error to raise in its place (use "raise ... from err" to keep
        the original for debugging).
    """
    if isinstance(err, groq.BadRequestError) and _error_details(err).get("code") == "json_validate_failed":
        return QuizValidationError(INVALID_JSON_FEEDBACK, reply=_error_details(err).get("failed_generation"))
    if isinstance(err, groq.RateLimitError):
        details = rate_limit_details(err)
        message = "Groq rate limit reached (429)."
        if details:
            message = (
                f"Groq rate limit reached (429) on {details['limit_name']} ({details['limit_type']}): "
                f"used {details['used']:,} of {details['limit']:,}, this request needed {details['requested']:,}."
            )
        return TemporaryAPIError(message, "rate_limited", retry_after=retry_after_seconds(err), rate_limit=details)
    if isinstance(err, groq.APITimeoutError):
        return TemporaryAPIError(f"Groq took longer than {REQUEST_TIMEOUT}s to reply.", "timeout")
    if isinstance(err, groq.APIConnectionError):
        return TemporaryAPIError("Couldn't connect to Groq. Check your internet connection.", "connection_error")
    if isinstance(err, groq.InternalServerError):
        return TemporaryAPIError(f"Groq server error ({err.status_code}).", "server_error")
    if isinstance(err, groq.AuthenticationError):
        return QuizGenerationError("Groq rejected the API key. Check GROQ_API_KEY in .env.")
    if isinstance(err, groq.NotFoundError):
        return ModelUnavailableError(f'Groq doesn\'t recognise the model "{model}". Check the model names in .env.')
    if isinstance(err, groq.APIStatusError):  # 400 bad request, 403 permission denied, etc.
        reason = _error_details(err).get("message") or err.message
        return ModelUnavailableError(f'Groq refused the request for "{model}" ({err.status_code}): {reason}')
    return QuizGenerationError(f"Unexpected error from Groq: {err}")


# Groq's 429 message, e.g. "... on tokens per minute (TPM): Limit 8000, Used 2051, Requested 6982. ..."
_RATE_LIMIT_PATTERN = re.compile(
    r"on (?P<name>[a-z ]+) \((?P<short>[A-Z]+)\): Limit (?P<limit>\d+), Used (?P<used>\d+), Requested (?P<requested>\d+)"
)


def rate_limit_details(err: groq.APIStatusError) -> dict | None:
    """Read which limit a 429 hit, and the numbers, from Groq's error message.

    Groq's message looks like "Rate limit reached for model ... on tokens per
    minute (TPM): Limit 8000, Used 2051, Requested 6982. Please try again in 7.6s."
    "Requested" is what Groq counted for the refused request, which shows
    whether it counts the max_completion_tokens cap or only real usage.

    Args:
        err: The RateLimitError Groq raised.

    Returns:
        {"limit_type": "TPM", "limit_name": "tokens per minute", "limit": 8000,
        "used": 2051, "requested": 6982}, or None if the message has no numbers.
    """
    match = _RATE_LIMIT_PATTERN.search(str(err))
    if not match:
        return None
    return {
        "limit_type": match["short"],
        "limit_name": match["name"].strip(),
        "limit": int(match["limit"]),
        "used": int(match["used"]),
        "requested": int(match["requested"]),
    }


def retry_after_seconds(err: groq.APIStatusError) -> float | None:
    """Work out how long Groq wants us to wait after a 429.

    Reads the "retry-after" response header first. If it's missing, falls
    back to the wait time in the error message, e.g. "Please try again in
    5.289s" or "try again in 1m30s".

    Args:
        err: The RateLimitError Groq raised.

    Returns:
        The wait in seconds, or None if Groq didn't say.
    """
    header = err.response.headers.get("retry-after")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    match = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", str(err))
    if match:
        hours, minutes, seconds = match.groups()
        return int(hours or 0) * 3600 + int(minutes or 0) * 60 + float(seconds)
    return None


def backoff_delay(attempt: int) -> float:
    """Exponential backoff: how long to wait after attempt number `attempt` failed.

    Waits BACKOFF_BASE, then double, then double again (1s, 2s, 4s by default),
    plus up to half a second of randomness so many players retrying at once
    don't all hit the API at the same moment.

    Args:
        attempt: The attempt that just failed (1 for the first try).

    Returns:
        Seconds to wait.
    """
    return BACKOFF_BASE * 2 ** (attempt - 1) + random.uniform(0, 0.5)


def seconds_to_wait(err: TemporaryAPIError, attempt: int) -> float:
    """Decide how long to wait before retrying after a temporary API error.

    Uses the wait Groq asked for if it gave one, otherwise exponential backoff.
    If Groq asks for longer than MAX_RETRY_WAIT (for example because the daily
    limit is used up), waiting isn't worth it, so this gives up instead.

    Args:
        err: The TemporaryAPIError from the failed attempt.
        attempt: The attempt that just failed (1 for the first try).

    Returns:
        Seconds to wait before the next attempt.

    Raises:
        QuizGenerationError: If the wait would be longer than MAX_RETRY_WAIT.
    """
    wait = err.retry_after if err.retry_after is not None else backoff_delay(attempt)
    if wait > MAX_RETRY_WAIT:
        raise QuizGenerationError(
            f"{err} Groq asks us to wait {wait:.0f}s, longer than the {MAX_RETRY_WAIT}s limit "
            "(the daily limit may be used up)."
        ) from err
    return wait
