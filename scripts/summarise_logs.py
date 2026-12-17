"""Summarise the attempt log: how reliable the AI is and how many tokens it uses.

Run from the project root:
    python scripts/summarise_logs.py                  # reads logs/quiz_attempts.jsonl
    python scripts/summarise_logs.py path/to/log.jsonl
"""
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "app" can be imported

from app.attempt_log import read_log  # noqa: E402


def _percent(part: int, whole: int) -> str:
    """Format part/whole as a percentage, e.g. "75% (6/8)"."""
    return f"{part / whole:.0%} ({part}/{whole})" if whole else "n/a"


def _general_error(message: str) -> str:
    """Make validation errors countable by removing question numbers.

    "questions.3.options: options must all be different" becomes
    "questions.N.options: options must all be different".
    """
    return re.sub(r"questions\.\d+", "questions.N", message or "")


def summarise(records: list[dict]) -> dict:
    """Work out the headline numbers from the log records.

    Args:
        records: Records from app.attempt_log.read_log().

    Returns:
        A dict of results; see print_summary() for what each one means.
    """
    attempts = [r for r in records if r.get("type") == "attempt"]
    results = [r for r in records if r.get("type") == "result"]

    by_run = defaultdict(list)
    for a in attempts:
        by_run[a["run_id"]].append(a)
    runs = list(by_run.values())

    tokens_by_level = defaultdict(list)
    for run in runs:
        total = sum((a.get("usage") or {}).get("total_tokens") or 0 for a in run)
        if total:
            tokens_by_level[run[0]["level"]].append(total)

    return {
        "quizzes": len(results),
        "from_ai": sum(r["source"] == "ai" for r in results),
        "from_fallback": sum(r["source"] == "fallback" for r in results),
        "failed": sum(r["source"] == "none" for r in results),
        "runs_with_attempts": len(runs),
        "first_try_ok": sum(any(a["attempt"] == 1 and a["outcome"] == "ok" for a in run) for run in runs),
        "avg_attempts": sum(len(run) for run in runs) / len(runs) if runs else 0,
        "outcomes": Counter(a["outcome"] for a in attempts),
        "validation_errors": Counter(
            _general_error(a.get("error")) for a in attempts if a["outcome"] == "validation_error"
        ),
        "fallback_reasons": Counter(r.get("fallback_reason") for r in results if r["source"] == "fallback"),
        "avg_tokens_by_level": {lvl: sum(t) / len(t) for lvl, t in tokens_by_level.items()},
        "models": Counter(r.get("model") for r in results),
    }


def print_summary(s: dict) -> None:
    """Print the summary in a readable layout."""
    print(f"Quizzes requested:      {s['quizzes']}")
    print(f"  written by the AI:    {_percent(s['from_ai'], s['quizzes'])}")
    print(f"  from the fallback:    {_percent(s['from_fallback'], s['quizzes'])}")
    if s["failed"]:
        print(f"  failed (no fallback): {_percent(s['failed'], s['quizzes'])}")
    print(f"AI right first time:    {_percent(s['first_try_ok'], s['runs_with_attempts'])}")
    print(f"Average AI attempts:    {s['avg_attempts']:.2f} per quiz")
    print(f"Models used:            {', '.join(f'{m} ({n})' for m, n in s['models'].items()) or 'n/a'}")

    print("\nAttempt outcomes:")
    for outcome, n in s["outcomes"].most_common():
        print(f"  {outcome:<18} {n}")

    if s["validation_errors"]:
        print("\nMost common validation errors:")
        for message, n in s["validation_errors"].most_common(5):
            print(f"  {n} × {message}")

    if s["fallback_reasons"]:
        print("\nWhy the fallback was used:")
        for reason, n in s["fallback_reasons"].most_common(5):
            print(f"  {n} × {reason}")

    if s["avg_tokens_by_level"]:
        print("\nAverage tokens per quiz (all attempts):")
        for level in ("easy", "medium", "hard"):
            if level in s["avg_tokens_by_level"]:
                print(f"  {level:<7} {s['avg_tokens_by_level'][level]:,.0f}")


def main() -> int:
    """Read the log file (or the one given on the command line) and print the summary."""
    path = sys.argv[1] if len(sys.argv) > 1 else None
    records = read_log(path)
    if not records:
        print("No log records found yet. Generate some quizzes first.")
        return 0
    print_summary(summarise(records))
    return 0


if __name__ == "__main__":
    sys.exit(main())
