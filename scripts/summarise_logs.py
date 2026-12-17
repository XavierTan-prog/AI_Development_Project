"""Summarise the attempt log: how reliable the AI is and how many tokens it uses.

Run from the project root:
    python scripts/summarise_logs.py                  # reads logs/quiz_attempts.jsonl
    python scripts/summarise_logs.py path/to/log.jsonl
"""
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # so "app" can be imported

from app.attempt_log import read_log  # noqa: E402
from app.config import GROQ_LIMITS  # noqa: E402
from app.errors import TOO_LONG_FEEDBACK  # noqa: E402

# Outcomes where Groq never handled the request, so it didn't use any allowance.
NOT_HANDLED = {"rate_limited", "connection_error", "timeout"}


def _percent(part: int, whole: int) -> str:
    """Format part/whole as a percentage, e.g. "75% (6/8)"."""
    return f"{part / whole:.0%} ({part}/{whole})" if whole else "n/a"


def _general_error(message: str) -> str:
    """Make validation errors countable by removing question numbers.

    "questions.3.options: options must all be different" becomes
    "questions.N.options: options must all be different".
    """
    return re.sub(r"questions\.\d+", "questions.N", message or "")


def _shorten(text: str | None, length: int = 160) -> str:
    """Cut a long message (some Groq errors are thousands of characters) for printing."""
    text = " ".join((text or "").split())
    return text if len(text) <= length else text[: length - 1] + "…"


def _record_date(record: dict) -> date | None:
    """The UTC date a record was written, or None if it has no readable time."""
    try:
        return datetime.fromisoformat(record["time"]).astimezone(timezone.utc).date()
    except (KeyError, ValueError):
        return None


def _settings_key(attempt: dict) -> tuple:
    """The settings an attempt ran with, for comparing them. Older log lines
    (before these were recorded) show as "not recorded"."""
    return (
        attempt.get("level", "?"),
        attempt.get("reasoning_effort", "not recorded"),
        attempt.get("max_completion_tokens", "not recorded"),
    )


def _by_settings(attempts: list[dict]) -> dict:
    """For each (level, reasoning effort, reply cap): how the attempts Groq answered went."""
    groups = defaultdict(list)
    for a in attempts:
        if a["outcome"] not in NOT_HANDLED:
            groups[_settings_key(a)].append(a)
    table = {}
    for key, group in sorted(groups.items(), key=lambda kv: [str(part) for part in kv[0]]):
        completion = [(a.get("usage") or {}).get("completion_tokens") for a in group]
        completion = [c for c in completion if c]
        table[key] = {
            "attempts": len(group),
            "ok": sum(a["outcome"] == "ok" for a in group),
            "cut_off": sum(a.get("error") == TOO_LONG_FEEDBACK for a in group),
            "avg_completion_tokens": sum(completion) / len(completion) if completion else None,
        }
    return table


def _by_model(attempts: list[dict]) -> dict:
    """For each AI model: how its attempts went and how much it wrote on average."""
    groups = defaultdict(list)
    for a in attempts:
        groups[a.get("model") or "not recorded"].append(a)
    table = {}
    for model, group in groups.items():
        completion = [(a.get("usage") or {}).get("completion_tokens") for a in group]
        completion = [c for c in completion if c]
        table[model] = {
            "attempts": len(group),
            "ok": sum(a["outcome"] == "ok" for a in group),
            "rate_limited": sum(a["outcome"] == "rate_limited" for a in group),
            "unavailable": sum(a["outcome"] == "model_unavailable" for a in group),
            "avg_completion_tokens": sum(completion) / len(completion) if completion else None,
        }
    return table


def _avg_output_by_level(attempts: list[dict]) -> dict:
    """Average output (completion) tokens per AI attempt, for each level."""
    outputs = defaultdict(list)
    for a in attempts:
        tokens = (a.get("usage") or {}).get("completion_tokens")
        if tokens:
            outputs[a["level"]].append(tokens)
    return {level: sum(t) / len(t) for level, t in outputs.items()}


def summarise(records: list[dict], today: date | None = None) -> dict:
    """Work out the headline numbers from the log records.

    Args:
        records: Records from app.attempt_log.read_log().
        today: The day to total usage for (UTC); defaults to today. Groq's
            daily limits may reset at a different time, so treat the daily
            totals as a guide.

    Returns:
        A dict of results; see print_summary() for what each one means.
    """
    today = today or datetime.now(timezone.utc).date()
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
        "models": Counter(r.get("model") or "question bank" for r in results),
        "by_model": _by_model(attempts),
        "today": today,
        "requests_today": sum(a["outcome"] not in NOT_HANDLED and _record_date(a) == today for a in attempts),
        "tokens_today": sum(
            (a.get("usage") or {}).get("total_tokens") or 0 for a in attempts if _record_date(a) == today
        ),
        "rate_limits": [a["rate_limit"] for a in attempts if a.get("rate_limit")],
        "rate_limited_without_details": sum(
            a["outcome"] == "rate_limited" and not a.get("rate_limit") for a in attempts
        ),
        "by_settings": _by_settings(attempts),
        "avg_output_by_level": _avg_output_by_level(attempts),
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
    print(f"Quizzes written by:     {', '.join(f'{m} ({n})' for m, n in s['models'].most_common()) or 'n/a'}")

    print("\nAttempt outcomes:")
    for outcome, n in s["outcomes"].most_common():
        print(f"  {outcome:<18} {n}")

    if s["validation_errors"]:
        print("\nMost common validation errors:")
        for message, n in s["validation_errors"].most_common(5):
            print(f"  {n} × {_shorten(message)}")

    if s["fallback_reasons"]:
        print("\nWhy the fallback was used:")
        for reason, n in s["fallback_reasons"].most_common(5):
            print(f"  {n} × {_shorten(reason)}")

    if s["avg_tokens_by_level"]:
        print("\nAverage tokens per quiz (all attempts):")
        for level in ("easy", "medium", "hard"):
            if level in s["avg_tokens_by_level"]:
                print(f"  {level:<7} {s['avg_tokens_by_level'][level]:,.0f}")

    per_minute = GROQ_LIMITS["output_tokens_per_minute"]
    if s["avg_output_by_level"]:
        print(f"\nAverage AI output per attempt, against Groq's limit of {per_minute:,} output tokens a minute:")
        for level in ("easy", "medium", "hard"):
            if level in s["avg_output_by_level"]:
                avg = s["avg_output_by_level"][level]
                note = "  more than a minute's allowance: a retry soon after will be refused" if avg > per_minute else ""
                print(f"  {level:<7} {avg:>6,.0f}  ({avg / per_minute:.0%} of a minute){note}")

    print(f"\nToday ({s['today']}, UTC) against Groq's daily limits:")
    print(f"  requests  {s['requests_today']:>7,} of {GROQ_LIMITS['requests_per_day']:,}")
    print(f"  tokens    {s['tokens_today']:>7,} of {GROQ_LIMITS['tokens_per_day']:,}")

    if s["rate_limits"] or s["rate_limited_without_details"]:
        print("\nRate limits hit (429):")
        by_type = defaultdict(list)
        for details in s["rate_limits"]:
            by_type[f"{details['limit_name']} ({details['limit_type']})"].append(details)
        for name, hits in by_type.items():
            used = sum(h["used"] for h in hits) / len(hits)
            requested = sum(h["requested"] for h in hits) / len(hits)
            print(f"  {len(hits)} × {name}: limit {hits[0]['limit']:,}, "
                  f"on average {used:,.0f} already used and {requested:,.0f} requested")
        if s["rate_limited_without_details"]:
            print(f"  {s['rate_limited_without_details']} × no details recorded (older log lines)")

    if s["by_model"]:
        print("\nBy model (every attempt):")
        print(f"  {'model':<24} {'attempts':>8} {'valid':>12} {'429s':>5} {'refused':>8} {'avg reply':>10}")
        for model, row in sorted(s["by_model"].items(), key=lambda kv: -kv[1]["attempts"]):
            avg = f"{row['avg_completion_tokens']:,.0f}" if row["avg_completion_tokens"] else "-"
            print(f"  {model:<24} {row['attempts']:>8} {_percent(row['ok'], row['attempts']):>12} "
                  f"{row['rate_limited']:>5} {row['unavailable']:>8} {avg:>10}")

    if s["by_settings"]:
        print("\nBy settings (attempts Groq answered):")
        print(f"  {'level':<7} {'reasoning':<13} {'reply cap':<13} {'attempts':>8} {'valid':>12} {'cut off':>8} {'avg reply':>10}")
        for (level, effort, cap), row in s["by_settings"].items():
            avg = f"{row['avg_completion_tokens']:,.0f}" if row["avg_completion_tokens"] else "-"
            print(f"  {level:<7} {str(effort):<13} {str(cap):<13} {row['attempts']:>8} "
                  f"{_percent(row['ok'], row['attempts']):>12} {row['cut_off']:>8} {avg:>10}")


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
