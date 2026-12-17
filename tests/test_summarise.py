"""Tests for scripts/summarise_logs.py: the numbers it works out from the attempt log."""
import importlib.util
from datetime import date
from pathlib import Path

import pytest

from app.errors import TOO_LONG_FEEDBACK

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "summarise_logs.py"


@pytest.fixture(scope="module")
def summary_script():
    """Load the script as a module (it lives in scripts/, which isn't a package)."""
    spec = importlib.util.spec_from_file_location("summarise_logs", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def attempt(run_id, number, outcome, day="2026-12-17", tokens=None, completion=None, **extra):
    record = {
        "type": "attempt", "time": f"{day}T10:00:00+00:00", "run_id": run_id, "topic": "Volcanoes",
        "level": "hard", "attempt": number, "outcome": outcome,
        "usage": {"total_tokens": tokens, "completion_tokens": completion} if tokens else None,
        "reasoning_effort": "none", "max_completion_tokens": 2400,
    }
    record.update(extra)
    return record


def result(run_id, source):
    return {"type": "result", "time": "2026-12-17T10:00:01+00:00", "run_id": run_id, "source": source,
            "model": "qwen/qwen3.8-27b", "fallback_reason": "Gave up" if source == "fallback" else None}


TPM_HIT = {"limit_type": "TPM", "limit_name": "tokens per minute", "limit": 8000, "used": 2000, "requested": 6900}

RECORDS = [
    attempt("a", 1, "ok", tokens=2000, completion=1700),
    result("a", "ai"),
    attempt("b", 1, "validation_error", tokens=2100, completion=1800, error=TOO_LONG_FEEDBACK),
    attempt("b", 2, "rate_limited", rate_limit=TPM_HIT),
    attempt("b", 3, "rate_limited"),  # an older line without details
    result("b", "fallback"),
    attempt("c", 1, "ok", day="2026-12-16", tokens=600, completion=300),  # yesterday
    result("c", "ai"),
]


def test_daily_totals_count_only_today_and_only_handled_requests(summary_script):
    s = summary_script.summarise(RECORDS, today=date(2026, 12, 17))
    assert s["requests_today"] == 2  # rate-limited requests weren't handled by Groq
    assert s["tokens_today"] == 4100


def test_rate_limits_collected(summary_script):
    s = summary_script.summarise(RECORDS, today=date(2026, 12, 17))
    assert s["rate_limits"] == [TPM_HIT] and s["rate_limited_without_details"] == 1


def test_by_settings(summary_script):
    s = summary_script.summarise(RECORDS, today=date(2026, 12, 17))
    row = s["by_settings"][("hard", "none", 2400)]
    assert row == {"attempts": 3, "ok": 2, "cut_off": 1, "avg_completion_tokens": 1266.6666666666667}


def test_older_lines_show_as_not_recorded(summary_script):
    old = attempt("d", 1, "ok", tokens=500, completion=300)
    del old["reasoning_effort"], old["max_completion_tokens"]
    s = summary_script.summarise([old], today=date(2026, 12, 17))
    assert ("hard", "not recorded", "not recorded") in s["by_settings"]


def test_average_output_per_level(summary_script):
    s = summary_script.summarise(RECORDS, today=date(2026, 12, 17))
    assert s["avg_output_by_level"] == {"hard": (1700 + 1800 + 300) / 3}


def test_printing_the_summary(summary_script, capsys):
    summary_script.print_summary(summary_script.summarise(RECORDS, today=date(2026, 12, 17)))
    out = capsys.readouterr().out
    assert "requests        2 of 100" in out
    assert "1 × tokens per minute (TPM): limit 8,000, on average 2,000 already used and 6,900 requested" in out
    assert "1 × no details recorded" in out
    assert "hard    none          2400" in out
    assert "hard     1,267  (127% of a minute)  more than a minute's allowance" in out
