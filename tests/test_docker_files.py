"""Checks on the Docker files: the settings that would quietly break the game if changed.

These read the files as text, so they run without Docker installed.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_one_gunicorn_worker():
    # Games live in one process's memory (app/game_state.py); more workers would lose games.
    assert '"--workers", "1"' in read("Dockerfile")


def test_server_reachable_from_outside_the_container():
    assert '"--bind", "0.0.0.0:5000"' in read("Dockerfile")


def test_runs_the_app_factory():
    assert '"app:create_app()"' in read("Dockerfile")


def test_health_check_uses_the_health_route():
    assert "/health" in read("Dockerfile")


def test_python_version_matches_the_venv():
    assert "FROM python:3.15-slim" in read("Dockerfile")


def test_secrets_never_go_into_the_image():
    lines = {line.strip() for line in read(".dockerignore").splitlines()}
    assert ".env" in lines
    assert "COPY . " not in read("Dockerfile")  # only app/ and scripts/ are copied


def test_compose_passes_secrets_and_keeps_logs():
    compose = read("docker-compose.yml")
    assert "env_file:" in compose and "- .env" in compose
    assert "./logs:/app/logs" in compose
    assert '"5000:5000"' in compose


def test_requirements_are_pinned():
    lines = [line for line in read("requirements.txt").splitlines() if line and not line.startswith("#")]
    assert lines and all(re.fullmatch(r"[A-Za-z0-9_.-]+==[0-9][\w.]*", line) for line in lines), lines
