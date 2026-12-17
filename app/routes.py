"""The game's web pages. So far: choosing a topic and a level.

Flow:  /  (topic)  ->  /level  ->  /start  (quiz and results come next)

The player's choices are kept in Flask's session, a cookie that Flask signs
with SECRET_KEY so the player can't tamper with it. Every form is a POST that
redirects to the next page (the "Post/Redirect/Get" pattern), so refreshing a
page never resubmits a form. The pages always start with nothing selected,
even when the player goes back to change a choice.
"""
import math

from flask import Blueprint, redirect, render_template, request, session, url_for

from app.config import LEVELS, MAX_TOPIC_LENGTH, PRESET_TOPICS
from app.validators import clean_topic

bp = Blueprint("game", __name__)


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


def _render_topic_page(error: str | None = None, typed: str = "", status: int = 200):
    """Show the topic page, optionally with an error and the text the player typed.

    Nothing is pre-selected: a player coming back to change their topic
    starts with a clean page.

    Args:
        error: A message explaining why the topic was rejected, or None.
        typed: What the player typed in the custom box, so they can fix it
            after an error. Empty otherwise.
        status: The HTTP status code (400 when the topic was rejected).
    """
    return render_template(
        "topic.html",
        step=1,
        presets=PRESET_TOPICS,
        typed=typed,
        error=error,
        max_length=MAX_TOPIC_LENGTH,
    ), status


@bp.get("/")
def topic():
    """Topic page: preset topic buttons and a box for a custom topic."""
    return _render_topic_page()


@bp.post("/topic")
def choose_topic():
    """Check the chosen topic, save it in the session and go to the level page.

    A rejected topic (empty, too long or unsafe characters) shows the topic
    page again with the reason and what the player typed.
    """
    raw = request.form.get("topic", "")
    try:
        chosen = clean_topic(raw)
    except ValueError as err:
        return _render_topic_page(error=str(err), typed=raw[: MAX_TOPIC_LENGTH * 2], status=400)
    session["topic"] = chosen
    return redirect(url_for("game.level"))


def _render_level_page(error: str | None = None, status: int = 200):
    """Show the level page with each level's question count and pass mark.

    Nothing is pre-selected, even if the player chose a level before.

    Args:
        error: A message explaining why the level was rejected, or None.
        status: The HTTP status code (400 when the level was rejected).
    """
    levels = [
        {
            "key": key,
            "name": key.capitalize(),
            "questions": cfg["num_questions"],
            "needed": needed_to_pass(key),
            "percent": round(cfg["pass_mark"] * 100),
            "description": cfg["description"],
        }
        for key, cfg in LEVELS.items()
    ]
    return render_template(
        "level.html",
        step=2,
        topic=session["topic"],
        levels=levels,
        error=error,
    ), status


@bp.get("/level")
def level():
    """Level page. Sends the player back to the topic page if they haven't chosen one."""
    if "topic" not in session:
        return redirect(url_for("game.topic"))
    return _render_level_page()


@bp.post("/level")
def choose_level():
    """Check the chosen level, save it in the session and go on to start the quiz."""
    if "topic" not in session:
        return redirect(url_for("game.topic"))
    chosen = request.form.get("level", "").strip().lower()
    if chosen not in LEVELS:
        return _render_level_page(error="Please choose Easy, Medium or Hard.", status=400)
    session["level"] = chosen
    return redirect(url_for("game.start_quiz"))


@bp.get("/start")
def start_quiz():
    """Placeholder until the quiz page is built: confirms the player's choices."""
    if "topic" not in session:
        return redirect(url_for("game.topic"))
    if "level" not in session:
        return redirect(url_for("game.level"))
    return render_template(
        "message.html",
        step=3,
        title="Ready to play!",
        message=f"Topic: {session['topic']} · Level: {session['level'].capitalize()}. "
        "The quiz page is the next part of Phase 3.",
        link_url=url_for("game.level"),
        link_text="Change level",
    )
