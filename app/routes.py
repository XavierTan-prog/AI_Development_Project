"""The game's web pages.

Flow:  /  (topic)  ->  /level  ->  /quiz (one question at a time)  ->  /results

Choosing a level generates the quiz and starts a game (see game_state.py).
On the quiz page, static/quiz.js sends answers to /api/answer and shows the
feedback without reloading the page. Without JavaScript the same page works
with ordinary forms (/quiz/answer), so the game never depends on the script.

The player's choices are kept in Flask's session, a cookie that Flask signs
with SECRET_KEY so the player can't tamper with it. Every form is a POST that
redirects to the next page (the "Post/Redirect/Get" pattern), so refreshing a
page never resubmits a form. The pages always start with nothing selected,
even when the player goes back to change a choice.
"""
import logging

from flask import Blueprint, jsonify, redirect, render_template, request, session, url_for

from app import config
from app.config import LEVELS, MAX_TOPIC_LENGTH, PRESET_TOPICS
from app.errors import QuizGenerationError
from app.game_state import NO_ANSWER, Game, format_duration, games, needed_to_pass
from app.quiz_generator import generate_quiz
from app.validators import clean_topic

bp = Blueprint("game", __name__)
logger = logging.getLogger(__name__)


@bp.app_context_processor
def page_settings() -> dict:
    """Settings every page's template can use (read on each request, so tests can change them)."""
    return {"respect_reduced_motion": config.RESPECT_REDUCED_MOTION}


@bp.app_template_filter("duration")
def duration_filter(seconds: float) -> str:
    """Lets templates write {{ seconds|duration }} to show e.g. "1m 42s"."""
    return format_duration(seconds)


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
    """Check the chosen level, generate the quiz and start the game.

    Generating can take a few seconds (longer if Groq is rate-limiting and
    the game has to wait); the level page shows a "Generating..." message
    meanwhile.
    """
    if "topic" not in session:
        return redirect(url_for("game.topic"))
    chosen = request.form.get("level", "").strip().lower()
    if chosen not in LEVELS:
        return _render_level_page(error="Please choose Easy, Medium or Hard.", status=400)
    session["level"] = chosen
    return _start_game(session["topic"], chosen)


def _start_game(topic: str, level: str):
    """Generate a quiz, store a new game and send the player to the first question.

    generate_quiz() falls back to the question bank if the AI fails, so the
    only error left is a broken fallback file, which gets a friendly page.

    Args:
        topic: The cleaned topic from the session.
        level: The difficulty key.
    """
    try:
        quiz = generate_quiz(topic, level)
    except (ValueError, QuizGenerationError):
        logger.exception("Couldn't create a quiz for topic=%r level=%r", topic, level)
        return _message(
            "We couldn't make your quiz",
            "Something went wrong while making your questions. Please try again in a moment.",
            url_for("game.level"), "Try again", status=503,
        )
    games.delete(session.get("game_id"))  # one game per player at a time
    game = games.create(quiz, requested_topic=topic)
    session["game_id"] = game.id
    return redirect(url_for("game.quiz"))


def _current_game() -> Game | None:
    """The player's game, found by the ID in their session (None if missing or expired)."""
    return games.get(session.get("game_id"))


def _message(title: str, message: str, link_url: str, link_text: str, status: int = 200, step: int | None = None):
    """Show a simple page with a heading, a sentence and one button."""
    return render_template(
        "message.html", step=step, title=title, message=message, link_url=link_url, link_text=link_text
    ), status


def _game_ended():
    """The page shown when there's no game to continue (expired, or never started)."""
    return _message(
        "This game has ended",
        "Games are cleared after a while, or when the server restarts. Start a new one whenever you're ready!",
        url_for("game.topic"), "Start a new game", status=404,
    )


def _form_int(name: str) -> int | None:
    """Read a whole number from the submitted form, or None if it's missing or not a number."""
    try:
        return int(request.form.get(name, ""))
    except ValueError:
        return None


def _progress(game: Game) -> int:
    """Percentage of the quiz done, counting the question on screen once it's answered."""
    return round(100 * (game.current + (1 if game.is_revealed else 0)) / game.total)


def _feedback_context(game: Game) -> dict:
    """Everything _answered.html needs to show the feedback for the question on screen."""
    q = game.question
    chosen = game.answers[game.current]
    return {
        "question": q,
        "index": game.current,
        "chosen": None if chosen == NO_ANSWER else chosen,
        "correct": q.answer_index,
        "is_right": chosen == q.answer_index,
        "timed_out": chosen == NO_ANSWER,
        "streak": game.streak,
        "is_last": game.current == game.total - 1,
    }


@bp.get("/quiz")
def quiz():
    """Show the current question with its timer, or its feedback once it's been answered.

    The correct answer is only sent to the browser after the player has
    answered, so it can't be found in the page source beforehand. If the
    question's time ran out while the player was away, it's marked as
    "time's up" first.
    """
    game = _current_game()
    if game is None:
        return _game_ended()
    if game.is_finished:
        return redirect(url_for("game.results"))
    game.expire_if_overdue()

    context = {
        "step": 3,
        "game": game,
        "question": game.question,
        "index": game.current,
        "number": game.current + 1,
        "total": game.total,
        "progress": _progress(game),
        "revealed": game.is_revealed,
        "level_name": game.quiz.level.capitalize(),
        "time_limit": game.time_limit,
        "seconds_left": game.seconds_left,
    }
    if game.is_revealed:
        context.update(_feedback_context(game))
    return render_template("quiz.html", **context)


@bp.post("/quiz/answer")
def answer():
    """Record the player's answer, then show its feedback.

    Answers for the wrong question (e.g. after pressing back) or a second
    answer to the same question are ignored; the player just sees their
    current question again.
    """
    game = _current_game()
    if game is None:
        return _game_ended()
    question_index, choice = _form_int("question"), _form_int("choice")
    if question_index is not None and choice is not None:
        game.answer(question_index, choice)
    return redirect(url_for("game.quiz"))


@bp.post("/api/answer")
def api_answer():
    """The JavaScript version of answering: takes JSON, returns the feedback.

    Expects {"question": <number>, "choice": <option index, or -1 when the
    timer ran out>}. Returns the feedback as ready-made HTML (from the same
    _answered.html the normal page uses) plus the new score and progress.
    The same checks as the form version apply: a stale or repeated answer
    isn't recorded.

    Responses:
        200 with the feedback; 400 for malformed data; 404 if the game has
        ended; 409 if the answer was for a question that isn't on screen.
        Error responses include a "redirect" address for the page to go to.
    """
    game = _current_game()
    if game is None:
        return jsonify(error="This game has ended.", redirect=url_for("game.topic")), 404

    data = request.get_json(silent=True) or {}
    question_index, choice = data.get("question"), data.get("choice")
    if type(question_index) is not int or type(choice) is not int:  # rejects True/False too
        return jsonify(error="Send whole numbers for question and choice.", redirect=url_for("game.quiz")), 400

    game.expire_if_overdue()
    recorded = game.answer(question_index, choice)
    # A repeat (e.g. a double-click) or a time-out just now still gets the feedback.
    already_shown = game.is_revealed and question_index == game.current and not game.is_finished
    if not (recorded or already_shown):
        return jsonify(error="That question isn't on screen any more.", redirect=url_for("game.quiz")), 409

    return jsonify(
        html=render_template("_answered.html", **_feedback_context(game)),
        score=game.score,
        answered=len(game.answers),
        progress=_progress(game),
    )


@bp.post("/quiz/next")
def next_question():
    """Move on from an answered question, to the next one or to the results."""
    game = _current_game()
    if game is None:
        return _game_ended()
    question_index = _form_int("question")
    if question_index is not None:
        game.advance(question_index)
    if game.is_finished:
        return redirect(url_for("game.results"))
    return redirect(url_for("game.quiz"))


@bp.get("/results")
def results():
    """Show the score, win or lose, and a review of every question.

    A player who hasn't answered every question is sent back to the quiz.
    """
    game = _current_game()
    if game is None:
        return _game_ended()
    if not game.all_answered:
        return redirect(url_for("game.quiz"))
    return render_template(
        "results.html",
        step=4,
        game=game,
        score=game.score,
        total=game.total,
        needed=game.needed,
        percent=round(100 * game.score / game.total),
        won=game.won,
        review=game.review(),
        level_name=game.quiz.level.capitalize(),
        total_time=game.total_time,
        best_streak=game.best_streak,
    )


@bp.post("/play-again")
def play_again():
    """Start a new game with the same topic and level (new questions)."""
    if "topic" not in session or "level" not in session:
        return redirect(url_for("game.topic"))
    return _start_game(session["topic"], session["level"])


@bp.get("/health")
def health():
    """A tiny check that the server is up, used by Docker's HEALTHCHECK.

    It doesn't call Groq, so it stays fast and uses none of the AI allowance.
    """
    return jsonify(status="ok")


@bp.app_errorhandler(404)
def not_found(error):
    """Friendly page for an address that doesn't exist."""
    return _message("Page not found", "We couldn't find that page.", url_for("game.topic"), "Go to the start", 404)


@bp.app_errorhandler(500)
def server_error(error):
    """Friendly page instead of a traceback when something unexpected breaks."""
    return _message(
        "Something went wrong", "Sorry, something broke on our side. Please try again.",
        url_for("game.topic"), "Go to the start", 500,
    )
