"""Plays the game through the web pages: quiz, feedback, results, play again and errors.

Generation is faked (see conftest.py): the correct answer is always option 0.
"""
import pytest

from app.errors import QuizGenerationError
from app.game_state import NO_ANSWER, games


def start(client, level="easy", topic="Volcanoes"):
    client.post("/topic", data={"topic": topic})
    return client.post("/level", data={"level": level})


def answer(client, question, choice):
    return client.post("/quiz/answer", data={"question": question, "choice": choice})


def next_question(client, question):
    return client.post("/quiz/next", data={"question": question})


def play(client, choices):
    """Answer every question with the given choices, clicking Next after each."""
    for i, choice in enumerate(choices):
        answer(client, i, choice)
        next_question(client, i)


def page(client, url="/quiz"):
    return client.get(url).get_data(as_text=True)


def current_game(client):
    with client.session_transaction() as session:
        return games.get(session.get("game_id"))


# ---- the quiz page -------------------------------------------------------


def test_first_question_is_shown(client):
    start(client)
    html = page(client)
    assert "Which gas do plants absorb in experiment number 0?" in html
    assert "Question 1 of 5" in html
    assert html.count('name="choice"') == 4


def test_answer_is_not_in_the_page_before_answering(client):
    start(client)
    html = page(client)
    assert "is-correct" not in html and "Correct answer" not in html and "answer_index" not in html


def test_right_answer_feedback(client):
    start(client)
    response = answer(client, 0, 0)
    assert response.headers["Location"] == "/quiz"
    html = page(client)
    assert "Correct! 🎉" in html and "✓ Your answer" in html
    assert "Plants take in carbon dioxide" in html  # the explanation
    assert "Next question" in html and 'name="choice"' not in html


def test_wrong_answer_feedback_shows_the_right_one(client):
    start(client)
    answer(client, 0, 2)
    html = page(client)
    assert "Not quite." in html
    assert "✗ Your answer" in html and "✓ Correct answer" in html


def test_next_moves_on(client):
    start(client)
    answer(client, 0, 0)
    next_question(client, 0)
    html = page(client)
    assert "Question 2 of 5" in html and "experiment number 1" in html
    assert '<span id="score">1</span> of <span id="answered">1</span>' in html


def test_last_question_says_see_results(client):
    start(client)
    play(client, [0, 0, 0, 0])
    answer(client, 4, 0)
    assert "See results" in page(client)


def test_fallback_notice(client, fake_generator):
    fake_generator.source = "fallback"
    start(client, topic="Volcanoes")
    html = page(client)
    assert "make a quiz about <strong>Volcanoes</strong>" in html
    assert "<strong>General Knowledge</strong>" in html


def test_no_fallback_notice_for_ai_quizzes(client):
    start(client)
    assert "question bank" not in page(client)


# ---- no cheating, nothing breaks -----------------------------------------


def test_answering_twice_is_ignored(client):
    start(client)
    answer(client, 0, 1)
    answer(client, 0, 0)  # trying to change to the right answer
    assert current_game(client).answers == [1]


def test_going_back_to_answer_an_old_question_is_ignored(client):
    start(client)
    play(client, [1])
    answer(client, 0, 0)  # an old form for question 0, e.g. after pressing back
    game = current_game(client)
    assert game.answers == [1] and game.current == 1


def test_skipping_ahead_is_ignored(client):
    start(client)
    answer(client, 3, 0)
    next_question(client, 0)  # Next without answering
    game = current_game(client)
    assert game.answers == [] and game.current == 0


@pytest.mark.parametrize("data", [{"question": "0", "choice": "9"}, {"question": "x", "choice": "0"}, {}])
def test_bad_form_data_is_ignored(client, data):
    start(client)
    response = client.post("/quiz/answer", data=data)
    assert response.status_code == 302
    assert current_game(client).answers == []


def test_double_click_on_next_does_not_skip(client):
    start(client)
    answer(client, 0, 0)
    next_question(client, 0)
    next_question(client, 0)
    assert current_game(client).current == 1


def test_session_cookie_holds_no_answers(client):
    start(client)
    with client.session_transaction() as session:
        assert set(session.keys()) == {"topic", "level", "game_id"}


# ---- results -------------------------------------------------------------


def test_results_before_finishing_go_back_to_the_quiz(client):
    start(client)
    play(client, [0, 0])
    assert client.get("/results").headers["Location"] == "/quiz"


def test_quiz_after_finishing_goes_to_results(client):
    start(client)
    play(client, [0] * 5)
    assert client.get("/quiz").headers["Location"] == "/results"


def test_winning(client):
    start(client)
    play(client, [0, 0, 0, 1, 1])  # 3 of 5: exactly the pass mark
    html = page(client, "/results")
    assert "You win!" in html and "<strong>3</strong> of 5 correct (60%)" in html
    assert "You needed 3 to win" in html


def test_losing(client):
    start(client)
    play(client, [0, 0, 1, 1, 1])
    html = page(client, "/results")
    assert "Not this time" in html and "<strong>2</strong> of 5" in html


def test_review_lists_every_question(client):
    start(client)
    play(client, [0, 1, 0, 0, 0])
    html = page(client, "/results")
    assert html.count('class="review-item') == 5
    assert "Correct answer: <strong>Carbon dioxide 1</strong>" in html


def test_play_again_starts_a_new_game_with_the_same_choices(client, fake_generator):
    start(client, level="medium", topic="Volcanoes")
    old = current_game(client)
    play(client, [0] * 8)
    response = client.post("/play-again")
    assert response.headers["Location"] == "/quiz"
    new = current_game(client)
    assert new is not old and new.answers == [] and new.quiz.level == "medium"
    assert fake_generator.calls[-1] == ("Volcanoes", "medium")
    assert games.get(old.id) is None  # the old game was removed


def test_play_again_without_choices_goes_to_start(client):
    assert client.post("/play-again").headers["Location"] == "/"


# ---- errors --------------------------------------------------------------


@pytest.mark.parametrize("method, url", [("get", "/quiz"), ("get", "/results"), ("post", "/quiz/answer"), ("post", "/quiz/next")])
def test_no_game_shows_game_ended(client, method, url):
    response = getattr(client, method)(url)
    assert response.status_code == 404
    assert "This game has ended" in response.get_data(as_text=True)


def test_expired_game_shows_game_ended(client, monkeypatch):
    start(client)
    expiry = current_game(client).created_at + games.max_age + 1  # read before changing the clock
    monkeypatch.setattr(games, "clock", lambda: expiry)
    assert "This game has ended" in page(client)


def test_generation_failure_shows_friendly_page(client, fake_generator):
    fake_generator.error = QuizGenerationError("fallback file broken")
    response = start(client)
    assert response.status_code == 503
    assert "make your quiz" in response.get_data(as_text=True)


def test_unknown_page(client):
    response = client.get("/no-such-page")
    assert response.status_code == 404 and "Page not found" in response.get_data(as_text=True)


# ---- Phase 4: timer ------------------------------------------------------


def run_clock_forward(client, monkeypatch, seconds):
    """Make the current game think `seconds` have passed."""
    game = current_game(client)
    future = game.clock() + seconds
    monkeypatch.setattr(game, "clock", lambda: future)


def test_quiz_page_has_the_timer_and_script(client):
    start(client)
    html = page(client)
    assert 'data-time-limit="30"' in html and 'id="timer-seconds">30<' in html
    assert "quiz.js" in html and "press 1–4 or A–D" in html


def test_timer_is_hidden_after_answering(client):
    start(client)
    answer(client, 0, 0)
    assert 'id="timer" data-seconds-left="0.0" data-time-limit="30"\n     hidden' in page(client)


def test_running_out_of_time_shows_times_up(client, monkeypatch):
    start(client)
    run_clock_forward(client, monkeypatch, 60)
    html = page(client)  # e.g. the player comes back after the time ran out
    assert "⏰ Time's up!" in html and "✓ Correct answer" in html
    assert current_game(client).answers == [NO_ANSWER]


def test_late_form_answer_is_times_up(client, monkeypatch):
    start(client)
    run_clock_forward(client, monkeypatch, 60)
    answer(client, 0, 0)  # right answer, too late
    assert current_game(client).answers == [NO_ANSWER]
    assert "Time's up!" in page(client)


def test_results_show_time_and_timeouts(client, monkeypatch):
    start(client)
    play(client, [0, 0, 0, 0])
    run_clock_forward(client, monkeypatch, 60)
    page(client)  # question 5 runs out of time
    next_question(client, 4)
    html = page(client, "/results")
    assert "⏱ Answered in" in html and "none, time ran out" in html
    assert "🔥 Best streak: 4 in a row" in html


# ---- Phase 4: streaks and confetti ---------------------------------------


def test_streak_shown_after_two_right(client):
    start(client)
    answer(client, 0, 0)
    assert "in a row" not in page(client)
    next_question(client, 0)
    answer(client, 1, 0)
    assert "🔥 2 in a row!" in page(client)


def test_confetti_only_when_winning(client):
    start(client)
    play(client, [0] * 5)
    assert 'class="confetti"' in page(client, "/results")
    client.post("/play-again")
    play(client, [1] * 5)
    assert 'class="confetti"' not in page(client, "/results")


# ---- Phase 4: answering without reloading (/api/answer) ------------------


def api_answer(client, question, choice):
    return client.post("/api/answer", json={"question": question, "choice": choice})


def test_api_answer_returns_feedback(client):
    start(client)
    response = api_answer(client, 0, 0)
    data = response.get_json()
    assert response.status_code == 200
    assert "Correct! 🎉" in data["html"] and "Next question" in data["html"]
    assert data["score"] == 1 and data["answered"] == 1 and data["progress"] == 20
    assert current_game(client).answers == [0]


def test_api_wrong_answer(client):
    start(client)
    data = api_answer(client, 0, 3).get_json()
    assert "Not quite." in data["html"] and "✓ Correct answer" in data["html"] and data["score"] == 0


def test_api_and_form_give_the_same_feedback(client):
    start(client)
    html = api_answer(client, 0, 2).get_json()["html"]
    assert html.strip() in page(client)


def test_api_timer_ran_out(client):
    start(client)
    data = api_answer(client, 0, NO_ANSWER).get_json()
    assert "Time's up!" in data["html"]


def test_api_double_click_returns_feedback_again(client):
    start(client)
    api_answer(client, 0, 1)
    response = api_answer(client, 0, 0)  # second click, trying to change the answer
    assert response.status_code == 200 and "Not quite." in response.get_json()["html"]
    assert current_game(client).answers == [1]


def test_api_stale_question(client):
    start(client)
    play(client, [0])
    response = api_answer(client, 0, 0)
    assert response.status_code == 409 and response.get_json()["redirect"] == "/quiz"


@pytest.mark.parametrize("body", [{}, {"question": "0", "choice": 1}, {"question": 0, "choice": True}, {"question": 0}])
def test_api_rejects_bad_data(client, body):
    start(client)
    response = client.post("/api/answer", json=body)
    assert response.status_code == 400
    assert current_game(client).answers == []


def test_api_without_a_game(client):
    response = api_answer(client, 0, 0)
    assert response.status_code == 404 and response.get_json()["redirect"] == "/"


def test_api_late_answer_is_times_up(client, monkeypatch):
    start(client)
    run_clock_forward(client, monkeypatch, 60)
    data = api_answer(client, 0, 0).get_json()
    assert "Time's up!" in data["html"] and data["score"] == 0
