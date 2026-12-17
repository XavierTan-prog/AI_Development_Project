"""Browser tests for the quiz page's JavaScript (timer, no-reload answers, keyboard).

These drive a real Chromium browser with Playwright. They're optional: if
Playwright isn't installed they're skipped. To run them:
    pip install playwright
    python -m playwright install chromium
    pytest tests/test_browser.py
"""
import threading

import pytest

sync_api = pytest.importorskip("playwright.sync_api")

from werkzeug.serving import make_server  # noqa: E402

from app import config  # noqa: E402
from app.config import LEVELS  # noqa: E402


@pytest.fixture
def live_url(fake_generator):
    """Runs the game on a free local port in a background thread (quiz generation is faked)."""
    from app import create_app
    from app.game_state import games

    app = create_app({"TESTING": True, "SECRET_KEY": "test-secret"})
    server = make_server("127.0.0.1", 0, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    games.clear()


@pytest.fixture
def browser():
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as err:  # Playwright installed but no browser downloaded
            pytest.skip(f"No Chromium for Playwright: {err}")
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    page = browser.new_page()
    page.set_default_timeout(5000)
    return page


def start_quiz(page, live_url, level="easy"):
    page.goto(live_url)
    page.click("button[value=Science]")
    page.click(f"button[value={level}]")
    page.wait_for_url("**/quiz")


def test_answering_does_not_reload_the_page(page, live_url):
    start_quiz(page, live_url)
    page.evaluate("window.notReloaded = true")
    page.click("button[name=choice][value='0']")  # option 0 is always right in the fake quiz
    page.wait_for_selector("text=Correct! 🎉")
    assert page.evaluate("window.notReloaded") is True
    assert page.text_content("#score") == "1" and page.is_hidden("#timer")


def test_wrong_answer_shows_the_right_one(page, live_url):
    start_quiz(page, live_url)
    page.click("button[name=choice][value='2']")
    page.wait_for_selector("text=Not quite.")
    assert page.locator(".option.is-wrong").count() == 1
    assert page.locator(".option.is-correct").count() == 1


def test_keyboard_shortcuts(page, live_url):
    start_quiz(page, live_url)
    page.keyboard.press("a")  # A = first option
    page.wait_for_selector("text=Correct! 🎉")
    page.keyboard.press("Enter")
    page.wait_for_selector("text=Question 2 of 5")
    page.keyboard.press("2")
    page.wait_for_selector("text=Not quite.")


def test_timer_counts_down_and_runs_out(page, live_url, monkeypatch):
    monkeypatch.setitem(LEVELS["easy"], "seconds_per_question", 2)
    start_quiz(page, live_url)
    page.wait_for_selector("text=⏰ Time's up!", timeout=6000)
    assert page.locator(".option.is-correct").count() == 1
    assert page.text_content("#answered") == "1" and page.text_content("#score") == "0"


def test_whole_game_by_keyboard_ends_with_confetti(page, live_url):
    start_quiz(page, live_url)
    for number in range(1, 6):
        page.wait_for_selector(f"text=Question {number} of 5")
        page.keyboard.press("1")
        page.wait_for_selector("#next-button")
        page.keyboard.press("Enter")
    page.wait_for_url("**/results")
    assert page.is_visible("text=You win!") and page.locator(".confetti span").count() == 36


def test_game_still_works_without_javascript(browser, live_url):
    context = browser.new_context(java_script_enabled=False)
    page = context.new_page()
    start_quiz(page, live_url)
    page.click("button[name=choice][value='0']")
    page.wait_for_selector("text=Correct! 🎉")
    page.click("#next-button")
    page.wait_for_selector("text=Question 2 of 5")
    context.close()


@pytest.mark.parametrize("motion", ["no-preference", "reduce"])
def test_loading_spinner_turns_even_with_reduced_motion(browser, live_url, motion):
    page = browser.new_page(reduced_motion=motion)
    page.goto(live_url)
    page.click("button[value=Science]")
    # Let loading.js show the spinner, but stop the form actually submitting.
    page.evaluate("document.querySelector('form.generates-quiz').addEventListener('submit', e => e.preventDefault())")
    page.click("button[value=easy]")
    page.wait_for_selector(".spinner", state="visible")
    first = page.eval_on_selector(".spinner", "e => getComputedStyle(e).transform")
    page.wait_for_timeout(300)
    assert page.eval_on_selector(".spinner", "e => getComputedStyle(e).transform") != first


@pytest.mark.parametrize("respect, expected", [(False, "shake"), (True, "none")])
def test_effects_with_reduced_motion_follow_the_setting(browser, live_url, monkeypatch, respect, expected):
    monkeypatch.setattr(config, "RESPECT_REDUCED_MOTION", respect)
    page = browser.new_page(reduced_motion="reduce")  # the player's computer asks for less motion
    start_quiz(page, live_url)
    page.click("button[name=choice][value='2']")  # a wrong answer shakes
    page.wait_for_selector(".option.is-wrong")
    assert page.eval_on_selector(".option.is-wrong", "e => getComputedStyle(e).animationName") == expected
