"""Tests for app/routes.py: the topic and level pages, using Flask's test client.
(The client fixture is in conftest.py; it fakes quiz generation.)"""
import pytest

from app import config
from app.config import LEVELS, PRESET_TOPICS
from app.game_state import needed_to_pass


def choose_topic(client, topic="Volcanoes"):
    return client.post("/topic", data={"topic": topic})


# ---- needed_to_pass ------------------------------------------------------


@pytest.mark.parametrize("level, needed", [("easy", 3), ("medium", 6), ("hard", 8)])
def test_needed_to_pass(level, needed):
    assert needed_to_pass(level) == needed


# ---- topic page ----------------------------------------------------------


def test_topic_page_lists_every_preset(client):
    page = client.get("/").get_data(as_text=True)
    for name in PRESET_TOPICS:
        assert f'value="{name}"' in page
    assert 'name="topic"' in page and "PromptPop" in page


@pytest.mark.parametrize("topic", ["Science", "  Volcanoes  ", "C++ basics"])
def test_good_topic_is_saved_and_goes_to_level(client, topic):
    response = choose_topic(client, topic)
    assert response.status_code == 302 and response.headers["Location"] == "/level"
    with client.session_transaction() as session:
        assert session["topic"] == " ".join(topic.split())


@pytest.mark.parametrize(
    "topic, message",
    [("", "enter a topic"), ("a" * 60, "50 characters"), ("<script>alert(1)</script>", "can only contain")],
)
def test_bad_topic_shows_error_and_keeps_text(client, topic, message):
    response = choose_topic(client, topic)
    page = response.get_data(as_text=True)
    assert response.status_code == 400
    assert message in page
    with client.session_transaction() as session:
        assert "topic" not in session


def test_typed_text_is_escaped_not_run(client):
    page = choose_topic(client, "<script>alert(1)</script>").get_data(as_text=True)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;" in page


def test_nothing_is_selected_when_coming_back_to_topic(client):
    choose_topic(client, "History")
    page = client.get("/").get_data(as_text=True)
    assert "selected" not in page


def test_custom_box_is_empty_when_coming_back_to_topic(client):
    choose_topic(client, "Volcanoes")
    assert 'value="Volcanoes"' not in client.get("/").get_data(as_text=True)


# ---- level page ----------------------------------------------------------


def test_level_page_needs_a_topic_first(client):
    response = client.get("/level")
    assert response.status_code == 302 and response.headers["Location"] == "/"


def test_level_page_shows_topic_and_each_level(client):
    choose_topic(client, "Volcanoes")
    page = client.get("/level").get_data(as_text=True)
    assert "Volcanoes" in page
    for key, cfg in LEVELS.items():
        assert f'value="{key}"' in page
        assert f"Win with {needed_to_pass(key)} of {cfg['num_questions']} correct" in page


def test_nothing_is_selected_when_coming_back_to_level(client):
    choose_topic(client)
    client.post("/level", data={"level": "hard"})
    assert "selected" not in client.get("/level").get_data(as_text=True)


@pytest.mark.parametrize("level", ["easy", "Medium", "HARD"])
def test_good_level_starts_a_game(client, fake_generator, level):
    choose_topic(client, "Volcanoes")
    response = client.post("/level", data={"level": level})
    assert response.status_code == 302 and response.headers["Location"] == "/quiz"
    assert fake_generator.calls == [("Volcanoes", level.lower())]
    with client.session_transaction() as session:
        assert session["level"] == level.lower()
        assert session["game_id"]


def test_level_page_shows_generating_message_support(client):
    choose_topic(client)
    page = client.get("/level").get_data(as_text=True)
    assert "generates-quiz" in page and "loading.js" in page and "Generating your quiz" in page


@pytest.mark.parametrize("level", ["", "expert", "1"])
def test_bad_level_shows_error(client, level):
    choose_topic(client)
    response = client.post("/level", data={"level": level})
    assert response.status_code == 400
    assert "Please choose Easy, Medium or Hard" in response.get_data(as_text=True)


def test_choosing_a_level_without_a_topic_goes_back(client):
    response = client.post("/level", data={"level": "easy"})
    assert response.status_code == 302 and response.headers["Location"] == "/"


# ---- reduced-motion switch -------------------------------------------------


def test_effects_play_for_everyone_by_default(client, monkeypatch):
    monkeypatch.setattr(config, "RESPECT_REDUCED_MOTION", False)
    assert "<body>" in client.get("/").get_data(as_text=True)


def test_reduced_motion_can_be_respected(client, monkeypatch):
    monkeypatch.setattr(config, "RESPECT_REDUCED_MOTION", True)
    assert '<body class="respect-reduced-motion">' in client.get("/").get_data(as_text=True)


# ---- health check (used by Docker) ---------------------------------------


def test_health_check(client, fake_generator):
    response = client.get("/health")
    assert response.status_code == 200 and response.get_json() == {"status": "ok"}
    assert fake_generator.calls == []  # never touches the AI
