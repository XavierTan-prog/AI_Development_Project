from pathlib import Path

# "guidance" goes into the AI prompt; "description" is shown to players on the level page;
# "seconds_per_question" is the timer for each question.
LEVELS = {
    "easy": {
        "num_questions": 5, "pass_mark": 0.6, "seconds_per_question": 30,
        "guidance": "basic recall of well-known facts",
        "description": "A warm-up on the basics",
    },
    "medium": {
        "num_questions": 8, "pass_mark": 0.7, "seconds_per_question": 25,
        "guidance": "understanding and simple application",
        "description": "You'll need to understand it, not just remember it",
    },
    "hard": {
        "num_questions": 10, "pass_mark": 0.8, "seconds_per_question": 20,
        "guidance": "multi-step reasoning with plausible distractors",
        "description": "Tricky questions with convincing wrong answers",
    },
}
PRESET_TOPICS = ["Mathematics", "Science", "History", "Geography", "Programming"]
MAX_TOPIC_LENGTH = 50

# Reliability settings for the AI call (Phase 2)
MAX_ATTEMPTS = 3        # total tries per quiz: the first try plus up to 2 retries
MAX_RETRY_WAIT = 30     # seconds; if Groq asks us to wait longer than this, give up instead
BACKOFF_BASE = 1.0      # seconds; waits grow 1s, 2s, 4s... when Groq gives no wait time
REQUEST_TIMEOUT = 60    # seconds before a single Groq request counts as failed
TEMPERATURE = 0.7       # higher = more varied quizzes between rounds, lower = more predictable

# Fallback question bank (Phase 2): used when the AI can't produce a quiz.
# Custom topics with no pool of their own use the general pool.
FALLBACK_GENERAL_TOPIC = "General Knowledge"

# Attempt log (Phase 2): one JSON line per AI attempt and per finished quiz.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_FILE = PROJECT_ROOT / "logs" / "quiz_attempts.jsonl"
LOG_REPLY_CHARS = 2000  # how much of a rejected AI reply to keep in the log

# Games in progress (Phase 3): kept in memory on the server.
GAME_MAX_AGE_SECONDS = 2 * 60 * 60  # unfinished games are removed after 2 hours
MAX_GAMES = 500                     # the oldest games are removed beyond this many
TIMER_GRACE_SECONDS = 2             # extra time allowed for a slow connection before an answer counts as late
