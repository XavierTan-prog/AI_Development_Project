from pathlib import Path

# "guidance" goes into the AI prompt; "description" is shown to players on the level page;
# "seconds_per_question" is the timer for each question; "max_completion_tokens" caps the
# length of the AI's reply (Groq may count the cap against the per-minute limit, so keep it
# close to what a quiz really needs: about 200 tokens a question, plus room to spare).
LEVELS = {
    "easy": {
        "num_questions": 5, "pass_mark": 0.6, "seconds_per_question": 30, "max_completion_tokens": 1200,
        "guidance": "basic recall of well-known facts",
        "description": "A warm-up on the basics",
    },
    "medium": {
        "num_questions": 8, "pass_mark": 0.7, "seconds_per_question": 25, "max_completion_tokens": 1800,
        "guidance": "understanding and simple application",
        "description": "You'll need to understand it, not just remember it",
    },
    "hard": {
        "num_questions": 10, "pass_mark": 0.8, "seconds_per_question": 20, "max_completion_tokens": 2400,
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
# How much the model "thinks" before answering: "none", "default", "low", "medium" or "high".
# "none" uses no reasoning tokens. Higher settings may give more accurate answers but use more
# tokens, so raise the max_completion_tokens above too. Set to None to leave it to Groq.
REASONING_EFFORT = "low"

# Game effects (the pop, shake and slide-in on answers, the confetti, the timer's smooth colour change).
# False: they always play. True: they're switched off for players whose computer asks for
# reduced motion (e.g. Windows "Animation effects" turned off). The loading spinner keeps
# turning either way, because it shows the game is still working.
RESPECT_REDUCED_MOTION = False

# Groq's limits for the model (from console.groq.com/docs/rate-limits for qwen/qwen3.8-27b;
# check console.groq.com/settings/limits for your account). Only used by scripts/summarise_logs.py.
GROQ_LIMITS = {"requests_per_day": 100, "tokens_per_day": 200_000, "tokens_per_minute": 8_000}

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
