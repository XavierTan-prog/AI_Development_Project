from pathlib import Path

# "guidance" goes into the AI prompt; "description" is shown to players on the level page;
# "seconds_per_question" is the timer for each question; "max_completion_tokens" caps the
# length of the AI's reply, so a rambling reply is cut off instead of running on (a cut-off
# reply is retried with a request to be shorter). Groq counts the tokens the AI actually
# writes against your limits, not this cap. A quiz needs about 200 tokens a question.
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
ATTEMPTS_PER_MODEL = 2  # tries per AI model before moving on to the next model in the list
MAX_RETRY_WAIT = 30     # seconds; if Groq asks us to wait longer than this, give up instead
BACKOFF_BASE = 1.0      # seconds; waits grow 1s, 2s, 4s... when Groq gives no wait time
REQUEST_TIMEOUT = 60    # seconds before a single Groq request counts as failed
TEMPERATURE = 0.7       # higher = more varied quizzes between rounds, lower = more predictable

# AI models (see app/model_roster.py). The game tries GROQ_MODEL from .env first, then the
# backups in order, switching when a model is rate-limited (429), rejects the request
# because of the model (400/403/404), or fails ATTEMPTS_PER_MODEL times. Groq counts its
# limits separately for each model, so a backup has its own allowance. List the backups
# in .env as GROQ_BACKUP_MODELS (comma-separated); if it isn't set, these are used.
# Set GROQ_BACKUP_MODELS= (empty) in .env to use no backups.
DEFAULT_BACKUP_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]

# After a 429, a model rests (is skipped by new quizzes) for as long as Groq asked us to
# wait, or this many seconds if it didn't say. Groq's limits are per minute, hence 60.
MODEL_REST_SECONDS = 60

# Extra request settings for each model, sent as they are. Models accept different ones,
# and a rejected setting fails the request (the game then switches to the next model).
# What testing on this account showed:
#   - openai/gpt-oss-120b rejected reasoning_effort "none" (400: must be "low", "medium"
#     or "high"), and worked with "low" plus reasoning_format "hidden" (Groq's docs suggest
#     include_reasoning False for GPT-OSS instead, but "hidden" is what's been proven here).
#   - qwen/qwen3.8-27b accepted "none" (no reasoning). Groq's docs list "none", "default",
#     "low", "medium" and "high" for it, and say JSON mode needs reasoning_format "hidden"
#     or "parsed" when reasoning is on.
# Reasoning tokens count towards the per-minute output limit (see GROQ_LIMITS): "low" added
# only about 15-35 tokens a quiz in testing. A model not listed here gets no extra settings,
# the safest choice for a model whose settings aren't known.
MODEL_SETTINGS = {
    "qwen/qwen3.8-27b": {"reasoning_effort": "low", "reasoning_format": "hidden"},
    "openai/gpt-oss-20b": {"reasoning_effort": "low", "reasoning_format": "hidden"},
    "openai/gpt-oss-120b": {"reasoning_effort": "low", "reasoning_format": "hidden"},
}

# Game effects (the pop, shake and slide-in on answers, the confetti, the timer's smooth colour change).
# False: they always play. True: they're switched off for players whose computer asks for
# reduced motion (e.g. Windows "Animation effects" turned off). The loading spinner keeps
# turning either way, because it shows the game is still working.
RESPECT_REDUCED_MOTION = False

# Groq's limits for your account, per model, shown by scripts/summarise_logs.py. The game
# itself doesn't use them. output_tokens_per_minute (1,000) is the limit this account
# actually hits on qwen/qwen3.8-27b: it was reported in Groq's own 429 messages. The others
# come from Groq's public table and may differ for your account: check them on
# console.groq.com/settings/limits (hover over TPM to see the "in / out" split). Each model
# has its own allowance of these.
GROQ_LIMITS = {
    "output_tokens_per_minute": 1_000,
    "tokens_per_minute": 8_000,
    "requests_per_day": 100,
    "tokens_per_day": 200_000,
}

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
