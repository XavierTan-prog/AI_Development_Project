LEVELS = {
    "easy":   {"num_questions": 5,  "pass_mark": 0.6, "guidance": "basic recall of well-known facts"},
    "medium": {"num_questions": 8,  "pass_mark": 0.7, "guidance": "understanding and simple application"},
    "hard":   {"num_questions": 10, "pass_mark": 0.8, "guidance": "multi-step reasoning with plausible distractors"},
}
PRESET_TOPICS = ["Mathematics", "Science", "History", "Geography", "Programming"]
MAX_TOPIC_LENGTH = 50

# Reliability settings for the AI call (Phase 2)
MAX_ATTEMPTS = 3        # total tries per quiz: the first try plus up to 2 retries
MAX_RETRY_WAIT = 30     # seconds; if Groq asks us to wait longer than this, give up instead
BACKOFF_BASE = 1.0      # seconds; waits grow 1s, 2s, 4s... when Groq gives no wait time
REQUEST_TIMEOUT = 60    # seconds before a single Groq request counts as failed

# Fallback question bank (Phase 2): used when the AI can't produce a quiz.
# Custom topics with no pool of their own use the general pool.
FALLBACK_GENERAL_TOPIC = "General Knowledge"
