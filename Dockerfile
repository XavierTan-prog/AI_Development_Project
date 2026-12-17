# PromptPop's Docker image: Python, the pinned libraries and the app, run by gunicorn.
# Build and start it with:  docker compose up --build

# Same Python version as the project's .venv (3.15), in the small "slim" Debian variant.
FROM python:3.15-slim

# Don't write .pyc files into the image; print logs straight away instead of buffering them.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install the libraries first, in their own step. Docker reuses this step's result on
# later builds as long as requirements.txt hasn't changed, so rebuilds take seconds.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Then the app itself (.dockerignore keeps .env, logs, tests and other local files out).
COPY app ./app
COPY scripts ./scripts

# Run as an ordinary user rather than root, so a bug in the app can't change the system.
# The logs folder is created here and owned by that user so the attempt log can be written.
RUN useradd --create-home promptpop && mkdir -p /app/logs && chown promptpop /app/logs
USER promptpop

EXPOSE 5000

# Docker calls /health every 30 seconds; three failures in a row mark the container "unhealthy".
# The slim image has no curl, so Python itself makes the request.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4)"

# gunicorn, a production web server, instead of Flask's development server.
#   --workers 1   ONE process, because games are kept in that process's memory
#                 (app/game_state.py). With more processes a player's answer could
#                 reach one that doesn't know their game.
#   --threads 8   up to 8 requests handled at once within that one process.
#   --timeout 180 making a quiz can take a while if Groq makes us wait and retry.
#   0.0.0.0       listen on every network address, so it can be reached from outside
#                 the container (127.0.0.1 would only be reachable from inside it).
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--threads", "8", "--timeout", "180", \
     "--access-logfile", "-", "app:create_app()"]
