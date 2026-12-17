import os
import secrets

from dotenv import load_dotenv
from flask import Flask


def create_app(test_config: dict | None = None) -> Flask:
    """Application factory: Flask's CLI finds this automatically.

    Loads settings from .env, sets the secret key that signs the session
    cookie, and registers the game's pages from routes.py.

    Args:
        test_config: Extra Flask settings for tests, e.g. {"TESTING": True}.

    Returns:
        The configured Flask app.
    """
    load_dotenv()
    app = Flask(__name__)

    secret_key = (test_config or {}).get("SECRET_KEY") or os.getenv("SECRET_KEY")
    if not secret_key:
        secret_key = secrets.token_hex(32)
        app.logger.warning(
            "SECRET_KEY isn't set in .env, so a temporary one is being used. "
            "Players' choices will be forgotten whenever the server restarts."
        )
    app.config.update(
        SECRET_KEY=secret_key,
        SESSION_COOKIE_SAMESITE="Lax",  # the session cookie isn't sent from other sites' forms
    )
    if test_config:
        app.config.update(test_config)

    from app.routes import bp  # imported here so "import app" stays lightweight

    app.register_blueprint(bp)
    return app
