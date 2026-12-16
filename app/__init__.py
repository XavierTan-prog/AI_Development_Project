from flask import Flask


def create_app():
    """Application factory: Flask's CLI finds this automatically."""
    app = Flask(__name__)

    @app.route("/")
    def index():
        return "Quiz game running"

    return app
