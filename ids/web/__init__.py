import json
import secrets

from flask import Flask

from ids.config import DEMO_FILES, MODEL_PATH, REPORT_DIR
from ids.formatting import percent, thousands
from ids.ml.storage import load_model
from ids.web.views import web


def create_app(test_config=None):
    """Create a Flask app with its own settings, model and dashboard routes."""
    # Each test can create an independent app with its own fixtures.
    app = Flask(__name__, template_folder="templates", static_folder="static")
    app.config.update(
        SECRET_KEY=secrets.token_hex(32),
        DEBUG=False,
        MODEL_PATH=MODEL_PATH,
        DEMO_FILES=DEMO_FILES,
        METRICS_PATH=REPORT_DIR / "metrics.json",
        # The request limit includes the CSV, form fields and multipart headers.
        MAX_CONTENT_LENGTH=128 * 1024,
        # Flask checks the Host header. The server binds to loopback in app.py.
        TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"],
    )
    # Apply test paths before loading any files.
    if test_config:
        app.config.update(test_config)

    # The app loads the model once at startup. Restart it after retraining.
    app.extensions["ids_model"] = load_model(app.config["MODEL_PATH"])
    metrics_path = app.config["METRICS_PATH"]
    evaluation = None
    # Predictions remain available when the saved evaluation report is absent.
    if metrics_path.is_file():
        evaluation = json.loads(metrics_path.read_text(encoding="utf-8"))
    app.extensions["ids_evaluation"] = evaluation
    # Use the same number formats in the dashboard and the reports.
    app.jinja_env.filters["percent"] = percent
    app.jinja_env.filters["thousands"] = thousands

    # Apply the response headers to pages, API responses and downloads.
    @app.after_request
    def security_headers(response):
        # The dashboard serves its scripts, styles and icons locally.
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; form-action 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        return response

    app.register_blueprint(web)
    return app
