import csv
import io
from pathlib import Path

from flask import Blueprint, Response, current_app, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from ids.ml.prediction import predict_file

# Group the dashboard, prediction API and CSV export in one blueprint.
web = Blueprint("web", __name__)


def analyze_demo(key):
    """Look up a demo by its configured key and classify its flows."""
    demo_files = current_app.config["DEMO_FILES"]
    # Only the configured keys identify files on disk.
    if key not in demo_files:
        raise ValueError("Choose one of the listed demo files.")
    _, file_path = demo_files[key]
    return predict_file(current_app.extensions["ids_model"], file_path)


def dashboard_page(selected, *, result=None, error=None, status=200, uploaded=None):
    bundle = current_app.extensions["ids_model"]
    # Keep the current file's predictions separate from the saved test scores.
    return (
        render_template(
            "dashboard.html",
            result=result,
            error=error,
            evaluation=current_app.extensions["ids_evaluation"],
            demo_files=current_app.config["DEMO_FILES"],
            selected=selected,
            uploaded=uploaded,
            feature_count=len(bundle["feature_names"]),
        ),
        status,
    )


@web.get("/")
def dashboard():
    # A link can preselect a demo. Analysis starts when the form is submitted.
    return dashboard_page(request.args.get("demo"))


def match_demo(contents):
    """Return the key of the demo whose contents match the uploaded bytes."""
    # A renamed copy still matches. The three invalid examples also match here so the
    # CSV reader can explain each error.
    for key, (_, path) in current_app.config["DEMO_FILES"].items():
        if path.is_file() and path.read_bytes() == contents:
            return key
    raise ValueError("Choose an unmodified demo CSV from data/demo/. Answer files are excluded.")


@web.post("/analyse")
def analyse():
    """Analyse the selected preset or uploaded CSV for this request."""
    # Accept local requests and check the browser's origin when supplied.
    origin = request.headers.get("Origin")
    local = request.remote_addr in {"127.0.0.1", "::1"}
    if not local or (origin and origin != request.host_url.rstrip("/")):
        return dashboard_page(
            None, error="Open the dashboard on this computer to analyse a CSV.", status=403
        )

    selected = None
    filename = None
    try:
        # An uploaded file takes precedence over a preset.
        upload = request.files.get("file")
        if upload and upload.filename:
            # Use the filename for display and read the CSV into memory.
            filename = Path(upload.filename.replace("\\", "/")).name
            if not filename.lower().endswith(".csv"):
                raise ValueError("Choose a file with the .csv extension.")
            contents = upload.read()
            # The export route reuses the matched preset to reproduce the predictions.
            selected = match_demo(contents)
            result = predict_file(current_app.extensions["ids_model"], contents, filename=filename)
        else:
            selected = request.form.get("demo")
            if not selected:
                raise ValueError("Choose a demo or a local CSV file first.")
            result = analyze_demo(selected)
    # Distinguish an oversized request from an invalid CSV.
    except RequestEntityTooLarge:
        return dashboard_page(
            None, error="File too large. Choose a small demo CSV from data/demo/.", status=413
        )
    except ValueError as problem:
        return dashboard_page(selected, error=str(problem), status=400, uploaded=filename)
    # Only a successful analysis has counts to display.
    return dashboard_page(selected, result=result, uploaded=filename)


@web.get("/api/predictions")
def predictions():
    # The API returns the same record numbers, counts and alerts as the dashboard.
    try:
        return jsonify(analyze_demo(request.args.get("demo", "valid")))
    except ValueError as problem:
        return jsonify(error=str(problem)), 400


@web.get("/export.csv")
def export_predictions():
    try:
        # Reuse the matched preset so exports work without storing uploaded files.
        result = analyze_demo(request.args.get("demo", "valid"))
    except ValueError as problem:
        return str(problem), 400, {"Content-Type": "text/plain; charset=utf-8"}

    output = io.StringIO(newline="")
    # Export normal and flagged records in their original order.
    writer = csv.DictWriter(output, fieldnames=["record", "prediction"])
    writer.writeheader()
    writer.writerows(result["predictions"])
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": 'attachment; filename="predictions.csv"'},
    )
