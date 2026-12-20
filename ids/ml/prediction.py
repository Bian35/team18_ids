from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ids.data.validation import read_prediction_file


def predict_file(bundle, source, *, filename=None):
    """Validate a flow file and return its predictions, alerts and class totals."""
    # Presets and uploads share the same feature and value checks.
    data = read_prediction_file(source, bundle["feature_names"])
    # The fitted pipeline applies the column selection learned during training.
    predictions = bundle["classifier"].predict(data)
    # The dashboard interprets 0 as normal and 1 as an attack.
    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("The model returned a prediction other than 0 or 1.")

    # Use one-based record numbers and convert NumPy values to integers for JSON.
    rows = [
        {"record": number, "prediction": int(prediction)}
        for number, prediction in enumerate(predictions, start=1)
    ]
    # The export includes every prediction. The alert table shows only flagged flows.
    alerts = [row for row in rows if row["prediction"] == 1]
    return {
        "file": filename or Path(source).name,
        "total": len(rows),
        "normal": len(rows) - len(alerts),
        "attack": len(alerts),
        "alerts": alerts,
        "predictions": rows,
        # Record the analysis time in UTC.
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
    }
