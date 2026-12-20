import csv
import io
import re
from unittest.mock import patch


def shown_number(page, name):
    """Read the count displayed on a dashboard summary card."""
    match = re.search(rf'id="{name}"[^>]*>([^<]*)<', page)
    return match.group(1).strip() if match else None


# Loading the page or preselecting a file should leave the model idle.
def test_selecting_a_demo_waits_for_analysis(client, record_case):
    with patch("ids.web.views.predict_file") as predict:
        for address in ["/", "/?demo=valid", "/?demo=invalid_value"]:
            page = client.get(address).text
            assert 'id="analyse"' in page and 'type="file"' in page
            assert 'id="analysis"' not in page and 'id="export"' not in page
        predict.assert_not_called()
    record_case(
        "Opening the page or preselecting a file makes no predictions",
        {"prediction_calls": predict.call_count},
    )


def test_missing_column_is_rejected(client, record_case):
    # This fixture omits Total Fwd Packets. The error should name the missing feature.
    response = client.get("/api/predictions?demo=missing_column")
    record_case(
        "The file is rejected with HTTP 400 and the missing column is named",
        f"HTTP {response.status_code}: {response.json['error']}",
        requirement="R2",
    )
    assert response.status_code == 400
    assert "Missing columns: Total Fwd Packets" in response.json["error"]


def test_dashboard_counts_and_alerts(client, record_case):
    # The page and API use the same three flows. Records 2 and 3 should trigger alerts.
    result = client.get("/api/predictions").json
    page = client.post("/analyse", data={"demo": "valid"}).text
    actual = {
        "page_total": shown_number(page, "total"),
        "page_normal": shown_number(page, "normal"),
        "page_attack": shown_number(page, "attack"),
        "alert_rows": re.findall(r'data-record="(\d+)"', page),
        "api_alerts": result["alerts"],
    }
    record_case(
        "Total 3, normal 1, attack 2; the alert table lists records 2 and 3 only",
        actual,
        requirement="R4",
    )
    assert actual["page_total"] == "3"
    assert actual["page_normal"] == "1"
    assert actual["page_attack"] == "2"
    assert actual["alert_rows"] == ["2", "3"]
    assert actual["api_alerts"] == [
        {"record": 2, "prediction": 1},
        {"record": 3, "prediction": 1},
    ]


def test_invalid_file_page_shows_error(client, record_case):
    # A dash indicates an unavailable count. Zero is a valid result.
    response = client.post("/analyse", data={"demo": "invalid_value"})
    record_case(
        "HTTP 400; the page shows the input error and no counts",
        f"HTTP {response.status_code}; total shown: {shown_number(response.text, 'total')}",
    )
    assert response.status_code == 400
    assert "needs a finite number" in response.text
    assert shown_number(response.text, "total") == "—"


def test_impossible_value_page_shows_error(client, record_case):
    # The packet count parses as a number but falls below zero.
    response = client.post("/analyse", data={"demo": "impossible_value"})
    record_case(
        "HTTP 400; the page explains that packet counts cannot be negative",
        f"HTTP {response.status_code}",
    )
    assert response.status_code == 400
    assert "must be a whole number of 0 or more" in response.text


def test_unlisted_file_is_rejected(client, record_case):
    # A preset key must identify one of the four configured files.
    response = client.get("/api/predictions?demo=../../other-file")
    record_case(
        "HTTP 400; only the listed demo files may be selected",
        f"HTTP {response.status_code}: {response.json['error']}",
    )
    assert response.status_code == 400
    assert "listed demo files" in response.json["error"]


def test_local_csv_upload(client, small_demo, record_case):
    # Renaming a CSV preserves its contents and the preset key used for export.
    contents = small_demo["path"].read_bytes()
    response = client.post("/analyse", data={"file": (io.BytesIO(contents), "copy.csv")})
    counts = [shown_number(response.text, key) for key in ("total", "normal", "attack")]
    record_case(
        "An approved CSV under a new name gives 3 / 1 / 2 and can be exported",
        counts,
        requirement="R1",
    )
    assert response.status_code == 200
    assert counts == ["3", "1", "2"]
    assert "copy.csv" in response.text and "/export.csv?demo=valid" in response.text


def test_uploaded_invalid_files_show_errors(client, small_demo, record_case):
    # Each invalid demo matches a known file, then fails a specific CSV check. A failed
    # request should leave no link to previous predictions.
    errors = {
        "missing_column": "Missing columns: Total Fwd Packets",
        "invalid_value": "needs a finite number",
        "impossible_value": "must be a whole number of 0 or more",
    }
    outcomes = {}
    for key, message in errors.items():
        _, path = small_demo["config"]["DEMO_FILES"][key]
        upload = (io.BytesIO(path.read_bytes()), path.name)
        response = client.post("/analyse", data={"file": upload})
        assert response.status_code == 400 and message in response.text
        assert shown_number(response.text, "total") == "—"
        assert 'id="export"' not in response.text
        outcomes[key] = response.status_code
    record_case(
        "All three invalid CSVs show specific errors and no predictions",
        outcomes,
        requirement="R2",
    )


def test_upload_checks_content_and_size(client, small_demo, record_case):
    # An invalid file returns 400. A request over the size limit returns 413.
    contents = small_demo["path"].read_bytes()
    changed = contents.replace(b"0,1", b"0,2", 1)
    responses = {}
    cases = [
        ("valid.csv", changed, 400),
        ("copy.txt", contents, 400),
        ("large.csv", b"0" * 128 * 1024, 413),
    ]
    for name, data, code in cases:
        response = client.post("/analyse", data={"file": (io.BytesIO(data), name)})
        responses[name] = response.status_code
        assert response.status_code == code and 'id="error"' in response.text
    record_case("Reject changed content, a non-CSV extension and an oversized request", responses)


def test_no_public_upload_endpoint(client, small_demo, record_case):
    # Exercise the local address and origin checks separately.
    contents = small_demo["path"].read_bytes()
    remote = client.post(
        "/analyse",
        data={"file": (io.BytesIO(contents), "valid.csv")},
        environ_overrides={"REMOTE_ADDR": "192.0.2.10"},
    )
    other_site = client.post(
        "/analyse",
        data={"file": (io.BytesIO(contents), "valid.csv")},
        headers={"Origin": "https://example.org"},
    )
    record_case(
        "Both remote and cross-origin submissions are refused",
        {"remote": remote.status_code, "cross_origin": other_site.status_code},
    )
    assert remote.status_code == other_site.status_code == 403


def test_security_headers(client, record_case):
    # Check the headers sent with the dashboard response.
    headers = client.get("/").headers
    actual = {
        "csp": headers.get("Content-Security-Policy", ""),
        "nosniff": headers.get("X-Content-Type-Options"),
    }
    record_case(
        "Page only allows its own local scripts and styles (Content-Security-Policy)",
        actual,
    )
    assert "default-src 'self'" in actual["csp"]
    assert headers["Referrer-Policy"] == "same-origin"
    assert actual["nosniff"] == "nosniff"


def test_exported_predictions(client, record_case):
    # The exported CSV should preserve all record numbers in order and contain only
    # predictions alongside them.
    response = client.get("/export.csv")
    rows = list(csv.DictReader(io.StringIO(response.text)))
    record_case(
        "Export records 1, 2, 3 with predictions 0, 1, 1 and no answer column", rows
    )
    assert response.status_code == 200
    assert rows == [
        {"record": "1", "prediction": "0"},
        {"record": "2", "prediction": "1"},
        {"record": "3", "prediction": "1"},
    ]
