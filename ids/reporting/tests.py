import xml.etree.ElementTree as ET
from datetime import datetime, timezone

# Map each Task D requirement to the corresponding test cases.
REQUIRED_TESTS = {
    "R1": "A valid file is accepted and produces the expected number of predictions",
    "R2": "A file with a missing column or invalid value is rejected safely",
    "R3": "Every prediction is either 0 or 1",
    "R4": "The dashboard displays counts and alerts correctly for a known example",
}

# These limitations apply to the dataset, the model and the local demo.
UNFIXED_PROBLEMS = [
    "Related flows cannot be kept together in the split: this CSV has no session, host or "
    "timestamp fields, so we used a stratified random split. Scores are probably optimistic.",
    "Very short attack flows with no payload (connection fragments) look the same as normal "
    "short connections at flow level, so the model misses some of them. Fixing this would "
    "need session-level features that this dataset version does not provide.",
    "The model has only been tested on Tuesday data (FTP and SSH password guessing). Other "
    "attack types, other ports and real networks are untested.",
    "The dashboard uses Flask's built-in development server. This is acceptable for a local, "
    "single-user demo bound to 127.0.0.1, but it is not a production web server.",
]


# The record_case fixture stores the expected and observed values as test properties.
def read_test_cases(xml_path):
    """Read test outcomes and recorded values from pytest's JUnit XML report."""
    records = []
    for case in ET.parse(xml_path).getroot().iter("testcase"):
        properties = {}
        for item in case.findall("./properties/property"):
            properties[item.get("name")] = item.get("value")

        status = "PASS"
        # For a failed or skipped test, show the reason pytest recorded.
        actual = properties.get("actual", "")
        for tag, label in [("failure", "FAIL"), ("error", "ERROR"), ("skipped", "SKIP")]:
            outcome = case.find(tag)
            if outcome is not None:
                status = label
                actual = outcome.get("message", "") or outcome.text or ""
                break

        records.append(
            {
                "test": case.get("name"),
                "requirement": properties.get("requirement", ""),
                "expected": properties.get("expected", "Test completes as specified."),
                "actual": actual,
                "result": status,
            }
        )
    return records


def table_row(values):
    # Keep pipes and line breaks in test messages from splitting Markdown table cells.
    cleaned = [str(value).replace("|", "/").replace("\n", " ") for value in values]
    return "| " + " | ".join(cleaned) + " |"


def write_test_results(records, output_dir):
    # Count outcomes per test case because several cases can cover one requirement.
    counts = {}
    for status in ["PASS", "FAIL", "ERROR", "SKIP"]:
        counts[status] = sum(row["result"] == status for row in records)

    lines = [
        "# Test results",
        "",
        "Run time (UTC): " + datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "",
        f"PASS: {counts['PASS']} · FAIL: {counts['FAIL']} · "
        f"ERROR: {counts['ERROR']} · SKIP: {counts['SKIP']}",
        "",
        "## The four required tests (Task D)",
        "",
        "| ID | Requirement | Test | Expected result | Actual result | Result |",
        "|---|---|---|---|---|---|",
    ]
    for requirement_id, requirement in REQUIRED_TESTS.items():
        for row in records:
            if row["requirement"] == requirement_id:
                lines.append(
                    table_row(
                        [
                            requirement_id,
                            requirement,
                            row["test"],
                            row["expected"],
                            row["actual"],
                            row["result"],
                        ]
                    )
                )

    lines += [
        "",
        "## All automated tests",
        "",
        "| Test | Expected result | Actual result | Result |",
        "|---|---|---|---|",
    ]
    for row in records:
        lines.append(table_row([row["test"], row["expected"], row["actual"], row["result"]]))

    lines += [
        "",
        "Manual browser checks of the dashboard are recorded in reports/browser_checks.md.",
        "",
        "## Problems we could not fix",
        "",
    ]
    lines += [f"- {problem}" for problem in UNFIXED_PROBLEMS]
    text = "\n".join(lines) + "\n"
    (output_dir / "test_results.md").write_text(text, encoding="utf-8", newline="\n")
