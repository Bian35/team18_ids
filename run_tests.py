"""Run the test suite and write the results to the reports directory."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from ids.config import PROJECT_DIR, REPORT_DIR
from ids.reporting.tests import read_test_cases, write_test_results


def main():
    REPORT_DIR.mkdir(exist_ok=True)
    # The XML file is only needed while reading the test results.
    with TemporaryDirectory(prefix="team18_tests_") as temporary_dir:
        xml_path = Path(temporary_dir) / "pytest.xml"
        # Run pytest in the current environment and collect each case in XML.
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests", "-q", f"--junitxml={xml_path}"],
            cwd=PROJECT_DIR,
        )
        # Build the report from this run's XML, including any failures or skipped tests.
        if not xml_path.is_file():
            return result.returncode or 1
        records = read_test_cases(xml_path)
    write_test_results(records, REPORT_DIR)
    print("Saved expected results and actual results in reports/test_results.md")
    # Pass the pytest exit code back to the calling process.
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
