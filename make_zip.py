"""Package the source, prepared data, fitted model and reports for submission."""

from zipfile import ZIP_DEFLATED, ZipFile

from ids.config import PROJECT_DIR

# Include the entry points, setup files and documentation at the archive root.
ROOT_FILES = [
    "app.py",
    "train.py",
    "evaluate.py",
    "run_tests.py",
    "README.md",
    "AI_USE.md",
    "requirements.txt",
    "pytest.ini",
    "setup.ps1",
    "start_dashboard.bat",
]

# Include all project files under these directories except Python caches.
FOLDERS = ["ids", "docs", "tests", "data", "models", "reports"]


def files_to_submit():
    # The full Tuesday CSV stays outside the project because the archive includes the
    # entire data directory.
    files = [PROJECT_DIR / name for name in ROOT_FILES]
    for folder in FOLDERS:
        for path in (PROJECT_DIR / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                files.append(path)
    return sorted(files)


def main():
    output_dir = PROJECT_DIR / "dist"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "team18_ids.zip"
    # Rebuild the archive from the current project files on each run.
    with ZipFile(output_path, "w", ZIP_DEFLATED) as archive:
        for file in files_to_submit():
            name = "team18_ids/" + file.relative_to(PROJECT_DIR).as_posix()
            archive.write(file, name)
    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"Created {output_path} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
