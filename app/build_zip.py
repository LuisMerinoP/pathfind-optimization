"""Builds the zips of the project.

    app zip    path-planning-de-comparison-app.zip: the comparison app ready to send to another user
               (it unzips into a folder with the same name)
    full zip   path-planning-de-full.zip (--full): all the files tracked by git (code, report,
               figures and saved runs) plus EVALUATION.txt, for whoever evaluates the work

Usage:
    python app/build_zip.py                    # app zip in dist/
    python app/build_zip.py --full             # full zip in dist/
    python app/build_zip.py --full --out DIR   # in another folder
"""

import argparse
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "path-planning-de-comparison-app"

# (source, path inside the zip)
FILES = [
    ("pyproject.toml", "pyproject.toml"),
    ("uv.lock", "uv.lock"),
    ("app/compare_app.py", "app/compare_app.py"),
    ("app/worker.py", "app/worker.py"),
    ("app/README.txt", "README.txt"),
    ("app/run.sh", "run.sh"),
    ("app/run.bat", "run.bat"),
    ("evol-algorithms/differential_evolution.py", "evol-algorithms/differential_evolution.py"),
    ("scripts/pathviz.py", "scripts/pathviz.py"),
    ("scripts/path_length.py", "scripts/path_length.py"),
    ("scripts/penalty.py", "scripts/penalty.py"),
    ("scripts/push_out.py", "scripts/push_out.py"),
    *((f"scenarios/scenario{index}.csv", f"scenarios/scenario{index}.csv") for index in (1, 2, 3)),
]


FULL_NAME = "path-planning-de-full"
FULL_EXCLUDED = {"report.md", "app/EVALUATION.txt"}  # report.md is superseded by the main document; EVALUATION.txt goes at the top


def full_files() -> list[tuple[str, str]]:
    """All the files tracked by git (so the zip matches the commit), plus EVALUATION.txt at the top."""

    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [(path, path) for path in tracked if path and path not in FULL_EXCLUDED]
    return files + [("app/EVALUATION.txt", "EVALUATION.txt")]


def write(out: Path, name: str, files: list[tuple[str, str]]) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for source, target in files:
            info = zipfile.ZipInfo.from_file(ROOT / source, f"{name}/{target}")
            info.compress_type = zipfile.ZIP_DEFLATED
            # Keep the shell scripts executable when the zip is extracted on Linux / macOS
            info.external_attr = (0o755 if target.endswith(".sh") else 0o644) << 16
            data = (ROOT / source).read_bytes()
            if target.endswith(".bat"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")  # Windows line endings
            archive.writestr(info, data)
    return out


def build(folder: Path | None = None) -> Path:
    return write((folder or ROOT / "dist") / f"{NAME}.zip", NAME, FILES)


def build_full(folder: Path | None = None) -> Path:
    return write((folder or ROOT / "dist") / f"{FULL_NAME}.zip", FULL_NAME, full_files())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the app zip, or the full zip with --full.")
    parser.add_argument("--full", action="store_true", help="Build the full zip (code, report, figures and saved runs).")
    parser.add_argument("--out", type=Path, default=None, help="Folder for the zip (default: dist/).")
    raw = parser.parse_args()
    path = build_full(raw.out) if raw.full else build(raw.out)
    print(f"{path} ({path.stat().st_size / 1024:.0f} KB)")
