"""Builds dist/path-planning-de.zip, the comparison app ready to send to another user.

Usage:
    python app/build_zip.py
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "path-planning-de"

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
EXECUTABLE = {"run.sh"}


def build() -> Path:
    out = ROOT / "dist" / f"{NAME}.zip"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for source, target in FILES:
            info = zipfile.ZipInfo.from_file(ROOT / source, f"{NAME}/{target}")
            info.compress_type = zipfile.ZIP_DEFLATED
            # Keep run.sh executable when the zip is extracted on Linux / macOS
            info.external_attr = (0o755 if target in EXECUTABLE else 0o644) << 16
            data = (ROOT / source).read_bytes()
            if target.endswith(".bat"):
                data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")  # Windows line endings
            archive.writestr(info, data)
    return out


if __name__ == "__main__":
    path = build()
    print(f"{path} ({path.stat().st_size / 1024:.0f} KB)")
