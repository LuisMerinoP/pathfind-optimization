#!/bin/sh
# Starts the comparison app (Linux / macOS). Needs uv: https://docs.astral.sh/uv/
# The first run downloads Python and the dependencies; later runs start right away.
cd "$(dirname "$0")" || exit 1
if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed. Install it with:"
    echo "    curl -LsSf https://astral.sh/uv/install.sh | sh"
    echo "then open a new terminal and run this script again."
    exit 1
fi
# A Python managed by uv always includes Tkinter (the system Python may not)
UV_PYTHON_PREFERENCE=only-managed exec uv run python app/compare_app.py
