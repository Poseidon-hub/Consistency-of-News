from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path


def is_streamlit_installed() -> bool:
    return importlib.util.find_spec("streamlit") is not None


def launch_streamlit_app(app_path: Path, port: int = 8501) -> int:
    app_path = app_path.resolve()

    if not app_path.exists():
        print(f"Streamlit-приложение не найдено: {app_path}", file=sys.stderr)
        return 1

    if not is_streamlit_installed():
        print(
            "Streamlit не установлен. Установите зависимости: pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    env = os.environ.copy()
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    return subprocess.run(cmd, cwd=app_path.parents[1], env=env).returncode
