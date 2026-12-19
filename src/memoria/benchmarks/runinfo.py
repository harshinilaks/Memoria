"""Metadata recorded with every benchmark result, so a run can be reproduced."""

import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any


def git_commit() -> str | None:
    try:
        root = Path(__file__).resolve().parents[3]
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root, capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        return f"{sha}{'-dirty' if dirty else ''}"
    except (OSError, subprocess.SubprocessError):
        return None


def run_info(**extra: Any) -> dict[str, Any]:
    try:
        version = metadata.version("memoria")
    except metadata.PackageNotFoundError:
        version = None
    return {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "memoria_version": version,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        **extra,
    }
