import subprocess
from datetime import datetime, timezone

from src.segmentation import config


def _git(*arguments: str) -> str | None:
    try:
        completed = subprocess.run(["git", *arguments], cwd=config.ROOT_DIR, capture_output=True, text=True,
                                   check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip()


def git_state() -> dict:
    status = _git("status", "--porcelain")
    return {"git_commit": _git("rev-parse", "HEAD"),
            "git_uncommitted_changes": None if status is None else bool(status)}


def run_metadata(parameters: dict | None = None) -> dict:
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        **git_state(),
        "parameters": parameters or {},
    }
