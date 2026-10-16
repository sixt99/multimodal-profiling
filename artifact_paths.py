"""Default artifact directories, without changing artifact contents."""

import os
import re
import subprocess
from pathlib import Path


REPO_DIR = Path(__file__).resolve().parent


def commit_label() -> str:
    """Allow a common label for native and Fconv runs of one comparison."""
    label = os.environ.get("COMMIT_LABEL") or os.environ.get("FCONV_GIT_COMMIT")
    if not label:
        source = Path(os.environ.get("FCONV_SOURCE_PATH", REPO_DIR))
        try:
            label = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "--short=12", "HEAD"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError("Cannot determine artifact commit; set COMMIT_LABEL") from error
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise ValueError("COMMIT_LABEL must contain only letters, digits, '.', '_' or '-'")
    # Normalize full Git SHAs to the same label as rev-parse --short=12.
    return label[:12] if re.fullmatch(r"[0-9a-fA-F]{40}", label) else label


def experiments_dir() -> Path:
    return REPO_DIR / f"experiments_{commit_label()}"


def results_dir(source_dir: Path) -> Path:
    """Follow the selected dataset, even when analyzing an older commit."""
    name = source_dir.expanduser().resolve().name
    if name.startswith("experiments_") and name[len("experiments_"):]:
        return REPO_DIR / ("results_" + name[len("experiments_"):])
    if name == "experiments":
        return REPO_DIR / "results"  # Explicit legacy input keeps legacy output.
    return REPO_DIR / f"results_{commit_label()}"


if __name__ == "__main__":
    print(commit_label())
