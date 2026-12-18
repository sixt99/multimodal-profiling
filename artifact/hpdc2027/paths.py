"""Default artifact directories, without changing artifact contents."""

import os
import re
import subprocess
from pathlib import Path


HPDC_DIR = Path(__file__).resolve().parent
REPO_DIR = HPDC_DIR.parents[1]


def commit_label() -> str:
    """Select the Fconv dataset and analysis output label."""
    label = os.environ.get("COMMIT_LABEL") or os.environ.get("FCONV_GIT_COMMIT")
    if not label:
        source = Path(os.environ.get("FCONV_SOURCE_PATH", REPO_DIR.parent / "ops-nn-fconv-9.1.0"))
        try:
            label = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "--short=12", "HEAD"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError(
                f"Cannot determine Fconv commit from {source}; set FCONV_SOURCE_PATH or COMMIT_LABEL"
            ) from error
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", label):
        raise ValueError("COMMIT_LABEL must contain only letters, digits, '.', '_' or '-'")
    # Normalize full Git SHAs to the same label as rev-parse --short=12.
    return label[:12] if re.fullmatch(r"[0-9a-fA-F]{40}", label) else label


def standalone_results_dir(label: str) -> Path:
    return HPDC_DIR / f"results_{label}_standalone"


if __name__ == "__main__":
    print(commit_label())
