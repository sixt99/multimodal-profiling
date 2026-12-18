"""Default artifact directories, without changing artifact contents."""

import argparse
import os
import re
import subprocess
import sys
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


def inference_inputs(directory: Path) -> Path:
    """Prefer local results, then the matching reference or the only bundled one."""
    if directory.exists():
        return directory
    reference = directory.with_name("GT_" + directory.name)
    if not reference.is_dir():
        candidates = sorted(p for p in directory.parent.glob("GT_results_*_inference") if p.is_dir())
        if not candidates:
            raise FileNotFoundError(f"Missing {directory} and no GT_results_*_inference directory found.")
        if len(candidates) != 1:
            raise ValueError(f"Missing {directory} and multiple reference directories found. "
                             "Select the input directory explicitly.")
        reference = candidates[0]
    print(f"Missing {directory}. Using reference data from {reference} instead.", file=sys.stderr)
    return reference


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference-inputs", type=Path, metavar="DIR",
                        help="Resolve a default inference directory with reference fallback.")
    args = parser.parse_args()
    try:
        print(inference_inputs(args.inference_inputs) if args.inference_inputs else commit_label())
    except (OSError, ValueError) as error:
        parser.error(str(error))
