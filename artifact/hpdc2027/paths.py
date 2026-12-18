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


def standalone_dir(label: str) -> Path:
    return HPDC_DIR / f"experiments_{label}_standalone"


def experiments_dir() -> Path:
    return HPDC_DIR / f"experiments_{commit_label()}_inference"


def conv3d_ops_nn_experiments_dir() -> Path:
    return HPDC_DIR / "experiments_conv3d_ops_nn_inference"


def run_experiments_dir() -> Path:
    """conv3d_ops_nn inference runs are independent of the Fconv checkout."""
    return experiments_dir() if os.environ.get("FCONV_ENABLE", "0") == "1" else conv3d_ops_nn_experiments_dir()


def add_conv3d_ops_nn_arguments(parser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--conv3d_ops_nn-experiments-dir", type=Path,
                       help="Shared conv3d_ops_nn runs (default: experiments_conv3d_ops_nn_inference beside --experiments-dir).")
    group.add_argument("--no-conv3d_ops_nn", action="store_true",
                       help="Search only --experiments-dir, without the shared conv3d_ops_nn directory.")


def analysis_roots(source: Path, conv3d_ops_nn: Path | None = None, *, include_conv3d_ops_nn: bool = True) -> list[Path]:
    source = source.expanduser().resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Experiments directory does not exist: {source}")
    roots = [source]
    if include_conv3d_ops_nn:
        if conv3d_ops_nn is not None:
            shared = conv3d_ops_nn.expanduser().resolve()
        else:
            shared = source.parent / conv3d_ops_nn_experiments_dir().name
            if not shared.is_dir() and not source.name.endswith("_inference"):
                shared = source.parent / "experiments_conv3d_ops_nn"
        if conv3d_ops_nn is not None and not shared.is_dir():
            raise FileNotFoundError(f"conv3d_ops_nn experiments directory does not exist: {shared}")
        if shared.is_dir() and shared != source:
            roots.append(shared)
    return roots


def discover_files(
    roots: list[Path],
    pattern: str,
    *,
    limit_per_root: int | None = None,
) -> list[Path]:
    """Deduplicate files when roots overlap, optionally limiting each root."""
    discovered = set()
    for root in roots:
        files = sorted(
            p.resolve()
            for p in root.rglob(pattern)
            if p.is_file()
        )
        discovered.update(files[:limit_per_root] if limit_per_root is not None else files)
    return sorted(discovered)


def relative_path(path: Path, source: Path) -> str:
    return os.path.relpath(path, source)


def inference_results_dir(label: str) -> Path:
    return HPDC_DIR / f"results_{label}_inference"


def standalone_results_dir(label: str) -> Path:
    return HPDC_DIR / f"results_{label}_standalone"


def results_dir(source_dir: Path) -> Path:
    """Follow the selected dataset, even when analyzing an older commit."""
    name = source_dir.expanduser().resolve().name.removesuffix("_inference")
    if name.startswith("experiments_") and name[len("experiments_"):]:
        return inference_results_dir(name[len("experiments_"):])
    if name == "experiments":
        return REPO_DIR / "results"  # Explicit legacy input keeps legacy output.
    return inference_results_dir(commit_label())


if __name__ == "__main__":
    print(commit_label())
