"""Common CLI options and file discovery for inference analyses."""

from pathlib import Path


def add_run_arguments(parser):
    parser.add_argument(
        "--experiments-dir", "--fconv-experiments-dir", type=Path,
        help="Directory of inference runs (default: experiments/inference).",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--conv3d_ops_nn-experiments-dir", type=Path,
        help="Also search this directory for separate ops-nn runs.",
    )
    group.add_argument(
        "--no-conv3d_ops_nn", action="store_true",
        help="Search only the primary directory (the default).",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/inference"),
        help="Destination for analysis outputs (default: results/inference).",
    )


def analysis_roots(args) -> list[Path]:
    """Resolve the primary input first, then any explicitly supplied baseline."""
    roots = []
    for path in (args.experiments_dir or Path("experiments/inference"),
                 args.conv3d_ops_nn_experiments_dir):
        if path is None:
            continue
        root = path.expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Experiments directory does not exist: {root}")
        if root not in roots:
            roots.append(root)
    return roots
