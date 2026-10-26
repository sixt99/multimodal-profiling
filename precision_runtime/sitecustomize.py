"""Install requested VAE precision in workers, preserving other startup hooks."""

import importlib.machinery
import os
from pathlib import Path
import runpy
import sys

here = Path(__file__).resolve().parent
other_paths = [entry for entry in sys.path if Path(entry or '.').resolve() != here]
other = importlib.machinery.PathFinder.find_spec("sitecustomize", other_paths)
if other is not None and other.origin:
    runpy.run_path(other.origin)

mode = os.environ.get("BENCHMARK_VAE_DTYPE", "auto")
if mode != "auto":
    try:
        from vae_precision import install_worker_override
        install_worker_override(mode)
    except Exception as error:
        # sitecustomize exceptions would otherwise be swallowed by Python.
        sys.exit(f"Cannot install VAE precision override: {error}")
