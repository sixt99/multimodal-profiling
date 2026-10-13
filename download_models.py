#!/usr/bin/env python3
"""Download the image-to-video checkpoints used by this repository.

Downloads are resumable through huggingface_hub.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    directory_name: str


MODELS = (
    ModelSpec(
        name="wan-ti2v-5b",
        repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        directory_name="Wan2.2-TI2V-5B-Diffusers",
    ),
    ModelSpec(
        name="vace-1.3b",
        repo_id="Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        directory_name="Wan2.1-VACE-1.3B-diffusers",
    ),
    ModelSpec(
        name="hunyuan-1.5-step-distilled",
        repo_id="hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
        directory_name="HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
    ),
    ModelSpec(
        name="sana-480p",
        repo_id="Efficient-Large-Model/SANA-Video_2B_480p_diffusers",
        directory_name="SANA-Video_2B_480p_diffusers",
    ),
)


def env_flag(name: str) -> bool:
    """Return True when an environment variable contains a common true value."""
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download the four I2V checkpoints used by benchmark/run_i2v_sweep.sh: "
            "Wan2.2 TI2V 5B, Wan2.1 VACE 1.3B, HunyuanVideo-1.5 480p "
            "step-distilled, and SANA-Video 2B 480p."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("MODEL_DIR", "/data/weights")),
        help="Parent directory for model folders (default: MODEL_DIR or /data/weights).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[model.name for model in MODELS],
        default=[model.name for model in MODELS],
        help="Models to download (default: all).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum concurrent files per model (default: 8).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the selected repositories and destinations without downloading.",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT"),
        help="Alternate Hugging Face Hub endpoint (default: HF_ENDPOINT or the official Hub).",
    )
    parser.add_argument(
        "--proxy",
        default=os.environ.get("HF_DOWNLOAD_PROXY"),
        help="Force HTTP and HTTPS downloads through this proxy (default: HF_DOWNLOAD_PROXY).",
    )
    parser.add_argument(
        "--insecure",
        action="store_true",
        default=env_flag("HF_DOWNLOAD_INSECURE"),
        help="Disable TLS certificate verification for this process only (unsafe).",
    )
    parser.add_argument(
        "--disable-xet",
        action="store_true",
        default=env_flag("HF_HUB_DISABLE_XET"),
        help="Use the Python HTTP download path instead of the Xet transfer backend.",
    )
    args = parser.parse_args()
    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")
    return args


def selected_models(names: list[str]) -> list[ModelSpec]:
    requested = set(names)
    return [model for model in MODELS if model.name in requested]


def configure_download_network(args: argparse.Namespace) -> None:
    """Apply endpoint, proxy, and TLS settings before importing huggingface_hub."""
    if args.endpoint:
        os.environ["HF_ENDPOINT"] = args.endpoint
    if args.disable_xet:
        os.environ["HF_HUB_DISABLE_XET"] = "1"

    if not args.proxy and not args.insecure:
        return

    # huggingface_hub 1.x uses httpx. Configure its supported client factory
    # before snapshot_download creates the shared Hub client.
    try:
        from huggingface_hub import set_client_factory
        try:
            import httpx
        except ModuleNotFoundError:
            import httpx2 as httpx  # type: ignore[no-redef]
    except ImportError:
        pass
    else:

        def httpx_client_factory() -> httpx.Client:
            client_kwargs: dict[str, Any] = {
                "follow_redirects": True,
                "timeout": httpx.Timeout(60.0, read=None),
            }
            if args.proxy:
                client_kwargs["proxy"] = args.proxy
            if args.insecure:
                client_kwargs["verify"] = False
            return httpx.Client(**client_kwargs)

        set_client_factory(httpx_client_factory)

    # huggingface_hub versions before 1.x use requests. Keep this fallback so
    # the same command line works with both generations of the library.
    try:
        import requests
    except ModuleNotFoundError:
        pass
    else:
        original_request = requests.Session.request

        def configured_request(
            session: requests.Session, *request_args: Any, **request_kwargs: Any
        ) -> requests.Response:
            if args.insecure:
                request_kwargs["verify"] = False
            if args.proxy:
                request_kwargs["proxies"] = {
                    "http": args.proxy,
                    "https": args.proxy,
                }
            return original_request(session, *request_args, **request_kwargs)

        requests.Session.request = configured_request  # type: ignore[method-assign]

    if args.insecure:
        import urllib3

        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        print(
            "WARNING: TLS certificate verification is disabled for this download process.",
            file=sys.stderr,
        )


def main() -> int:
    args = parse_args()
    configure_download_network(args)
    output_dir = args.output_dir.expanduser().resolve()
    models = selected_models(args.models)

    print(f"Destination root: {output_dir}")
    for model in models:
        destination = output_dir / model.directory_name
        print(f"  {model.repo_id} -> {destination} [full snapshot]")

    if args.dry_run:
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError:
        print(
            "huggingface_hub is required. Install it with: "
            "python -m pip install -U huggingface_hub",
            file=sys.stderr,
        )
        return 2

    output_dir.mkdir(parents=True, exist_ok=True)
    failures: list[tuple[str, Exception]] = []
    for model in models:
        destination = output_dir / model.directory_name

        print(f"\nDownloading {model.repo_id} ...", flush=True)
        try:
            snapshot_download(
                repo_id=model.repo_id,
                local_dir=destination,
                max_workers=args.max_workers,
                token=os.environ.get("HF_TOKEN"),
            )
        except Exception as error:  # Preserve progress and continue with other models.
            failures.append((model.repo_id, error))
            print(f"FAILED {model.repo_id}: {error}", file=sys.stderr)
            continue
        print(f"Completed: {destination}")

    if failures:
        print("\nOne or more downloads failed:", file=sys.stderr)
        for repo_id, error in failures:
            print(f"  {repo_id}: {error}", file=sys.stderr)
        print(
            "Partial downloads are retained and will resume on the next run. "
            "For gated repositories, set HF_TOKEN or run `hf auth login`.",
            file=sys.stderr,
        )
        return 1

    print("\nAll selected models downloaded successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
