#!/usr/bin/env python3

import argparse
from pathlib import Path

import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Send a video-understanding request to an SGLang server."
    )
    parser.add_argument("--model-path", "--model_path", dest="model_path", required=True)
    parser.add_argument(
        "--video",
        "--path-to-video",
        "--path_to_video",
        dest="video",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--profile-output-dir",
        "--output_dir",
        dest="profile_output_dir",
        type=Path,
        help="Enable server profiling and save its trace in this directory.",
    )
    parser.add_argument("--base-url", default="http://localhost:30000")
    parser.add_argument("--prompt", default="What is happening in this video?")
    parser.add_argument("--max-tokens", "--max_tokens", dest="max_tokens", type=int, default=300)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--activities",
        nargs="+",
        default=["NPU"],
        help="Profiler activities sent to SGLang (default: NPU).",
    )
    return parser.parse_args()


def checked_post(url: str, *, timeout: float, **kwargs) -> requests.Response:
    response = requests.post(url, timeout=timeout, **kwargs)
    response.raise_for_status()
    return response


def main() -> None:
    args = parse_args()
    video = args.video.expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video does not exist: {video}")

    base_url = args.base_url.rstrip("/")
    profile_started = False
    if args.profile_output_dir is not None:
        profile_output = args.profile_output_dir.expanduser().resolve()
        checked_post(
            f"{base_url}/start_profile",
            timeout=args.timeout,
            json={
                "output_dir": str(profile_output),
                "activities": args.activities,
            },
        )
        profile_started = True

    request = {
        "model": args.model_path,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": args.prompt},
                    {
                        "type": "video_url",
                        "video_url": {"url": video.as_uri()},
                    },
                ],
            }
        ],
        "max_tokens": args.max_tokens,
    }

    try:
        response = checked_post(
            f"{base_url}/v1/chat/completions",
            timeout=args.timeout,
            json=request,
        )
        print(response.text)
    finally:
        if profile_started:
            checked_post(f"{base_url}/stop_profile", timeout=args.timeout)
            print(f"Trace saved to {profile_output}")


if __name__ == "__main__":
    main()
