#!/usr/bin/env python3

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a synthetic MP4 test video.")
    parser.add_argument("--output", type=Path, default=Path("media/test_video.mp4"))
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--duration", type=float, default=5.0, help="Duration in seconds.")
    args = parser.parse_args()
    for name in ("width", "height", "fps"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name} must be positive")
    if args.duration <= 0:
        parser.error("--duration must be positive")
    return args


def main() -> None:
    args = parse_args()

    import cv2
    import numpy as np

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame_count = round(args.fps * args.duration)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        args.fps,
        (args.width, args.height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {output}")

    try:
        for frame_index in range(frame_count):
            frame = np.zeros((args.height, args.width, 3), dtype=np.uint8)
            elapsed = frame_index / args.fps
            cx = int(args.width * (0.2 + 0.6 * (elapsed / args.duration)))
            cy = args.height // 2
            color = (
                int(255 * abs(np.sin(elapsed))),
                int(255 * abs(np.cos(elapsed))),
                128,
            )
            radius = max(1, min(args.width, args.height) * 5 // 12)
            cv2.circle(frame, (cx, cy), radius, color, -1)
            cv2.putText(
                frame,
                f"Frame {frame_index:03d}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()

    print(f"Video saved to {output} ({frame_count} frames)", flush=True)


if __name__ == "__main__":
    main()
