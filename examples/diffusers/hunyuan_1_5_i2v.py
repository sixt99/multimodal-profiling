#!/usr/bin/env python3

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HunyuanVideo-1.5 image-to-video inference with Diffusers."
    )
    parser.add_argument(
        "--model",
        default="/data/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
    )
    parser.add_argument("--image", default="media/shanghai.png")
    parser.add_argument(
        "--prompt",
        default="At midnight, Shanghai's skyscrapers come alive and dance flamenco.",
    )
    parser.add_argument("--output", type=Path, default=Path("experiments/hunyuan_diffusers_i2v.mp4"))
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-frames", type=int, default=121)
    parser.add_argument("--num-inference-steps", type=int, default=12)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--attention-backend", default="native")
    parser.add_argument("--vae-dtype", choices=("auto", "fp32", "bf16"),
                        default=os.environ.get("BENCHMARK_VAE_DTYPE", "auto"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from diffusers import HunyuanVideo15ImageToVideoPipeline, attention_backend
    from diffusers.utils import export_to_video, load_image

    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)

    pipeline = HunyuanVideo15ImageToVideoPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    )
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from vae_precision import configure_vae
    configure_vae(pipeline.vae, args.vae_dtype)
    pipeline.enable_model_cpu_offload()
    pipeline.vae.enable_tiling()

    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    image = load_image(args.image)
    with attention_backend(args.attention_backend):
        video = pipeline(
            prompt=args.prompt,
            image=image,
            generator=generator,
            num_frames=args.num_frames,
            num_inference_steps=args.num_inference_steps,
        ).frames[0]
    export_to_video(video, str(output), fps=args.fps)
    print(f"Saved generated video to {output}")


if __name__ == "__main__":
    main()
