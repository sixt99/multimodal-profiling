# Thread-pool caps: cgroup pids.max=2048, box has 640 cores, HSDP spawns 4 workers.
# Without these, Rust tokenizers/rayon tries ~640 threads/worker -> EAGAIN (pids limit).
export OMP_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd vllm-omni
python examples/offline_inference/text_to_video/text_to_video.py \
  --model /data/weights/Wan2.2-T2V-A14B-Diffusers \
  --prompt "A serene lakeside sunrise with mist over the water." \
  --height 720 \
  --width 1280 \
  --num-frames 81 \
  --num-inference-steps 40 \
  --guidance-scale 4.0 \
  --guidance-scale-high 3.0 \
  --flow-shift 5.0 \
  --use-hsdp \
  --hsdp-shard-size 4 \
  --fps 16 \
  --output t2v_output.mp4
cd ..
