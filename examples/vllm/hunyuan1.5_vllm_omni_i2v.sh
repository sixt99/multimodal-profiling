export ASCEND_RT_VISIBLE_DEVICES=5
export VLLM_TORCH_PROFILER_DIR=/root/s50057815/vllm_profile
python /vllm-workspace/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py \
    --model /workspace/weights/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled/ \
    --image media/shanghai.png \
    --prompt 'Make Xi Jinping appear in the image' \
    --num-inference-steps 12 \
    --vae-use-tiling \
    --enable-cpu-offload \
    --num-frames 41 \
    --frame-rate 24 \
    --output results/output.mp4
