export ASCEND_RT_VISIBLE_DEVICES=0,1,2
export VLLM_TORCH_PROFILER_DIR=/root/s50057815/vllm_profile
python /opt/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py \
  --prompt "Show Xi Jinping doing a backflip" \
  --model /data/weights/Wan2.2-TI2V-5B-Diffusers/ \
  --image "media/shanghai2.jpg" \
  --height 480 \
  --width 832 \
  --num-frames 121 \
  --guidance-scale 8.0 \
  --num-inference-steps 40 \
  --flow-shift 12.0 \
  --fps 16 \
  --output i2v_output.mp4
