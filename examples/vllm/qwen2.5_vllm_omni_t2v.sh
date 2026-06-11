export ASCEND_RT_VISIBLE_DEVICES=0,1,2
export VLLM_TORCH_PROFILER_DIR=vllm_profile
python /opt/vllm-omni/examples/offline_inference/qwen2_5_omni/end2end.py --query-type use_video
