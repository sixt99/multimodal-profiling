unset http_proxy
unset https_proxy
unset HTTP_PROXY
unset HTTPS_PROXY
curl -X POST http://localhost:8099/v1/videos \
    -F "prompt='Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.'" \
    -F "size=720x1280" \
    -F "fps=12" \
    -F "num_frames=100" \
    -F "guidance_scale=5.0" \
    -F "flow_shift=5.0" \
    -F "num_inference_steps=40" \
    -F "enable_frame_interpolation=true" \
    -F "frame_interpolation_exp=1" \
    -F "frame_interpolation_scale=1.0" \
    -F "frame_interpolation_model_path=/data/weights/RIFE-4.22.lite" \
    -F "seed=42"
