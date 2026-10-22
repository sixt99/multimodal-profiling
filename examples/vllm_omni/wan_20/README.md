# Wan with vLLM-Omni 0.20

Requires Ascend drivers and weights under `/data/weights`.
From the repository root, start the container:

```bash
OMNI_HOST_DIR="$PWD" DEVICE_COUNT=8 bash examples/vllm_omni/wan_20/spawn.sh
```

Inside the container:

```bash
cd /workspace/omni
MODEL_PATH=/data/weights/Wan2.2-T2V-A14B-Diffusers bash examples/vllm_omni/wan_20/server.sh
```

In another terminal, send a request:

```bash
ENABLE_FRAME_INTERPOLATION=false bash examples/vllm_omni/wan_20/client.sh
```

Overrides: `CONTAINER_NAME`/`IMAGE` for the container, `PORT`/`USP` for the server,
`SERVER_URL`/`PROMPT`/`NUM_FRAMES` for the client. Server defaults to port 8099.
