# Wan with vLLM-Omni 0.20

These scripts provide a configurable container, server, and client workflow.

## 1. Start the container

From the repository root:

```bash
OMNI_HOST_DIR="$PWD" \
DEVICE_COUNT=8 \
bash examples/vllm_omni/wan_20/spawn.sh
```

The defaults are:

- container: `wan-omni20`
- image: `quay.io/ascend/vllm-omni:v0.20.0-a3`
- devices: 16
- repository mount: this repository at `/workspace/omni`

Override `CONTAINER_NAME`, `IMAGE`, `DEVICE_COUNT`, or `OMNI_HOST_DIR` as
needed. The host must expose the Ascend driver paths and `/data/weights` used
by the script.

## 2. Start the server

Inside the container:

```bash
cd /workspace/omni
bash examples/vllm_omni/wan_20/server.sh
```

Important overrides include `MODEL_PATH`, `PORT`, `USP`, and
`VAE_PATCH_PARALLEL_SIZE`.

Optional MindIE-SD attention requires a compatible MindIE-SD installation.
Set the associated environment variable explicitly when that integration is
available; it is intentionally not enabled by the example.

## 3. Send a request

From a host or container that can reach the server:

```bash
bash examples/vllm_omni/wan_20/client.sh
```

The client accepts configuration through environment variables including
`SERVER_URL`, `PROMPT`, `SIZE`, `FPS`, `NUM_FRAMES`,
`NUM_INFERENCE_STEPS`, and `FRAME_INTERPOLATION_MODEL_PATH`.
