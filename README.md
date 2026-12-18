# Multimodal Profiling

This repository profiles image-to-video inference on Huawei Ascend NPUs and benchmarks individual Conv3D operations with Fconv, ops-nn, CATLASS and Ascend C. For the complete HPDC 2027 experiments and figures, see the [artifact README](artifact/hpdc2027/README.md).

## 1. Prerequisites

- An Ascend 910B NPU, CANN 9.1.0 and `msprof` for profiling.
- Git, CMake 3.19 or newer, a C++17 compiler and Python 3.10 or newer.
- PyTorch and TorchNPU, with the Fconv source checkout in `../ops-nn-fconv-9.1.0`.
- For image-to-video inference, compatible versions of vLLM, vLLM-Ascend and vLLM-Omni.

## 2. Building Fconv and the Conv3D Benchmark

Run the commands below from the repository root in a dedicated environment. The Fconv installer removes the existing `custom_nn` and `fconv_nn` vendor directories and reinstalls `fconv-npu`.

```bash
python3 -m pip install -r requirements.txt
export FCONV_SOURCE_PATH="$PWD/../ops-nn-fconv-9.1.0"
bash "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"   # build and install once
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
bash benchmark/convolution/build.sh
```

This produces `build/convolution/convolution_benchmark`. Repeat the `export` and `source` commands in each new terminal.

To include CATLASS and Ascend C, follow the [adapter build instructions](artifact/hpdc2027/README.md#2-building-fconv-and-the-benchmarks).

## 3. Running Image-to-Video Inference

To profile one Wan2.2 TI2V run with Fconv, download the model and run

```bash
export MODEL_DIR=/data/weights
python3 artifact/hpdc2027/download_models.py --models wan-ti2v-5b

FCONV_ENABLE=1 bash fconv/run_with_fconv.sh python3 benchmark/run_i2v.py \
    --model "$MODEL_DIR/Wan2.2-TI2V-5B-Diffusers" \
    --runner /vllm-workspace/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py \
    --image media/shanghai.png --prompt "At midnight, Shanghai's skyscrapers come alive and dance flamenco." \
    --height 480 --width 832 --num-frames 33 --num-inference-steps 30 \
    --guidance-scale 5 --guidance-scale-high 6 --flow-shift 12 --boundary-ratio 0.875 \
    --fps 16 --seed 42 --vae-use-tiling --enable-cpu-offload --msprof
```

- Set `FCONV_ENABLE=0` to run the same configuration with ops-nn.
- Each run saves its configuration, video and profiler summaries under `artifact/hpdc2027/experiments_<commit>_inference/` for Fconv or `artifact/hpdc2027/experiments_conv3d_ops_nn_inference/` for ops-nn.

See the [Fconv inference bridge](fconv/README.md) and [model examples](examples/README.md) for other ways to run inference.

## 4. Benchmarking a Single Conv3D Shape

Pass the input, weight and output shapes followed by the data type.

```bash
./build/convolution/convolution_benchmark \
    1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16
```

- Runs Fconv and ops-nn with bias by default. Use `--no-bias` to disable bias.
- Reports execution time, throughput, speedup and numerical error. Each timing averages three calls after two warm-ups.
- Use `--ops-nn`, `--fconv`, `--catlass` and `--ascendc` to select the backends.

## 5. Benchmarking Shapes From a CSV

To compare Fconv and ops-nn on the supplied BF16 shapes and generate a figure and report, run

```bash
python3 benchmark/run_conv3d_sweep.py \
    artifact/hpdc2027/GT_results_1c4bd98f7376_inference/shapes_BF16.csv \
    --fconv --ops-nn --profile-ops-nn --output-dir build/example_standalone
python3 artifact/hpdc2027/analyse_standalone.py --results-dir build/example_standalone --dtype BF16
```

The benchmark writes measurements to `build/example_standalone/shapes_BF16.csv`. The analysis script reads this CSV and saves the figure and report alongside it. You can rerun the analysis without an NPU.
