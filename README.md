# Multimodal Profiling

This repository profiles image-to-video inference on Huawei Ascend NPUs and benchmarks individual Conv3D operations with Fconv, ops-nn, CATLASS and Ascend C. For the complete HPDC 2027 experiments and figures, see the [artifact README](artifact/hpdc2027/README.md).

## 1. Prerequisites

- An Ascend 910B NPU, CANN 9.1.0 and `msprof` for profiling.
- Git, CMake 3.19 or newer, a C++17 compiler and Python 3.10 or newer.
- The Fconv build also requires GCC 7.3 or newer, `dos2unix` and `pigz` 2.4 or newer.
- PyTorch and TorchNPU, with the [Fconv source repository](https://github.com/sixt99/ops-nn-fconv-9.1.0) cloned into `../ops-nn-fconv-9.1.0`.
- For image-to-video inference, compatible versions of vLLM, vLLM-Ascend and vLLM-Omni.

## 2. Building Fconv and the Conv3D Benchmark

Run the commands below from the repository root in a dedicated environment. The Fconv installer removes the existing `custom_nn` and `fconv_nn` vendor directories and reinstalls `fconv-npu`.

```bash
export FCONV_SOURCE_PATH="$PWD/../ops-nn-fconv-9.1.0"
python3 -m pip install -r requirements.txt -r "$FCONV_SOURCE_PATH/requirements.txt"
bash "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"   # build and install once
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
bash benchmark/convolution/build.sh
```

This produces `build/convolution/convolution_benchmark`. Repeat the `export` and `source` commands in each new terminal.

For CATLASS and Ascend C, see [Optional backends](#optional-backends).

## 3. Running Image-to-Video Inference

To profile one Wan2.2 TI2V run with Fconv, set `VLLM_WORKSPACE` to the absolute path of the directory containing the `vllm-omni` checkout. It defaults to `/vllm-workspace`.

```bash
export MODEL_DIR=/data/weights
export VLLM_WORKSPACE=/vllm-workspace
hf download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir "$MODEL_DIR/Wan2.2-TI2V-5B-Diffusers"

FCONV_ENABLE=1 bash fconv/run_with_fconv.sh python3 benchmark/run_i2v.py \
    --model "$MODEL_DIR/Wan2.2-TI2V-5B-Diffusers" \
    --runner "$VLLM_WORKSPACE/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py" \
    --image media/shanghai.png --prompt "At midnight, Shanghai's skyscrapers come alive and dance flamenco." \
    --height 480 --width 832 --num-frames 33 --num-inference-steps 30 \
    --guidance-scale 5 --guidance-scale-high 6 --flow-shift 12 --boundary-ratio 0.875 \
    --fps 16 --seed 42 --vae-use-tiling --enable-cpu-offload --msprof
```

- Set `FCONV_ENABLE=0` to run the same configuration with ops-nn.
- Both backends save timestamped runs in `experiments/inference/`. Pass `--experiments-dir PATH` to choose another directory.

After collecting both runs, generate the shape CSVs, plots and video comparison in `results/inference/`.

```bash
python3 analysis/analyse_traces.py --histograms
python3 analysis/analyse_end2end.py
python3 analysis/compare_video_quality.py
```

All three commands accept `--experiments-dir PATH` and `--output-dir PATH`. For a separate ops-nn baseline, add `--conv3d_ops_nn-experiments-dir PATH`.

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

### Optional backends

After step 2, build the adapters from the repository root. CATLASS requires a source checkout. Ascend C uses the headers and libraries included in CANN 9.1.0.

```bash
[ -d ../catlass ] || git clone https://gitcode.com/cann/catlass.git ../catlass
bash benchmark/convolution/conv3d_catlass/build.sh
bash benchmark/convolution/conv3d_ascendc/build.sh

export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
export FCONV_CONV3D_ASCENDC_LIBRARY="$PWD/build/conv3d_ascendc-current/libconv3d_ascendc.so"
```

Repeat both exports in each new terminal. To run the same BF16 shape on all four backends, specify all four flags.

```bash
./build/convolution/convolution_benchmark \
    1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16 \
    --ops-nn --fconv --catlass --ascendc
```

## 5. Benchmarking Shapes From a CSV

To benchmark the FP32 shapes extracted from your traces (FP16 and BF16 are also accepted), run

```bash
python3 benchmark/run_conv3d_sweep.py results/inference/shapes_FP32.csv \
    --fconv --ops-nn --profile-ops-nn
python3 analysis/analyse_conv3d_sweep.py results/standalone/shapes_FP32.csv
```

The benchmark writes logs and profiles to `experiments/standalone/` and measurements to `results/standalone/`. Override these paths with `--experiments-dir` and `--output-dir`. The plotter saves the figure and report beside the CSV and runs without an NPU.
