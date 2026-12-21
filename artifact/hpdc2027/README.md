# HPDC 2027 Artifact

This folder contains the scripts to reproduce the image-to-video inference experiments and standalone Conv3D benchmarks on Ascend NPUs.

## 1. Prerequisites

- An Ascend 910B NPU, CANN 9.1.0 and `msprof` on your `PATH`.
- Git, CMake 3.19 or newer, a C++17 compiler and Python 3.10 or newer.
- The Fconv build also requires GCC 7.3 or newer, `dos2unix` and `pigz` 2.4 or newer.
- PyTorch and TorchNPU compatible with Fconv. The reference checkout specifies PyTorch 2.10.0 and TorchNPU 2.10.0.post4.
- For image-to-video inference only, install vLLM, vLLM-Ascend and vLLM-Omni in the inference environment. The scripts expect the vLLM-Omni source checkout at `/vllm-workspace/vllm-omni` by default. vLLM and vLLM-Ascend have no required checkout paths.
- Clone [ops-nn-fconv-9.1.0](https://github.com/sixt99/ops-nn-fconv-9.1.0) into `../ops-nn-fconv-9.1.0`. The reference experiments used commit [`1c4bd98f7376`](https://github.com/sixt99/ops-nn-fconv-9.1.0/commit/1c4bd98f7376).

## 2. Building Fconv and the Benchmarks

**Use a dedicated CANN installation.** The Fconv installer removes the existing `custom_nn` and `fconv_nn` vendor directories and reinstalls `fconv-npu`.

The ops-nn baseline uses CANN’s `aclnnConvolution` through `libopapi_nn.so`. No separate ops-nn build is needed. The `ops-nn-fconv-9.1.0` checkout supplies the custom Fconv operator.

From the `multimodal-profiling` root, install both repositories’ Python requirements, then build Fconv and the benchmarks.

```bash
export FCONV_SOURCE_PATH="$PWD/../ops-nn-fconv-9.1.0"
python3 -m pip install -r requirements.txt -r "$FCONV_SOURCE_PATH/requirements.txt"
bash "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"   # build and install once
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"

[ -d ../catlass ] || git clone https://gitcode.com/cann/catlass.git ../catlass
bash benchmark/convolution/build.sh
bash benchmark/convolution/conv3d_catlass/build.sh
bash benchmark/convolution/conv3d_ascendc/build.sh
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
export FCONV_CONV3D_ASCENDC_LIBRARY="$PWD/build/conv3d_ascendc-current/libconv3d_ascendc.so"

cd artifact/hpdc2027
```

Run all remaining commands from **`artifact/hpdc2027/`**. In a new terminal, repeat the `export` and `source` commands from the repository root before changing directories.

## 3. Downloading Models and Patching the VAE

**Standalone only?** After step 2, go directly to [Standalone Conv3D Benchmarks](#standalone-conv3d-benchmarks). You can skip model downloads, VAE patching and inference.

Set `VLLM_WORKSPACE` to the absolute path of the directory containing `vllm-omni`. The VAE patcher edits that checkout, and the inference launcher runs `$VLLM_WORKSPACE/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py`. Use the same setting for both steps.

```bash
export MODEL_DIR=/data/weights
export VLLM_WORKSPACE=/vllm-workspace
python3 download_models.py
python3 ../../benchmark/patch_vae_dtype.py --check   # preview changes
python3 ../../benchmark/patch_vae_dtype.py           # apply patch
```

- Downloads HunyuanVideo 1.5, SANA-Video, Wan2.1 VACE and Wan2.2 TI2V.
- The patch enables VAE precision selection in the Wan and Hunyuan loaders under `$VLLM_WORKSPACE/vllm-omni`. Restart any running inference processes after patching.

## 4. Running Experiments

### Image-to-Video Inference

Run both commands in the inference environment. If you already have both sets of traces and videos, skip to [Inference Analysis](#inference-analysis).

```bash
VAE_DTYPE=fp32 FCONV_ENABLE="0 1" ./run_inference.sh
VAE_DTYPE=bf16 FCONV_ENABLE="0 1" ./run_inference.sh
```

- Runs 204 configurations per precision with both ops-nn and Fconv (816 runs in total). Set `ASCEND_RT_VISIBLE_DEVICES` to select the NPUs (default `0`).
- Saves traces and videos in `experiments_conv3d_ops_nn_inference/` and `experiments_<commit>_inference/`.

### Inference Analysis

```bash
./analyse_inference.sh
```

- Generates the trace plots, histograms, end-to-end comparisons and video quality results.
- Writes `shapes_FP32.csv` and `shapes_BF16.csv` to `results_<commit>_inference/`. Wait for the script to finish before starting the standalone benchmarks.

### Standalone Conv3D Benchmarks

```bash
./run_standalone.sh --profile-ops-nn
```

- Benchmarks the extracted shapes with ops-nn, Fconv, CATLASS and Ascend C where supported. The reference contains 2,016 FP32 and 1,711 BF16 shapes.
- Writes measurement CSVs to `results_<commit>_standalone/` and logs and profiles to `experiments_<commit>_standalone/<timestamp>/`.

The launcher first looks for `results_<commit>_inference/`. If that folder is missing, it announces and uses the matching `GT_results_<commit>_inference/` or the only available reference folder. On a fresh clone this is `GT_results_1c4bd98f7376_inference/`.

Set `SWEEP_INPUT_DIR` to choose a specific folder. Both CSVs must come from the same folder. An incomplete folder or an invalid override stops the sweep.

### Standalone Analysis

```bash
python3 analyse_standalone.py
```

- Reads `shapes_FP32.csv` and `shapes_BF16.csv` from `results_<commit>_standalone/` and saves the throughput and speedup figures and reports there.
- Requires no NPU. Use `--dtype BF16` or `--dtype FP32` for one precision, or `--results-dir PATH` to select a saved standalone directory.

## 5. Outputs

`<commit>` is the label printed by `python3 paths.py`. It defaults to the Fconv checkout revision. `<D>` is `FP32` or `BF16`, referring to the VAE precision for end-to-end results and the operator dtype for Conv3D results.

| File | Produced by | Description |
|---|---|---|
| `results_<commit>_inference/shapes_<D>.csv` | `analyse_traces.py` | Inference measurements and standalone inputs |
| `results_<commit>_inference/convolution_share_<D>.csv` | `analyse_traces.py` | Time spent in Conv3D per trace |
| `results_<commit>_inference/trace_analysis_<D>.png` | `analyse_traces.py` | Conv3D throughput |
| `results_<commit>_inference/trace_histograms_<D>.png` | `analyse_traces.py` | Throughput distributions |
| `results_<commit>_inference/end2end_comparison_VAE_<D>.{png,csv}` | `analyse_end2end.py` | End-to-end performance |
| `results_<commit>_inference/report_end2end_VAE_<D>.txt` | `analyse_end2end.py` | Matched run details |
| `results_<commit>_inference/video_quality.csv` | `compare_video_quality.py` | Video quality comparison |
| `results_<commit>_standalone/shapes_<D>.csv` | `run_conv3d_sweep.py` | Standalone timings and errors |
| `results_<commit>_standalone/convolution_sweep_analysis_<D>.png` | `analyse_conv3d_sweep.py` | Throughput and speedup |
| `results_<commit>_standalone/convolution_sweep_report_<D>.txt` | `analyse_conv3d_sweep.py` | Standalone summary |

## 6. Notes

- `GT_results_1c4bd98f7376_inference/` contains the reference shape CSVs and trace figures. Raw experiments are excluded from Git.
- Use `./run_standalone.sh --profile-ops-nn --dry-run` to preview commands with the Fconv source checkout. The preview requires neither a compiled benchmark nor `msprof`. Use `--rerun-existing` to repeat completed measurements.

<details>
<summary>Regenerating figures from saved results</summary>

**Inference plots and histograms** from the supplied CSVs, without an NPU. From `artifact/hpdc2027/`, run `python3 -m pip install -r ../../requirements.txt` once, then run

```bash
for d in FP32 BF16; do
  python3 ../../analysis/analyse_traces.py --dtype "$d" --histograms \
    --trace-shapes-csv "GT_results_1c4bd98f7376_inference/shapes_${d}.csv" \
    --output-dir results_1c4bd98f7376_inference
done
```

The plots go to `results_1c4bd98f7376_inference/`. End-to-end plots require raw runs. With both experiment folders available, run `./analyse_inference.sh` again.

**Standalone figures and reports** can be regenerated with `python3 analyse_standalone.py`. To combine inference timings for ops-nn and Fconv with standalone CATLASS and Ascend C timings, run

```bash
python3 analyse_standalone.py --get-data-from-inference-traces
```

The comparison uses the same reference fallback and adds `_inference` to the output filenames. To force the supplied reference, add `--inference-traces-dir GT_results_1c4bd98f7376_inference`.

**Optional end-to-end histograms and ops-nn preprocessing breakdown** from raw traces

```bash
commit=$(python3 paths.py)
I="results_${commit}_inference"
python3 ../../analysis/analyse_end2end.py --histogram \
  --experiments-dir "experiments_${commit}_inference" \
  --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn_inference \
  --plot-output "$I/end2end_histogram.png" --output "$I/end2end_histogram.csv" \
  --report-output "$I/report_histogram.txt"
python3 ../../analysis/analyse_ops_nn_preprocessing.py experiments_conv3d_ops_nn_inference \
  --output "$I/ops_nn_trace_preprocessing.csv"
```

</details>
