# HPDC 2027 Artifact

This folder contains the scripts to reproduce the image-to-video inference experiments and standalone Conv3D benchmarks on Ascend NPUs.

## 1. Prerequisites

- An Ascend NPU (910B for the reference experiments), CANN 9.1.0 and `msprof`.
- A compatible PyTorch/TorchNPU, vLLM, vLLM-Ascend and vLLM-Omni environment.
- The Fconv source checkout in `../ops-nn-fconv-9.1.0`. The reference experiments used commit `1c4bd98f7376`.

## 2. Building Fconv and the Benchmarks

From the repository root, run

```bash
python3 -m pip install -r requirements.txt
export FCONV_SOURCE_PATH="$PWD/../ops-nn-fconv-9.1.0"
bash "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"   # build and install once
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"

git clone https://gitcode.com/cann/catlass.git ../catlass   # skip if already cloned
bash benchmark/convolution/build.sh
bash benchmark/convolution/conv3d_catlass/build.sh
bash benchmark/convolution/conv3d_ascendc/build.sh
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
export FCONV_CONV3D_ASCENDC_LIBRARY="$PWD/build/conv3d_ascendc-current/libconv3d_ascendc.so"

cd artifact/hpdc2027
```

Run all remaining commands from **`artifact/hpdc2027/`**. In a new terminal, repeat the `export` and `source` commands from the repository root before changing directories.

## 3. Downloading Models and Patching the VAE

```bash
export MODEL_DIR=/data/weights
python3 download_models.py
python3 ../../benchmark/patch_vae_dtype.py --check   # preview changes
python3 ../../benchmark/patch_vae_dtype.py           # apply patch
```

- Downloads HunyuanVideo 1.5, SANA-Video, Wan2.1 VACE and Wan2.2 TI2V.
- The patch enables VAE precision selection in the Wan and Hunyuan loaders under `/vllm-workspace/vllm-omni`. Restart any running inference processes after patching.

## 4. Running Experiments

### Image-to-Video Inference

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
- Saves logs and profiles in `experiments_<commit>_standalone/` and automatically generates the figures and reports in `results_<commit>_standalone/`.

To skip inference and benchmark the supplied reference shapes directly, run

```bash
SWEEP_INPUT_DIR=GT_results_1c4bd98f7376_inference ./run_standalone.sh --profile-ops-nn
```

## 5. Outputs

`<commit>` is the Fconv revision printed by `python3 paths.py`. `<D>` is `FP32` or `BF16`.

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
- Add `--dry-run` to preview the standalone commands or `--rerun-existing` to repeat completed measurements.

<details>
<summary>Regenerating figures from saved results</summary>

**Inference plots and histograms** from the supplied CSVs, without an NPU

```bash
for d in FP32 BF16; do
  python3 ../../analysis/analyse_traces.py --dtype "$d" --histograms \
    --trace-shapes-csv "GT_results_1c4bd98f7376_inference/shapes_${d}.csv"
done
```

The plots go to `results_1c4bd98f7376_inference/`. End-to-end plots require raw runs. With both experiment folders available, run `./analyse_inference.sh` again.

**Standalone figures and reports** from completed benchmarks

```bash
S="results_$(python3 paths.py)_standalone"
for d in FP32 BF16; do
  python3 ../../analysis/analyse_conv3d_sweep.py "$S/shapes_${d}.csv" \
    --output "$S/convolution_sweep_analysis_${d}.png" \
    --report "$S/convolution_sweep_report_${d}.txt"
done
```

**Optional comparisons** using inference timings for ops-nn and Fconv alongside standalone CATLASS and Ascend C timings

```bash
I="results_$(python3 paths.py)_inference"   # or GT_results_1c4bd98f7376_inference
S="results_$(python3 paths.py)_standalone"
for d in FP32 BF16; do
  python3 ../../analysis/analyse_conv3d_sweep.py "$S/shapes_${d}.csv" \
    --get-data-from-inference-traces --inference-traces-dir "$I" \
    --output "$S/convolution_sweep_analysis_${d}_inference.png" \
    --report "$S/convolution_sweep_report_${d}_inference.txt"
done
```

**Optional end-to-end histograms and ops-nn preprocessing breakdown** from raw traces

```bash
I="results_$(python3 paths.py)_inference"
python3 ../../analysis/analyse_end2end.py --histogram \
  --plot-output "$I/end2end_histogram.png" --output "$I/end2end_histogram.csv" \
  --report-output "$I/report_histogram.txt"
python3 ../../analysis/analyse_ops_nn_preprocessing.py experiments_conv3d_ops_nn_inference \
  --output "$I/ops_nn_trace_preprocessing.csv"
```

</details>
