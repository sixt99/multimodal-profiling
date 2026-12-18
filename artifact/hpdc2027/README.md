# HPDC 2027 reproduction guide

## Run from this folder

After setup, open Bash in `artifact/hpdc2027/`. All three launchers read and write their experiment and result folders here. Only saved reference results use the `GT_` prefix.

```bash
VAE_DTYPE=fp32 FCONV_ENABLE="0 1" bash run_inference.sh
VAE_DTYPE=bf16 FCONV_ENABLE="0 1" bash run_inference.sh
bash analyse_inference.sh
bash run_standalone.sh --profile-ops-nn
```

If `experiments_conv3d_ops_nn_inference/` and `experiments_1c4bd98f7376_inference/` already contain the raw runs, start with `COMMIT_LABEL=1c4bd98f7376 bash analyse_inference.sh`. To benchmark the reference CSVs directly from here, run `SWEEP_INPUT_DIR=GT_results_1c4bd98f7376_inference bash run_standalone.sh --profile-ops-nn` after building the benchmark.

## Detailed instructions from the repository root

For the rest of this guide, run commands in **Bash from the repository root** (`cd ../..` from this folder). Keep the same shell so the paths below stay defined.

| Goal | Start here | Required input |
|---|---|---|
| Reproduce all experiments and figures | [1. Set up Ascend](#1-set-up-ascend), then steps 2–5 | Ascend machine, model weights and Fconv source |
| Analyze saved inference runs | [3. Analyze inference](#3-analyze-inference) | Both raw experiment directories |
| Benchmark the reference shapes | Steps 1 and 4, then [5. Run standalone Conv3D](#5-run-standalone-conv3d) | Two reference shape CSVs and an Ascend machine |
| Redraw the four reference trace figures | [Redraw figures from CSVs](#redraw-figures-from-csvs) | Python dependencies and the two reference shape CSVs |
| Redraw standalone figures | [Standalone plots](#standalone-plots) | Completed standalone measurement CSVs |

## Directory map

Define these variables first, including when you skip directly to a later step. The example uses the reference Fconv revision. For a different checkout, use its 12-character commit ID throughout.

```bash
python3 -m pip install -r requirements.txt
A=artifact/hpdc2027
export COMMIT_LABEL=1c4bd98f7376
GT="$A/GT_results_1c4bd98f7376_inference"
OPS="$A/experiments_conv3d_ops_nn_inference"
FC="$A/experiments_${COMMIT_LABEL}_inference"
I="$A/results_${COMMIT_LABEL}_inference"
S="$A/results_${COMMIT_LABEL}_standalone"
```

| Path relative to `artifact/hpdc2027/` | Contents |
|---|---|
| `GT_results_1c4bd98f7376_inference/` | Saved reference summaries and trace plots. The end-to-end report is partial. |
| `experiments_conv3d_ops_nn_inference/<timestamp>/` | Shared ops-nn baseline. Each completed profiled run contains `run.json`, `output.mp4` and `PROF_*/mindstudio_profiler_output/op_summary*.csv`. |
| `experiments_<commit>_inference/<timestamp>/` | Matching Fconv runs with the same file layout |
| `results_<commit>_inference/` (`$I`) | Inference figures, reports and the **input shapes** for standalone benchmarking |
| `experiments_<commit>_standalone/<timestamp>/` | Standalone `run.json`, `sweep.log` and per-case `ops_nn_profiles/<index>/device_tasks.csv` for successful profiles |
| `results_<commit>_standalone/` (`$S`) | Standalone **measurements**, figures and reports |

**Keep `GT_` directories unchanged.** New runs write to unprefixed directories. Raw experiment directories are Git-ignored. A fresh clone needs step 2 to regenerate raw traces and videos. There is no bundled standalone reference. The two `shapes_BF16.csv` files in `$I` and `$S` have different measurements, as do the FP32 files.

[paths.py](paths.py) uses `COMMIT_LABEL`, then `FCONV_GIT_COMMIT`, then the Fconv checkout. Setting a label only selects the directory names. It does not check out or build that revision.

## 1. Set up Ascend

Use an Ascend environment with CANN 9.1.0, `msprof`, compatible PyTorch/TorchNPU and the Fconv checkout. The reference build targets Ascend 910B. Inference also needs vLLM, vLLM-Ascend and vLLM-Omni. Adjust the sibling checkout path if necessary. Check that the printed revision matches `COMMIT_LABEL` before collecting measurements.

```bash
export FCONV_SOURCE_PATH="$PWD/../ops-nn-fconv-9.1.0"
git -C "$FCONV_SOURCE_PATH" rev-parse --short=12 HEAD
export ASCEND_RT_VISIBLE_DEVICES=0
bash "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
command -v msprof
```

Run the build once per revision. Source the environment in each new terminal. If you only need standalone measurements, continue at step 4.

## 2. Collect inference traces and videos

Inside the inference container, download the four checkpoints and preview the VAE precision patch. The patch changes four Wan/Hunyuan loader arguments in the external checkout and saves backups. Restart existing inference processes after applying it.

```bash
export MODEL_DIR=/data/weights
python3 "$A/download_models.py"
python3 benchmark/patch_vae_dtype.py --check
python3 benchmark/patch_vae_dtype.py
```

[run_inference.sh](run_inference.sh) contains the model paths, prompt, resolutions, frame counts and inference steps. It uses `media/shanghai.png` and calls [benchmark/run_i2v.py](../../benchmark/run_i2v.py). The default `RUNNER` is `/vllm-workspace/vllm-omni/examples/offline_inference/image_to_video/image_to_video.py`. For another checkout, set `RUNNER` and pass `--source-root` to both patch commands. If weights are elsewhere, set `MODEL_DIR` to the same absolute directory for both download and inference.

**Run both VAE precisions.** Each command requests both backends in order, ops-nn (`0`) then Fconv (`1`).

```bash
VAE_DTYPE=fp32 FCONV_ENABLE="0 1" ENABLE_MSPROF=1 bash "$A/run_inference.sh"
VAE_DTYPE=bf16 FCONV_ENABLE="0 1" ENABLE_MSPROF=1 bash "$A/run_inference.sh"
```

With the default matrix and one repetition, each precision schedules 72 Hunyuan, 24 SANA, 36 Wan VACE and 72 Wan TI2V configurations per backend. That gives **204 configurations × 2 precisions × 2 backends = 816 runs**. Check `$OPS` and `$FC` for 408 completed runs each. The launcher skips matching completed runs by default. `SKIP_EXISTING=0` forces new runs and can create duplicates. Use `KEEP_MSPROF_OUTPUT=1` if you need more than the retained operator summaries.

## 3. Analyze inference

After both commands finish, run

```bash
bash "$A/analyse_inference.sh"
```

The launcher reads `$OPS` and `$FC`, starts three analyses in parallel and waits for all three. Check `$I/analysis-logs/{traces,end2end,video_quality}.log` for errors. Wait for successful completion before using the CSVs.

| Generator | Files written under `$I/` for `D = FP32, BF16` |
|---|---|
| [analyse_traces.py](../../analysis/analyse_traces.py) | `trace_analysis_D.png`, `trace_histograms_D.png`, `convolution_share_D.csv`, `shapes_D.csv` |
| [analyse_end2end.py](../../analysis/analyse_end2end.py) | `end2end_comparison_VAE_D.png`, `end2end_comparison_VAE_D.csv`, `report_end2end_VAE_D.txt` |
| [compare_video_quality.py](../../analysis/compare_video_quality.py) | `video_quality.csv` for matched videos across both precisions |

Trace figures group by **operator dtype**. End-to-end figures group by **VAE precision** from `run.json`. Video quality requires the original videos. The shape CSVs alone cannot reconstruct end-to-end timings or video quality.

### Run individual analyses

The following commands use the same local experiment folders as `analyse_inference.sh`. Run only the analysis you need.

```bash
python3 analysis/analyse_traces.py --histograms \
  --fconv-experiments-dir "$FC" --conv3d_ops_nn-experiments-dir "$OPS"
python3 analysis/analyse_end2end.py \
  --experiments-dir "$FC" --conv3d_ops_nn-experiments-dir "$OPS"
python3 analysis/compare_video_quality.py \
  --experiments-dir "$FC" --conv3d_ops_nn-experiments-dir "$OPS"
```

### Optional inference figures and data

For the end-to-end histogram variant and a separate ops-nn layout breakdown, run the following on fresh traces. Separate output names preserve the default end-to-end figures.

```bash
python3 analysis/analyse_end2end.py --histogram \
  --experiments-dir "$FC" --conv3d_ops_nn-experiments-dir "$OPS" \
  --plot-output "$I/end2end_histogram.png" \
  --output "$I/end2end_histogram.csv" --report-output "$I/report_histogram.txt"
python3 analysis/analyse_ops_nn_preprocessing.py "$OPS" \
  --output "$I/ops_nn_trace_preprocessing.csv"
```

The histogram plots are `$I/end2end_histogram_VAE_FP32.png` and `$I/end2end_histogram_VAE_BF16.png`. The preprocessing CSV summarizes inference tasks. Step 5 measures standalone ops-nn separately.

## 4. Build the standalone benchmark and adapters

Complete step 1 first. Use an Atlas A2/A3 machine for CATLASS. Clone CATLASS only if you do not already have the checkout. Record its revision with your results.

```bash
git clone https://gitcode.com/cann/catlass.git ../catlass
git -C ../catlass rev-parse HEAD
bash benchmark/convolution/build.sh
bash benchmark/convolution/conv3d_catlass/build.sh "$PWD/../catlass"
bash benchmark/convolution/conv3d_ascendc/build.sh
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
export FCONV_CONV3D_ASCENDC_LIBRARY="$PWD/build/conv3d_ascendc-current/libconv3d_ascendc.so"
```

Repeat both library exports in each new benchmark shell. To check a single BF16 shape before launching the full run, use

```bash
./build/convolution/convolution_benchmark \
  1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16 \
  --ops-nn --fconv --catlass --ascendc
```

## 5. Run standalone Conv3D

Choose **one** source for the two input CSVs. Use `inputs="$I"` after step 3. Use `inputs="$GT"` to benchmark the supplied reference shapes directly without collecting inference traces.

```bash
inputs="$I"
# To use the saved reference instead, uncomment the next line.
# inputs="$GT"
wc -l "$inputs/shapes_FP32.csv" "$inputs/shapes_BF16.csv"
SWEEP_INPUT_DIR="$inputs" bash "$A/run_standalone.sh" --profile-ops-nn --dry-run
SWEEP_INPUT_DIR="$inputs" bash "$A/run_standalone.sh" --profile-ops-nn
```

The reference has **2,016 FP32 + 1,711 BF16 = 3,727 shapes**. The line counts include one header per file. A dry run previews commands. The second invocation performs the measurements and generates figures.

[run_standalone.sh](run_standalone.sh) calls [run_conv3d_sweep.py](../../benchmark/run_conv3d_sweep.py) for both CSVs, then [analyse_conv3d_sweep.py](../../analysis/analyse_conv3d_sweep.py) once per dtype. The benchmark averages three measured calls after two warm-ups. `--profile-ops-nn` adds a separate `msprof` capture for the ops-nn breakdown. CATLASS and Ascend C use device events. Fconv measures input, weights and combined preprocessing separately.

| Output under `$S/` | Purpose |
|---|---|
| `shapes_FP32.csv`, `shapes_BF16.csv` | Measurements keyed by `dtype`, `shape` and `has_bias` |
| `convolution_sweep_analysis_FP32.png`, `convolution_sweep_analysis_BF16.png` | Throughput and speedup figures |
| `convolution_sweep_report_FP32.txt`, `convolution_sweep_report_BF16.txt` | Numerical summaries |

Unsupported combinations can leave backend columns empty. CATLASS and Ascend C skip FP32. For missing profiler values inspect `ops_nn_profile_error` in the timestamped `run.json` and the adjacent `sweep.log`. A failed sweep can leave partial CSVs before plotting starts. Repeat the command to resume. Add `--rerun-existing` to remeasure existing cases, especially when changing benchmark versions. See the [benchmark details](../../README.md#convolution-benchmarks) for eligibility and timing columns.

## Redraw figures from CSVs

These commands run in the repository root with the [directory map](#directory-map) variables. They require no NPU. Specify the output paths to keep plots separate from the reference files.

### Inference trace plots

This produces `trace_analysis_FP32.png`, `trace_histograms_FP32.png` and their BF16 equivalents under `$I`. Change `src="$GT"` to `src="$I"` to plot your own inference CSVs. Use step 3 for the original raw-trace analysis.

```bash
src="$GT"
mkdir -p "$I"
for d in FP32 BF16; do
  python3 analysis/analyse_traces.py --dtype "$d" --histograms \
    --trace-shapes-csv "$src/shapes_${d}.csv" --output "$I/trace_analysis.png"
done
```

### Standalone plots

After step 5, regenerate both standalone figures and reports without rerunning the benchmark.

```bash
for d in FP32 BF16; do
  python3 analysis/analyse_conv3d_sweep.py "$S/shapes_${d}.csv" \
    --output "$S/convolution_sweep_analysis_${d}.png" \
    --report "$S/convolution_sweep_report_${d}.txt"
done
```

### Combine inference and standalone measurements

This optional figure takes ops-nn and Fconv from inference, and CATLASS and Ascend C from standalone runs. Match the inference directory to the inputs used in step 5. Use `src="$GT"` for reference shapes. The extra `_inference` suffix preserves the standalone plots and reports.

```bash
src="$I"
for d in FP32 BF16; do
  python3 analysis/analyse_conv3d_sweep.py "$S/shapes_${d}.csv" \
    --get-data-from-inference-traces --inference-traces-dir "$src" \
    --output "$S/convolution_sweep_analysis_${d}_inference.png" \
    --report "$S/convolution_sweep_report_${d}_inference.txt"
done
```
