# Multimodal profiling

Profile Ascend inference and compare Fconv with conv3d_ops_nn.
Run commands from this repository root.

## Setup

Use a compatible PyTorch/TorchNPU and vLLM/vLLM-Ascend/vLLM-Omni environment,
with model weights available locally. Install the helper dependencies:

```bash
python3 -m pip install -r requirements.txt
export FCONV_SOURCE_PATH="${FCONV_SOURCE_PATH:-$PWD/../ops-nn-fconv-9.1.0}"
bash "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh" # once: build and install Fconv
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
```

Fconv must be built and installed before building the comparison executable.
`source` alone only loads its environment. See [setup instructions](../ops-nn-fconv-9.1.0/conv/fconv/pytorch/README.md).

## Inference sweeps

Edit model paths and sweep settings in `benchmark/run_i2v_sweep.sh`, then run:

```bash
FCONV_ENABLE=0 bash benchmark/run_i2v_sweep.sh
FCONV_ENABLE=1 bash benchmark/run_i2v_sweep.sh
```

Traces go to `experiments_conv3d_ops_nn/` and `experiments_<commit>/`.
Set `ASCEND_RT_VISIBLE_DEVICES` to choose the NPU (default: 0).

## Analyse traces

Replace `COMMIT` with the suffix of your experiment directory:

```bash
python3 analysis/analyse_traces.py --fconv-experiments-dir experiments_COMMIT --conv3d_ops_nn-experiments-dir experiments_conv3d_ops_nn
python3 analysis/analyse_end2end.py --experiments-dir experiments_COMMIT
```

Results and shape CSVs go to `results_<commit>/`.
Trace analysis does not merge standalone convolution sweep results.

## Benchmark individual shapes

```bash
bash benchmark/convolution/build.sh
python3 benchmark/run_fconv_sweep.py results_COMMIT/shapes_BF16.csv --fconv-source "$FCONV_SOURCE_PATH"
```

Optional comparisons: `--conv3d_catlass`, `--conv3d_ascendc`, `--conv3d_flaggems`
(flags can be combined). Comparison code and backend setup live in
[benchmark/convolution](benchmark/convolution/README.md).
Optional backend columns appear only when requested; each speedup is backend time / Fconv time.
Results go to `results_<commit>/fconv_sweep/`; logs go to
`experiments_<commit>/fconv_sweep/`. Bias defaults to enabled when unspecified.
Use `--help` for script options.

- [Fconv inference bridge](fconv/README.md)
- [Model examples](examples/README.md)
