# Convolution comparisons

Install Fconv first. From the profiling repository root:

```bash
export FCONV_SOURCE_PATH="${FCONV_SOURCE_PATH:-$PWD/../ops-nn-fconv-9.1.0}"
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
bash benchmark/convolution/build.sh
./build/convolution/convolution_benchmark 1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16
python3 benchmark/run_fconv_sweep.py results_COMMIT/shapes_BF16.csv
```

Fconv and installed ops-nn always run. Optional flags (can be combined):

- `--conv3d_catlass`: [CATLASS setup](conv3d_catlass/README.md).
- `--conv3d_ascendc`: [Ascend C API setup](conv3d_ascendc/README.md).
- `--conv3d_flaggems`: [FlagGems setup](conv3d_flaggems/README.md).

Bias defaults to enabled; use `--no-bias` or `--bias-dtype=fp32` as needed.
Each backend uses two warm-ups and one timed call. Error statistics report mean
and population variance of absolute errors against ops-nn, without a tolerance verdict.
FlagGems compilation and host transfers are outside its NPU event timing.
