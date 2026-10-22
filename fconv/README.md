# Run inference with Fconv

Install Fconv first, then run from this repository root:

```bash
source /workspace/ops-nn-fconv-9.1.0/conv/fconv/pytorch/setup.sh
bash fconv/run_with_fconv.sh python3 your_inference.py
```

The launcher redirects supported `torch.nn.Conv3d` calls to Fconv;
unsupported calls use conv3d_ops_nn.

- `FCONV_ENABLE=0`: disable Fconv.
- `FCONV_SOURCE_PATH`: Fconv checkout used for experiment labels.
- `FCONV_REPORT_AT_EXIT=1`: print usage statistics.

For profiled model runs, see the [inference sweeps](../README.md).
