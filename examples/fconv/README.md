# Run multimodal inference with Fconv

Install the `fconv-npu` wheel from `ops-nn-fconv/conv/fconv/pytorch` in the inference
environment, then prefix an existing Python or console command with the launcher:

```bash
bash examples/fconv/run_with_fconv.sh \
  python examples/vllm/qwen2_5_omni_end2end.py --model_path /path/to/model
```

It can also wrap a server command:

```bash
bash examples/fconv/run_with_fconv.sh \
  vllm serve /path/to/model
```

The launcher installs a Python `sitecustomize` hook which patches
`torch.nn.Conv3d.forward` before model imports. Supported calls use
`aclnnFconv`; unsupported calls retain standard Conv3d behavior. A summary is
printed at process exit. A nonzero `fconv_calls` value proves that inference
actually exercised Fconv.

The launcher defaults `PYTORCH_NPU_ALLOC_CONF` to
`expandable_segments:True` to reduce allocator fragmentation from the large,
varying activation sizes used by video VAEs. An explicitly supplied allocator
configuration is preserved.

For validation, set `FCONV_STRICT_SHAPES=1` to reject the first unsupported
Conv3d instead of falling back.

The current kernel is FP32-only. To prove replacement in BF16/FP16 models, use
`FCONV_ALLOW_DTYPE_CAST=1`; the wrapper runs eligible convolutions through Fconv
in FP32 and casts outputs back. This is an integration bridge, not a meaningful
performance configuration.

The image-to-video benchmark leaves both profilers disabled unless `--msprof`
or `--torch-profiler` is explicitly selected. Profiling changes memory usage
and should not be enabled for capacity-sensitive timing runs.
