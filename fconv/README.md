# Run inference with Fconv

Install the `fconv-npu` wheel from `ops-nn-fconv/conv/fconv/pytorch`, then
prefix a Python or server command with the launcher:

```bash
bash fconv/run_with_fconv.sh \
  python examples/vllm_omni/qwen2_5/end2end.py --model_path /path/to/model
```

```bash
bash fconv/run_with_fconv.sh \
  vllm serve /path/to/model
```

The launcher adds this directory to `PYTHONPATH`. Python then imports
`sitecustomize.py`, which patches `torch.nn.Conv3d.forward` before the model
is loaded. Supported calls use `aclnnFconv`; unsupported calls fall back to
the standard Conv3d path. The process prints Fconv and fallback counts when it
exits.

Automatic initialization skips Python's multiprocessing forkserver and resource
tracker entrypoints. This keeps TorchNPU initialization out of infrastructure
helpers without changing signal handlers. When Fconv is enabled in inference,
the startup hook also calls `multiprocessing.set_forkserver_preload([])` so the
server does not reimport the inference script and its accelerator dependencies.
Children still import their main module during normal process preparation.
Ordinary Python scripts and `python -c`
commands still enable Fconv. Workers created through a forkserver do not inherit
the patch; an inference worker using that start method must initialize the bridge
explicitly in its own entrypoint.

All boolean environment variables accept only `0` or `1`:

- `FCONV_ENABLE=1` enables the bridge. The launcher uses this by default.
- `FCONV_REPORT_AT_EXIT=1` prints the call summary.
- `FCONV_STRICT_SHAPES=1` rejects the first unsupported Conv3d.
- `FCONV_LOG_SHAPES=1` logs observed convolution shapes.

The launcher also defaults `PYTORCH_NPU_ALLOC_CONF` to
`expandable_segments:True` to reduce allocator fragmentation. An explicitly
supplied allocator configuration is preserved.
