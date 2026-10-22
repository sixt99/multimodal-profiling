# FlagGems Conv3D

Requires CANN, PyTorch and `torch_npu`.
First [build and install Fconv](../README.md); sourcing alone does not install it.
Then, from the profiling repo root:

```bash
export FCONV_SOURCE_PATH="${FCONV_SOURCE_PATH:-$PWD/../ops-nn-fconv-9.1.0}"
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
bash benchmark/convolution/build.sh
python3 -m pip download --only-binary=:all: --dest ../flaggems-packages \
  --extra-index-url https://resource.flagos.net/repository/flagos-pypi-ascend/simple \
  flag_gems 'flagtree==0.7.0+ascend3.5' decorator attrs psutil 'cann-shmem==1.6.0'
bash benchmark/convolution/conv3d_flaggems/build.sh
export FCONV_PYTHON="$PWD/build/conv3d_flaggems-venv/bin/python"
./build/convolution/convolution_benchmark 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16 --conv3d_flaggems
```

Download on the target machine using the same Python version as the build.
`build.sh` installs only from local packages, reusing your PyTorch/NPU stack in
a separate environment. Pass a package directory or set `FLAGGEMS_PACKAGES` to
override `../flaggems-packages`. Uses upstream's CANN 9.0 dependency configuration;
the warm-up checks one BF16 shape on your machine. Other shapes compile on first use.
The adapter calls the unmodified Python operator; no C++ plugin is needed.

[Upstream installation](https://flagos-ai.github.io/FlagGems/getting-started/install/).
