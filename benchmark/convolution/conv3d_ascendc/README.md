# Official Ascend C Conv3D

First [build and install Fconv](../README.md); sourcing alone does not install it.
Then, from the profiling repository root, with CANN 9.1.0:

```bash
export FCONV_SOURCE_PATH="${FCONV_SOURCE_PATH:-$PWD/../ops-nn-fconv-9.1.0}"
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
bash benchmark/convolution/build.sh
bash benchmark/convolution/conv3d_ascendc/build.sh
export FCONV_CONV3D_ASCENDC_LIBRARY="$PWD/build/conv3d_ascendc-current/libconv3d_ascendc.so"
./build/convolution/convolution_benchmark 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16 --conv3d_ascendc
```

Uses CANN's Conv3D kernel and tiling APIs. Supports BF16/FP16, with or without
bias, and Cin/Cout multiples of 16. FP32/unsupported shapes print a skip message.
Timing includes device packing, convolution and unpacking; host tiling is excluded.
No SDK headers are modified.
