# Official Ascend C Conv3D

From the profiling repository root, with CANN 9.1.0 sourced:

```bash
bash benchmark/convolution/build.sh
bash benchmark/convolution/conv3d_ascendc/build.sh
export FCONV_CONV3D_ASCENDC_LIBRARY="$PWD/build/conv3d_ascendc-current/libconv3d_ascendc.so"
./build/convolution/convolution_benchmark 1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16 --conv3d_ascendc
```

Uses CANN's Conv3D kernel and tiling APIs. Supports BF16/FP16, with or without
bias, and Cin/Cout multiples of 16. FP32/unsupported shapes print a skip message.
Timing includes device packing, convolution and unpacking; host tiling is excluded.
No SDK headers are modified.
