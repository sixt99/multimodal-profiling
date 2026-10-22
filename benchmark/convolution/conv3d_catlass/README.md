# conv3d_catlass plugin

Requires CANN and a CATLASS checkout (`CATLASS_ROOT`, or sibling `../catlass`).
From the profiling repository root, after sourcing your Fconv/CANN environment:

```bash
git clone https://gitcode.com/cann/catlass.git ../catlass
bash benchmark/convolution/build.sh
bash benchmark/convolution/conv3d_catlass/build.sh
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
./build/convolution/convolution_benchmark 1,32,3,3,18 16,32,3,3,3 1,16,1,1,16 bf16 --conv3d_catlass
```

Supports BF16/FP16 with bias on Atlas A2/A3; unsupported cases print a skip message.
Time includes packing, convolution and unpacking. Upstream CATLASS is unchanged.
