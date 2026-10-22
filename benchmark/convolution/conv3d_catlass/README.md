# conv3d_catlass plugin

Requires CANN and a CATLASS checkout (`CATLASS_ROOT`, or sibling `../catlass`).
First [build and install Fconv](../README.md); sourcing alone does not install it.
Then, from the profiling repository root:

```bash
export FCONV_SOURCE_PATH="${FCONV_SOURCE_PATH:-$PWD/../ops-nn-fconv-9.1.0}"
source "$FCONV_SOURCE_PATH/conv/fconv/pytorch/setup.sh"
git clone https://gitcode.com/cann/catlass.git ../catlass
bash benchmark/convolution/build.sh
bash benchmark/convolution/conv3d_catlass/build.sh
export FCONV_CONV3D_CATLASS_LIBRARY="$PWD/build/conv3d_catlass-current/libconv3d_catlass.so"
./build/convolution/convolution_benchmark 1,1024,20,42,130 2048,1024,3,3,3 1,2048,18,40,128 bf16 --conv3d_catlass
```

Supports BF16/FP16 with bias on Atlas A2/A3; unsupported cases print a skip message.
Time includes packing, convolution and unpacking. Upstream CATLASS is unchanged.
