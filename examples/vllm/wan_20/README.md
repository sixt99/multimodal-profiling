To use with MindSD  (based on https://mp.weixin.qq.com/s/xIKAZBbL5IPiCMlniW1Bgw)

```
# 编译MindIE SD
git clone https://gitcode.com/Ascend/MindIE-SD.git && cd MindIE-SD
pip install build wheel
```
Support for 950 is not good on A3 so:
```
# ZRC: in build/build_ops.sh -->  From -c 'ascend910;ascend910b;ascend910_93;ascend950'  to  -c 'ascend910_93
# ZRC: in build/build_ops.sh -->  From  -n 'laser_attention;la_preprocess;ada_block_sparse_attention;sparse_block_estimate;quant_flash_attn;quant_flash_attn_metadata'  to 'laser_attention;la_preprocess;ada_block_sparse_attention;sparse_block_estimate''
```
THen
```
python -m build --wheel --no-isolation
```
triton is of course giving problem so
```
pip uninstall triton-ascend
pip install --no-cache-dir "triton-ascend==3.2.1" --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi   --trusted-host mirrors.huaweicloud.com       --trusted-host pypi.org --trusted-host files.pythonhosted.org
```
and finally
```
cd dist
pip install mindiesd-*.whl
```


To use it, uncomment
```
export MINDIE_SD_FA_TYPE=ascend_laser_attention
```
in start.sh
