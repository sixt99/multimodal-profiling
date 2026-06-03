export TASK_QUEUE_ENABLE=1
export OMP_NUM_THREADS=1
export SOC_VERSION=ascend910b4
export PYTHONUNBUFFERED=1 
#source /usr/local/Ascend/ascend-toolkit/set_env.sh
#export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:${LD_PRELOAD:-}
mkdir -p /tmp/out
python3 -u end2end.py \
    --query-type text \
    --output-wav $PWD/out \
    --stage-init-timeout 600 \
    --init-timeout 1200 \
    --log-stats
