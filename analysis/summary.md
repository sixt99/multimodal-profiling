# Some conclusions
 - The vast majority of NPU computation is MATMUL.
 - It will be significantly hard reducing inference time by optimizing kernels other than MATMUL.
 - In VLLM-Omni, AUDIO -> TEXT modality spends more than 20 seconds in the warmup of the conv1d CPU launch.
 - The computation in NPU doesn’t seem to be dense enough. There are Free calls between computation.
 - All the problems identified do not seem to be solvable by writing better AscendC kernels.
