#!/bin/bash
# CONDA

# 打印当前激活的conda环境名称
echo "当前激活的conda环境名称："
echo "${CONDA_PREFIX##*/}"

# CUDA
# export CUDA_HOME=/usr/local/cuda-12.1

# TOKENIZERS
export TOKENIZERS_PARALLELISM=true
export CUDA_VISIBLE_DEVICES=1,6,7
# MA preset envstmux attach -t ghy
MASTER_HOST="$VC_WORKER_HOSTS"
MASTER_ADDR="${VC_WORKER_HOSTS%%,*}"
NNODES="$MA_NUM_HOSTS"
NODE_RANK="$VC_TASK_INDEX"
NGPUS_PER_NODE="$MA_NUM_GPUS"

# local set
MASTER_HOST=$(ip addr | awk '/^[0-9]+: / {}; /inet.*global/ {print gensub(/(.*)\/(.*)/, "\\1", "g", $2)}')
# MASTER_HOST=$(hostname -I)

MASTER_HOST="127.0.0.1"

MASTER_ADDR=$MASTER_HOST
NNODES="1"
NODE_RANK="0"
NGPUS_PER_NODE="3" #changed by ghy


# self-define, it can be changed to >=10000 port
MASTER_PORT="50499"


# replace ${MA_JOB_DIR}/code/torch_ddp.py to the actutal training script
# ====================== PYTHON SCRIPT ======================================
CODE_PATH=/mnt/nfs/workspace/ghy/flow_grpo
echo $CODE_PATH
cd $CODE_PATH

PYTHON_SCRIPT=train_flux_kontext_patch.py

config="config/grpo.py:customize_flux_kontext" #changed by ghy
OUTPUT_LOG="logs/train_pangu_mobile_ghy.txt" #changed by ghy

PYTHON_ARGS="--config=$config "

#pip install -r ./requirements.txt
#pip list

# ===========================================================================
config_file="configs/accelerate/deepspeed_config_zero2.yaml"
CMD="accelerate launch \
    --config_file=$config_file \
    --num_machines=$NNODES \
    --machine_rank=$NODE_RANK \
    --num_processes=$(($NGPUS_PER_NODE * $NNODES)) \
    --main_process_ip=$MASTER_ADDR \
    --main_process_port=$MASTER_PORT \
    $PYTHON_SCRIPT \
    $PYTHON_ARGS > $OUTPUT_LOG 2>&1 \
"

echo $CMD
$CMD
