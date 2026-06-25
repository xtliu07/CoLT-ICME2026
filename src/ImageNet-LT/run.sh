#!/bin/bash
EXP_NAME="imnet_joint_sqrt_sampling"
DATA_PATH="/root/autodl-tmp/imnet"  
DUMP_PATH="/root/workshop/swav/imnet/experiments"
NUM_GPUS=$(nvidia-smi -L | wc -l)
MASTER_PORT=$((29500 + $RANDOM % 1000))
ARCH="resnet50"
mkdir -p $DUMP_PATH
echo "=========================================================="
echo "Starting Training: $EXP_NAME"
echo "GPUs: $NUM_GPUS"
echo "Data Path: $DATA_PATH"
echo "Output Dir: $DUMP_PATH"
echo "Batch Size (Per GPU): $BATCH_SIZE"
echo "Sampler Q: $SAMPLER_Q (0.5=Sqrt, 1.0=Balanced, 0.0=Instance)"
echo "=========================================================="
torchrun --nproc_per_node=$NUM_GPUS --master_port=$MASTER_PORT \
imnet_swav.py \
--data_path "$DATA_PATH" \
--dump_path "$DUMP_PATH" \
--arch "$ARCH" \
--seed 31 \
--checkpoint_freq 10 \
2>&1 | tee "${DUMP_PATH}/training_output.log"