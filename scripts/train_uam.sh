#!/usr/bin/env bash
# Copyright 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0 AND CC-BY-NC-4.0
# Upstream code remains under Apache-2.0.
# Modified by the UAM contributors. UAM changes are licensed under CC-BY-NC-4.0.

set -eo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: scripts/train_uam.sh <calvin|aloha|robotwin> /path/to/BAGEL-7B-MoT" >&2
  exit 1
fi
TASK="$1"
MODEL_PATH="$2"

# Edit these values directly for custom runs.
BASE_RESULT_DIR="./outputs"
RESULT_REL="uam"
ACTION_SAMPLE_MODE="beta"
FREEZE_UND=false
FREEZE_VIT=false
NNODES=1
NODE_RANK=0
NUM_GPU=$(nvidia-smi --list-gpus 2>/dev/null | wc -l | tr -d ' ')
if [[ -z "${NUM_GPU}" || "${NUM_GPU}" == "0" ]]; then
  NUM_GPU=1
fi
MASTER_ADDR="127.0.0.1"
MASTER_PORT="29500"
LR="1e-5"
MIN_LR="1e-6"
NUM_WORKERS=2
EXPECTED_NUM_TOKENS=20000
MAX_NUM_TOKENS=24000
MAX_NUM_TOKENS_PER_SAMPLE=24000
PREFER_BUFFER_BEFORE=20000
NUM_SHARD=8
SHARDING_STRATEGY="HYBRID_SHARD"
WANDB_PROJECT="uam"
SAVE_EVERY=80
WARMUP_STEPS=500

case "${TASK}" in
  calvin)
    DATASET_CONFIG="./data/configs/calvin_config.yaml"
    EXP_NAME="uam_calvin_goal10_256_multiview_${ACTION_SAMPLE_MODE}"
    ACTION_DIM=7
    USE_PROPRIO=false
    PROPRIO_DIM=7
    TOTAL_STEPS=60000
    ;;
  aloha)
    DATASET_CONFIG="./data/configs/aloha_config.yaml"
    EXP_NAME="uam_aloha_goal24_256_${ACTION_SAMPLE_MODE}"
    ACTION_DIM=16
    USE_PROPRIO=true
    PROPRIO_DIM=16
    TOTAL_STEPS=60000
    ;;
  robotwin)
    DATASET_CONFIG="./data/configs/robotwin_config.yaml"
    EXP_NAME="uam_robotwin_step3x16_256_${ACTION_SAMPLE_MODE}"
    ACTION_DIM=14
    USE_PROPRIO=true
    PROPRIO_DIM=14
    TOTAL_STEPS=100000
    ;;
  *)
    echo "Unknown TASK=${TASK}. Use one of: calvin, aloha, robotwin." >&2
    exit 1
    ;;
esac

RESULT_DIR="${BASE_RESULT_DIR}/${RESULT_REL}/${EXP_NAME}"
CHECKPOINT_DIR="${RESULT_DIR}/checkpoints"
WANDB_DIR="${BASE_RESULT_DIR}/wandb"
WANDB_NAME="${EXP_NAME}"
mkdir -p "${RESULT_DIR}" "${CHECKPOINT_DIR}" "${WANDB_DIR}"

torchrun \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${NUM_GPU}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  train/train_uam.py \
  --dataset_config_file "${DATASET_CONFIG}" \
  --model_path "${MODEL_PATH}" \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume-from "${MODEL_PATH}" \
  --finetune_from_hf true \
  --auto_resume true \
  --resume-model-only true \
  --finetune-from-ema true \
  --log_every 1 \
  --lr "${LR}" \
  --lr_scheduler cosine \
  --min_lr "${MIN_LR}" \
  --num_workers "${NUM_WORKERS}" \
  --num_replicate "${NNODES}" \
  --expected_num_tokens "${EXPECTED_NUM_TOKENS}" \
  --max_num_tokens "${MAX_NUM_TOKENS}" \
  --max_num_tokens_per_sample "${MAX_NUM_TOKENS_PER_SAMPLE}" \
  --prefer_buffer_before "${PREFER_BUFFER_BEFORE}" \
  --num_shard "${NUM_SHARD}" \
  --sharding_strategy "${SHARDING_STRATEGY}" \
  --wandb_project "${WANDB_PROJECT}" \
  --wandb_name "${WANDB_NAME}" \
  --wandb_dir "${WANDB_DIR}" \
  --save_every "${SAVE_EVERY}" \
  --warmup_steps "${WARMUP_STEPS}" \
  --total_steps "${TOTAL_STEPS}" \
  --action_dim "${ACTION_DIM}" \
  --moe_act true \
  --action_pred true \
  --action_flow_sampling "${ACTION_SAMPLE_MODE}" \
  --use_proprio "${USE_PROPRIO}" \
  --proprio_dim "${PROPRIO_DIM}" \
  --results_dir "${RESULT_DIR}" \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --use_ce_loss false \
  --text_cond_dropout_prob 0.0 \
  --vae_cond_dropout_prob 0.0 \
  --vit_cond_dropout_prob 0.0 \
  --freeze_und "${FREEZE_UND}" \
  --freeze_vit "${FREEZE_VIT}"
