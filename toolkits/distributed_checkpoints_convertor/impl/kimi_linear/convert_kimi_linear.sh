#!/bin/bash
# Copyright (c) 2025 Alibaba PAI Team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set -e

# Kimi-Linear 48B A3B Model Conversion Script
# Default configuration: PP=4, EP=2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
MEGATRON_PATH="${SCRIPT_DIR}/../../../.."

echo "Starting Kimi-Linear model conversion..."

# Parse command line arguments
LOAD_DIR="${1:-}"
SAVE_DIR="${2:-}"
HF_MODEL_PATH="${3:-moonshotai/Kimi-Linear-48B-A3B-Instruct}"
PP_SIZE="${4:-4}"
EP_SIZE="${5:-2}"
TP_SIZE="${6:-8}"

if [ -z "$LOAD_DIR" ] || [ -z "$SAVE_DIR" ]; then
    echo "Usage: $0 <load_dir> <save_dir> [hf_model_path] [pp_size] [ep_size] [tp_size]"
    echo "Example: $0 /path/to/hf/model /path/to/megatron/output moonshotai/Kimi-Linear-48B-A3B-Instruct 4 2 8"
    exit 1
fi

echo "Configuration:"
echo "  Load directory: $LOAD_DIR"
echo "  Save directory: $SAVE_DIR"
echo "  HF model path: $HF_MODEL_PATH"
echo "  PP size: $PP_SIZE"
echo "  EP size: $EP_SIZE"
echo "  TP size: $TP_SIZE"

# Create hybrid layer pattern for Kimi-Linear (27 layers total)
# M = Linear attention (KDA), * = Full attention (MLA), - = MoE layer
# Based on config: full_attn_layers=[4,8,12,16,20,24,27], kda_layers=[1,2,3,5,6,7,9,10,11,13,14,15,17,18,19,21,22,23,25,26]
# MoE layers start from layer 1 (first_k_dense_replace=1, moe_layer_freq=1)
HYBRID_PATTERN="*M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--*"

cd "$MEGATRON_PATH"

# Run distributed checkpoint conversion
python -m torch.distributed.run \
    --nproc_per_node=$((PP_SIZE * EP_SIZE * TP_SIZE)) \
    toolkits/distributed_checkpoints_convertor/impl/convert.py \
    --synchronizer toolkits.distributed_checkpoints_convertor.impl.kimi_linear \
    --pretrain-script toolkits.distributed_checkpoints_convertor.impl.kimi_linear.model_provider \
    --model-type GPT \
    --load-dir "$LOAD_DIR" \
    --save-dir "$SAVE_DIR" \
    --hf-dir "$HF_MODEL_PATH" \
    --tensor-model-parallel-size "$TP_SIZE" \
    --pipeline-model-parallel-size "$PP_SIZE" \
    --expert-model-parallel-size "$EP_SIZE" \
    --num-layers 27 \
    --hidden-size 2304 \
    --num-attention-heads 32 \
    --max-position-embeddings 1048576 \
    --padded-vocab-size 163840 \
    --seq-length 4096 \
    --micro-batch-size 1 \
    --global-batch-size 1 \
    --transformer-impl transformer_engine \
    --use-legacy-models False \
    --normalization RMSNorm \
    --swiglu \
    --disable-bias-linear \
    --position-embedding-type rope \
    --rotary-percent 1.0 \
    --rotary-base 10000 \
    --no-masked-softmax-fusion \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --use-flash-attn \
    --hybrid-override-pattern "$HYBRID_PATTERN" \
    --hybrid-attention-ratio 0.25 \
    --hybrid-mlp-ratio 0.75 \
    --num-experts 256 \
    --num-experts-per-token 8 \
    --moe-router-load-balancing-type aux_loss \
    --moe-router-topk 8 \
    --moe-grouped-gemm \
    --moe-renormalize \
    --moe-router-activation-func sigmoid \
    --moe-layer-freq 1 \
    --first-k-dense-replace 1 \
    --routed-scaling-factor 2.446 \
    --num-shared-experts 1 \
    --moe-intermediate-size 1024 \
    --moe-use-up-proj-dtype-fp32 \
    --kv-lora-rank 512 \
    --qk-rope-head-dim 64 \
    --qk-nope-head-dim 128 \
    --v-head-dim 128 \
    --mla-use-nope \
    --group-query-attention \
    --num-query-groups 32 \
    --fp16 \
    --fp16-lm-cross-entropy \
    --use-gpu

echo "Kimi-Linear model conversion completed successfully!"
echo "Converted model saved to: $SAVE_DIR""}