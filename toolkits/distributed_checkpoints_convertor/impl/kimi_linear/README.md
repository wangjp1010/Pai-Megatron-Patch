# Kimi-Linear Model Checkpoint Conversion

This directory contains the implementation for converting Kimi-Linear model checkpoints between HuggingFace and Megatron-Core formats.

## Model Architecture

Kimi-Linear is a hybrid attention architecture with:
- **27 total layers** with mixed attention mechanisms
- **7 full attention layers** (MLA - Multi-Latent Attention)
- **20 linear attention layers** (KDA - Kernelized Delta Attention)
- **MoE layers** with 256 experts, 8 experts per token
- **48B parameters** with A3B configuration

### Layer Distribution
- Full attention layers: positions [0, 4, 8, 12, 16, 20, 24] (0-indexed)
- Linear attention layers: all other positions
- MoE layers: all layers starting from position 1

## Prerequisites

1. Install required dependencies:
```bash
pip install -U fla-core  # Required for KDA operations
transformers>=4.56.0
```

2. Ensure you have the Kimi-Linear model files available either:
   - From HuggingFace: `moonshotai/Kimi-Linear-48B-A3B-Instruct`
   - Or local path to downloaded model

## Usage

### Basic Conversion (HF to Megatron-Core)

```bash
cd /mnt/yulan_pretrain/pretrain-linear-moe/Pai-Megatron-Patch/toolkits/distributed_checkpoints_convertor/impl/kimi_linear

# Convert with default settings (PP=4, EP=2, TP=8)
./convert_kimi_linear.sh /path/to/hf/model /path/to/output

# Convert with custom settings
./convert_kimi_linear.sh /path/to/hf/model /path/to/output moonshotai/Kimi-Linear-48B-A3B-Instruct 4 2 8
```

### Advanced Usage

For more control over the conversion process, use the Python conversion script directly:

```bash
python -m torch.distributed.run \
    --nproc_per_node=64 \
    toolkits/distributed_checkpoints_convertor/impl/convert.py \
    --synchronizer toolkits.distributed_checkpoints_convertor.impl.kimi_linear \
    --pretrain-script toolkits.distributed_checkpoints_convertor.impl.kimi_linear.model_provider \
    --model-type GPT \
    --load-dir /path/to/hf/model \
    --save-dir /path/to/output \
    --hf-dir moonshotai/Kimi-Linear-48B-A3B-Instruct \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 4 \
    --expert-model-parallel-size 2 \
    --num-layers 27 \
    --hidden-size 2304 \
    --num-attention-heads 32 \
    --max-position-embeddings 1048576 \
    --padded-vocab-size 163840 \
    --transformer-impl transformer_engine \
    --hybrid-override-pattern "*M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--*" \
    --use-gpu
```

### Reverse Conversion (Megatron-Core to HF)

```bash
python -m torch.distributed.run \
    --nproc_per_node=64 \
    toolkits/distributed_checkpoints_convertor/impl/convert.py \
    --synchronizer toolkits.distributed_checkpoints_convertor.impl.kimi_linear \
    --pretrain-script toolkits.distributed_checkpoints_convertor.impl.kimi_linear.model_provider \
    --model-type GPT \
    --load-dir /path/to/megatron/model \
    --save-dir /path/to/hf/output \
    --mcore2hf \
    --tensor-model-parallel-size 8 \
    --pipeline-model-parallel-size 4 \
    --expert-model-parallel-size 2 \
    --num-layers 27 \
    --hidden-size 2304 \
    --num-attention-heads 32 \
    --max-position-embeddings 1048576 \
    --padded-vocab-size 163840 \
    --transformer-impl transformer_engine \
    --hybrid-override-pattern "*M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--*" \
    --use-gpu
```

## Configuration Parameters

### Model Architecture
- `--num-layers`: 27 (total layers)
- `--hidden-size`: 2304
- `--num-attention-heads`: 32
- `--max-position-embeddings`: 1048576 (1M context)
- `--padded-vocab-size`: 163840

### MoE Configuration
- `--num-experts`: 256
- `--num-experts-per-token`: 8
- `--moe-intermediate-size`: 1024
- `--moe-router-activation-func`: sigmoid
- `--routed-scaling-factor`: 2.446

### Attention Configuration
- `--kv-lora-rank`: 512
- `--qk-rope-head-dim`: 64
- `--qk-nope-head-dim`: 128
- `--v-head-dim`: 128
- `--mla-use-nope`: Enable MLA nope mechanism

### Parallel Configuration
- `--tensor-model-parallel-size`: 8 (TP)
- `--pipeline-model-parallel-size`: 4 (PP)
- `--expert-model-parallel-size`: 2 (EP)

## Hybrid Layer Pattern

The `--hybrid-override-pattern` parameter defines the layer types:
- `*`: Full attention layer (MLA)
- `M`: Linear attention layer (KDA)
- `-`: MoE layer

Pattern: `*M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--M--*`

This creates:
- Layer 0: Full attention (MLA)
- Layers 1-26: Alternating linear attention (KDA) and MoE
- Layer 26: Full attention (MLA)

## Troubleshooting

1. **Memory Issues**: Reduce `--max-shard-size` or increase `--num-hf-saver`
2. **TP Issues**: Currently only supports TP=1 for MCore2HF conversion
3. **Dependencies**: Ensure `fla-core` is installed for KDA operations

## Notes

- The conversion supports both directions (HF→Megatron and Megatron→HF)
- Linear attention layers use KDA (Kernelized Delta Attention) implementation
- Full attention layers use MLA (Multi-Latent Attention) implementation
- MoE layers are implemented with grouped GEMM for efficiency