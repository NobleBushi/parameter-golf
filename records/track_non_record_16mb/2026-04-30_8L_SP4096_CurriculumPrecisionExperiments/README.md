# 8L SP4096 Curriculum Precision Experiments

**Author:** Brian Leber (@NobleBushi)  
**Track:** non_record_16mb  
**Best val_bpb:** 1.2433 (int8+zlib, 8-layer model, single seed)  
**Hardware:** 1× RTX 3060 12GB  

## Motivation

The int8+zlib submission format effectively quantizes every submission the same way at the end — so does the *order* in which you expose the model to different precision levels during training matter? This submission documents a full ablation across all meaningful curriculum orderings to answer that question.

## Architecture

- **Layers:** 8 (compliant) and 9 (non-compliant at 16.5 MB with zlib)
- **Model dim:** 512, head_dim 64
- **Attention:** 8Q / 4KV grouped query attention
- **Vocab:** SP4096 SentencePiece tokenizer (fineweb_4096_bpe)
- **Sequence length:** 1024
- **Tied embeddings:** yes
- **Steps:** 18,000 (single RTX 3060, ~5–6 hours per run)

## Curriculum Design

The training dimension space (d=512) is partitioned into three precision tiers that are activated progressively during training:

- **FP16 tier:** dims 0–255 (always trained in full precision)
- **INT8 tier:** dims 256–383
- **INT4 tier:** dims 384–511

Six experiments were run varying the order in which tiers are unfrozen:

| ID | Curriculum | Layers | int8+zlib BPB | Artifact | Step avg |
|----|------------|--------|---------------|----------|----------|
| s2 | fp16→int8→int4 | 9 | 1.2377 | 16.5 MB ✗ | 6,197 ms |
| s4 | int8→fp16→int4 | 9 | 1.2336 | 16.5 MB ✗ | 5,797 ms |
| s3 | int4→int8→fp16 | 9 | 1.2303 | 16.5 MB ✗ | 5,517 ms |
| s0 | none (baseline) | 9 | 1.2249 | 16.5 MB ✗ | 5,491 ms |
| s5 | int4→int8→fp16 | 8 | **1.2433** | **14.8 MB ✓** | 4,700 ms |

## Key Findings

**1. Curriculum ordering does not help.**  
The no-curriculum baseline (s0) outperformed every curriculum variant at 9 layers. The int8+zlib format compresses all submissions identically at evaluation time, removing the information the curriculum was designed to preserve.

**2. The compliance tax is real.**  
The 9-layer baseline (s0, 1.2249 BPB) is non-compliant at 16.5 MB. Dropping to 8 layers to fit under 16 MB costs ~0.018 BPB (s5 reaches 1.2433). Brotli-11 recompression of s0 was tested post-hoc and reached 16.41 MB — still over the limit with these weights.

**3. Where the real gains are.**  
Leaderboard analysis shows the winning approaches use: SP8192 tokenizer (+0.015–0.020 BPB over SP4096), depth recurrence (virtual depth at same param count), GPTQ-lite quantization (more params in budget), and Brotli compression. Curriculum precision ordering is not a meaningful lever.

## Submitted Model

The submitted artifact is **s5**: 8-layer model, no curriculum advantage over baseline, trained to 18,000 steps.  
- `val_bpb` (int8+zlib round-trip): **1.24333014**  
- Artifact size: 15,517,055 bytes (14.80 MB)

## Reproducibility

Training runs sequentially on a single GPU. The provided `train_gpt.py` accepts the following environment variables to reproduce each strategy:

```bash
VOCAB_SIZE=4096 NUM_LAYERS=8 CURRICULUM=int4_int8_fp16 \
FP16_END=256 INT8_END=384 \
python train_gpt.py
```

Full training takes ~6.5 hours on a single RTX 3060. This submission does not meet the 10-minute 8×H100 reproducibility requirement for the record track.
