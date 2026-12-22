#!/usr/bin/env bash
# Select a load-time weight variant from patches/all_patches.diff, then start vLLM.
# The variants follow scripts/start.sh in tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark:
#   E32    INT4 g32 (MSE-clipped) trunk, FFN, shared experts, MTP and lm_head; sparse
#          attention and latent projections kept in MXFP8. Fastest (author: 71.5 tok/s,
#          top-1 agreement with stock 94.5%).
#   E      As E32 with INT4 g16: closer to stock, slightly slower.
#   B      MXFP8 trunk, latent and lm_head on the b12x kernel (agreement 96.5%).
#   A      As B with a BF16 lm_head.
#   S2     Stock weights, MXFP8 trunk moved to b12x.
#   stock  The checkpoint as published, the fork's own kernels (rollback).
# Usage: entrypoint.sh <vllm serve arguments, without the model> | entrypoint.sh --print-env
set -euo pipefail

variant=${MISTRAL5_VARIANT:-E32}

# Kernels that fail or are slow on GB10 with driver 580 (Marlin needs newer PTX).
base_disabled="FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel"

# Start clean, so only the selected variant's switches reach the server.
unset VLLM_ML5_ONLINE_MXFP8 VLLM_ML5_MXFP8_LM_HEAD VLLM_ML5_ONLINE_NVFP4 \
      VLLM_ML5_NVFP4_LM_HEAD VLLM_ML5_ONLINE_INT4 VLLM_ML5_INT4_LM_HEAD \
      VLLM_ML5_INT4_GROUP_SIZE VLLM_ML5_INT4_MSE_CLIP VLLM_ML5_NVFP4_KEEP_ATTN \
      VLLM_ML5_NVFP4_KEEP_LATENT VLLM_ML5_KEEP_ATTN VLLM_ML5_KEEP_LATENT \
      VLLM_ML5_FAST_MOE_ACT VLLM_DISABLED_KERNELS

case "$variant" in
  E32|E)
    export VLLM_ML5_ONLINE_INT4=1 VLLM_ML5_INT4_LM_HEAD=1
    export VLLM_ML5_INT4_GROUP_SIZE=$([[ $variant == E ]] && echo 16 || echo 32)
    export VLLM_ML5_KEEP_ATTN=1 VLLM_ML5_KEEP_LATENT=1
    export VLLM_DISABLED_KERNELS="$base_disabled,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel"
    ;;
  B)
    export VLLM_ML5_ONLINE_MXFP8=1 VLLM_ML5_MXFP8_LM_HEAD=1
    export VLLM_DISABLED_KERNELS="$base_disabled"
    ;;
  A)
    export VLLM_ML5_ONLINE_MXFP8=1
    export VLLM_DISABLED_KERNELS="$base_disabled"
    ;;
  S2)
    export VLLM_DISABLED_KERNELS="$base_disabled"
    ;;
  stock)
    # Checkpoint weights and kernels. The patch's Triton MoE activation stays on, as in
    # tonyd2wild's stock runs: it is bit-exact with the fork's own.
    ;;
  *)
    echo "Unknown MISTRAL5_VARIANT=$variant (expected E32, E, B, A, S2 or stock)" >&2
    exit 2
    ;;
esac

if [[ ${1:-} == --print-env ]]; then
  env | { grep -E '^(VLLM_ML5_[A-Z0-9_]+|VLLM_DISABLED_KERNELS)=' || true; } | sort
  exit 0
fi

echo "Mistral 5 Nano: weight variant $variant" >&2

# The fork reads the checkpoint's safetensors headers from a local directory while
# it builds the config, so a Hugging Face repo ID does not work: fetch the pinned
# snapshot into HF_HOME first (a no-op once cached) and serve that path.
repo=${MISTRAL5_MODEL_REPO:?MISTRAL5_MODEL_REPO is not set}
revision=${MISTRAL5_MODEL_REVISION:?MISTRAL5_MODEL_REVISION is not set}
if [[ ! $revision =~ ^[0-9a-f]{40}$ ]]; then
  echo "MISTRAL5_MODEL_REVISION must be a full 40-character commit: $revision" >&2
  exit 2
fi
echo "Fetching $repo@${revision:0:8} (the first start downloads about 63 GB)" >&2
model_dir=$(python3 -I -c 'import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2]))' "$repo" "$revision" | tail -n 1)
if [[ ! -d $model_dir ]]; then
  echo "Snapshot download did not return a directory: $model_dir" >&2
  exit 1
fi
exec vllm serve "$model_dir" "$@"
