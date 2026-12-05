#!/bin/sh
# Train PocketMind M1 (English-only, ~1M parameter decoder Transformer).
#
# Usage: ./train.sh [data_dir] [extra cargo run args ...]
#
# Data service: place UTF-8 .txt corpora in <data_dir> (default: data/).
# They are loaded, deduplicated, and used to train a byte-level BPE tokenizer
# (English only, vocab=1024) on the actual corpus. The tokenizer is saved,
# frozen, then used for training, validation, checkpointing, and inference.
# Tokenizer efficiency (tokens/word, bytes/token) is reported. No downloads,
# no safety alignment.
#
# Overrides via environment:
#   POCKETMIND_CKPT, POCKETMIND_TOKENIZER, POCKETMIND_EPOCHS,
#   POCKETMIND_BATCH_SIZE, POCKETMIND_SEQ_LEN, POCKETMIND_LR,
#   POCKETMIND_MAX_CONTEXT

set -eu

DATA_DIR="${1:-data}"
shift || true

CKPT="${POCKETMIND_CKPT:-pocketmind_m1_ckpt.bin}"
TOK="${POCKETMIND_TOKENIZER:-pocketmind_m1_tokenizer.json}"
EPOCHS="${POCKETMIND_EPOCHS:-1}"
BATCH="${POCKETMIND_BATCH_SIZE:-4}"
SEQ="${POCKETMIND_SEQ_LEN:-128}"
LR="${POCKETMIND_LR:-0.0003}"
MAX_CTX="${POCKETMIND_MAX_CONTEXT:-1024}"

if [ ! -d "$DATA_DIR" ]; then
    echo "error: data directory '$DATA_DIR' not found" >&2
    echo "place UTF-8 .txt corpora in it, then re-run" >&2
    exit 1
fi

echo "[train] data=$DATA_DIR epochs=$EPOCHS batch=$BATCH seq=$SEQ lr=$LR max_ctx=$MAX_CTX"
echo "[train] ckpt=$CKPT tokenizer=$TOK"

cargo run --release --quiet -- train \
    --data "$DATA_DIR" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH" \
    --seq-len "$SEQ" \
    --lr "$LR" \
    --max-context "$MAX_CTX" \
    --ckpt "$CKPT" \
    --tokenizer "$TOK" \
    "$@"
