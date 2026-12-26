#!/bin/bash
# The Persian pilot, one stage at a time: bash persian/run.sh setup|data|encode|train|listen
# Every stage continues where it stopped. HOURS (25) and STEPS (1500) change the size.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
HOURS="${HOURS:-25}"
STEPS="${STEPS:-1500}"
RAW=data/raw/persian
CODES=data/processed/persian.pt
OUT=outputs/persian/checkpoint
[[ "${1:-}" == setup ]] || source .venv/bin/activate

case "${1:-}" in
    setup) bash setup.sh nvidia --preprocess ;;
    data) [[ -f "$RAW/manifest.jsonl" ]] || python persian/prepare.py --hours "$HOURS" --output "$RAW" ;;
    encode) [[ -f "$CODES" ]] || python preprocess.py --manifest "$RAW/manifest.jsonl" --no-normalize --checkpoint-every 1000 --output "$CODES" ;;
    train)
        GPUS="$(nvidia-smi -L | wc -l)"
        (( GPUS <= 4 )) || GPUS=4
        torchrun --standalone --nproc-per-node="$GPUS" finetune.py --config persian/persian.toml \
            --data "$CODES" --output "$OUT" --steps "$STEPS" --grad-accum $((4 / GPUS)) --resume
        ;;
    listen)
        # The same sentences and voice from the released and the trained model, to compare by ear.
        VOICE="${VOICE:-$(ls "$RAW"/neyshekar/*.flac | head -1)}"
        number=0
        while IFS= read -r line; do
            number=$((number + 1))
            for model in artifacts/base_model "$OUT"; do
                python infer.py --backend reference --device cuda --model "$model" --text "$line" --no-text-normalization \
                    --speaker-audio "$VOICE" --output "outputs/persian/listen/$number-$([[ $model == "$OUT" ]] && echo trained || echo released).wav" </dev/null
            done
        done < persian/sentences.txt
        ;;
    *) sed -n '2,3p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
