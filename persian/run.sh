#!/bin/bash
# The Persian pilot, one stage at a time: bash persian/run.sh setup|data|check|before|encode|train|after
# Every stage continues where it stopped. HOURS (35, before the check) and STEPS (1500) change the size.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
HOURS="${HOURS:-35}"
STEPS="${STEPS:-1500}"
RAW=data/raw/persian
TEST=data/raw/persian-test
CODES=data/processed/persian.pt
RUN=outputs/persian
if [[ "${1:-}" != setup ]]; then
    source .venv/bin/activate
    LIBRARIES="$(python -c 'import site; print(site.getsitepackages()[0])')/nvidia"
    export LD_LIBRARY_PATH="$LIBRARIES/cublas/lib:$LIBRARIES/cudnn/lib:${LD_LIBRARY_PATH:-}" # for Whisper
fi

case "${1:-}" in
    setup)
        bash setup.sh nvidia --preprocess
        uv pip install --python .venv/bin/python faster-whisper
        ;;
    data)
        [[ -f "$TEST/manifest.jsonl" ]] || python persian/prepare.py --test --output "$TEST"
        [[ -f "$RAW/manifest.jsonl" ]] || python persian/prepare.py --hours "$HOURS" --without "$TEST/manifest.jsonl" --output "$RAW"
        ;;
    check) [[ -f "$RAW/manifest.checked.jsonl" ]] || python persian/check.py "$RAW" ;;
    before)
        # What the released model can do already, and what the recogniser gets wrong in the recordings themselves.
        python persian/speak.py --output "$RUN/heard/released"
        python persian/score.py "$TEST" "$RUN/heard/released"
        ;;
    encode)
        [[ -f "$CODES" ]] || python preprocess.py --manifest "$RAW/manifest.checked.jsonl" --no-normalize --checkpoint-every 1000 --output "$CODES"
        ;;
    train)
        GPUS="$(nvidia-smi -L | wc -l)"
        ((GPUS <= 2)) || GPUS=4
        torchrun --standalone --nproc-per-node="$GPUS" finetune.py --config persian/persian.toml \
            --data "$CODES" --output "$RUN/checkpoint" --steps "$STEPS" --grad-accum $((4 / GPUS)) --resume
        ;;
    after)
        for folder in "$RUN"/step-* "$RUN/checkpoint"; do
            name="$(basename "$folder")"
            [[ -f "$folder/model.pth" && ! -f "$RUN/heard/$name/score.json" ]] || continue
            python persian/speak.py --checkpoint "$folder" --output "$RUN/heard/$name"
            python persian/score.py "$RUN/heard/$name"
        done
        ;;
    *)
        sed -n '2,3p' "${BASH_SOURCE[0]}"
        exit 2
        ;;
esac
