#!/usr/bin/env python3
"""Compare folders of speech by the letters a recogniser (Whisper large-v3) gets wrong. The recordings give its own error.

uv run --no-project --with faster-whisper --with soundfile --with soxr python persian/score.py FOLDER...
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from faster_whisper import WhisperModel

SAME = str.maketrans("يىكةأإآؤئۀ", "ییکهاااویه")


def letters(text: str) -> str:
    return re.sub(r"[\W_]", "", text.lower().translate(SAME))


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        old, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (x != y))
    return row[-1]


def main() -> None:
    model = WhisperModel("large-v3", compute_type="auto")
    for folder in map(Path, sys.argv[1:]):
        errors, report = {"fa": [], "en": []}, []
        for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            language = item.get("language", "fa")
            samples, rate = sf.read(folder / item["audio"], dtype="float32")
            parts, _ = model.transcribe(soxr.resample(samples, rate, 16000), language=language, beam_size=5, condition_on_previous_text=False)
            heard = " ".join(part.text.strip() for part in parts)
            wrong = min(1.0, distance(letters(item["text"]), letters(heard)) / len(letters(item["text"])))
            errors[language].append(wrong)
            report.append({**item, "heard": heard, "wrong": round(wrong, 3), "seconds": round(len(samples) / rate, 2)})
        (folder / "score.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        for language, values in errors.items():
            if values:
                draws = np.random.default_rng(0).choice(values, (2000, len(values))).mean(axis=1)
                low, high = np.percentile(draws, [2.5, 97.5])
                print(f"{folder.name} {language}: {np.mean(values):.1%} of the letters wrong ({low:.1%} to {high:.1%}), {len(values)} sentences")


if __name__ == "__main__":
    main()
