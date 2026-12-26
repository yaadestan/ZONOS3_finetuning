#!/usr/bin/env python3
"""Speak the test sentences with one checkpoint, every Persian line in the voice of the person who recorded it."""

import argparse
import json
from pathlib import Path

ENGLISH = (
    "The small workshop was full of screws, springs and old wheels.",
    "Did you know that your mother will be late tonight?",
    "Tomorrow will be sunny and a little cooler in the mountains.",
    "Please speak quietly, the baby has just fallen asleep.",
    "He opened the wooden door and walked slowly into the garden.",
    "We have been waiting here for almost an hour.",
    "I am so happy that you finally came!",
    "Nobody remembered where the old map had been hidden.",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=Path("data/raw/persian-test"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from zonos3_sgl.tts import TTSLLM, TTSSamplingParams

    tts = TTSLLM(model_path=str(args.model), attention_backend="fa", cache_type="naive", memory_ratio=0.5)
    lines = [json.loads(line) for line in (args.test / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    voices = [tts.embed_speaker_file(str(args.test / line["audio"])) for line in lines]
    own = (Path(__file__).parent / "sentences.txt").read_text(encoding="utf-8").split("\n")
    texts = [(line["text"], "fa") for line in lines] + [(t, "fa") for t in own if t] + [(t, "en") for t in ENGLISH]
    voices += [voices[0]] * (len(texts) - len(voices))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for start in range(0, len(texts), 8):
            part = slice(start, start + 8)
            spoken = tts.generate(
                [text for text, _ in texts[part]],
                TTSSamplingParams(seed=1),
                max_tokens=450,  # 30 s: a sentence that has not ended by then never will
                text_normalization=False,
                speaker_embedding=voices[part],
            )
            for index, result in enumerate(spoken, start):
                text, language = texts[index]
                name = f"{index:03d}.wav"
                tts.save_audio(result["audio"], str(args.output / name))
                manifest.write(json.dumps({"audio": name, "text": text, "language": language}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
