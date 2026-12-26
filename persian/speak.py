#!/usr/bin/env python3
"""Speak the test sentences with the released model, or with a trained checkpoint in its place.

It needs only transformers, so that a trained model can be heard on an ordinary computer too.
"""

import argparse
import json
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoModel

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
    parser.add_argument("--checkpoint", type=Path, help="Folder with the model.pth of a training run; none: the released model")
    parser.add_argument("--base", default="Zyphra/ZONOS3-Mini-hf")
    parser.add_argument("--test", type=Path, default=Path("data/raw/persian-test"))
    parser.add_argument("--voice", type=Path, help="One voice for every line; none: the person who recorded the line")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(args.base, trust_remote_code=True, dtype=torch.float32)
    if args.checkpoint:
        state = torch.load(args.checkpoint / "model.pth", map_location="cpu", weights_only=True)
        model.lm.load_state_dict(state.get("model", state), strict=True)
    model = model.to(device)

    def voice(path: Path) -> torch.Tensor:
        samples, rate = sf.read(path, dtype="float32", always_2d=True)
        return model.embed_speaker(torch.from_numpy(samples.T.copy()), rate)

    lines = [json.loads(line) for line in (args.test / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    own = (Path(__file__).parent / "sentences.txt").read_text(encoding="utf-8").splitlines()
    first = args.voice or args.test / lines[0]["audio"]
    items = [(line["text"], "fa", args.voice or args.test / line["audio"]) for line in lines]
    items += [(text, "fa", first) for text in own] + [(text, "en", first) for text in ENGLISH]
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "manifest.jsonl").open("w", encoding="utf-8") as manifest:
        for index, (text, language, path) in enumerate(items):
            # The language code only chooses the normaliser, which has none for Persian.
            spoken = model.generate(
                text, speaker_embedding=voice(path), language="en_us", text_normalization=False, seed=1, max_new_frames=300
            )
            name = f"{index:03d}.wav"
            sf.write(args.output / name, spoken.waveform.float().cpu().numpy().reshape(-1), spoken.sampling_rate)
            manifest.write(json.dumps({"audio": name, "text": text, "language": language}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
