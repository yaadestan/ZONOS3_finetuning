#!/usr/bin/env python3
"""Keep the clips whose sound says their text: Whisper hears every clip of the manifest.

A clip goes when too many letters differ, or when its beginning or end does (its neighbour's words are then usually in
it). A crowd speaker goes when that is their usual result. manifest.checked.jsonl holds the rest, refused.jsonl the others.
What was heard is kept in heard.jsonl, so an interrupted check goes on where it stopped.
"""

import argparse
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import soundfile as sf
import soxr
from faster_whisper import WhisperModel
from letters import letters, wrong

EDGE = 7


def verdict(text: str, heard: str, most: float) -> tuple[float, str | None]:
    if re.search(r"[0-9۰-۹]", heard):  # numbers are written as digits: only the length can be compared
        return 0.0, None if len(letters(heard)) <= len(letters(text)) else "longer"
    share, a, b = wrong(text, heard), letters(text), letters(heard)
    if share > most:
        return share, "letters"
    if wrong(a[:EDGE], b[:EDGE]) > 0.5 or wrong(a[-EDGE:], b[-EDGE:]) > 0.5:
        return share, "edge"
    return share, None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--most", type=float, default=0.15, help="Largest share of wrong letters of a clip")
    parser.add_argument("--speaker", type=float, default=0.12, help="Largest median share of a speaker")
    parser.add_argument("--model", default="large-v3-turbo")
    args = parser.parse_args()
    lines = [json.loads(line) for line in (args.folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
    memory = args.folder / "heard.jsonl"
    known = dict(map(json.loads, memory.read_text(encoding="utf-8").splitlines())) if memory.exists() else {}
    model = WhisperModel(args.model, compute_type="auto", num_workers=4)

    def hear(line: dict) -> str:
        samples, rate = sf.read(args.folder / line["audio"], dtype="float32")
        parts, _ = model.transcribe(
            soxr.resample(samples, rate, 16000), language="fa", beam_size=1, condition_on_previous_text=False, without_timestamps=True
        )
        return " ".join(part.text.strip() for part in parts)

    new = [line for line in lines if line["audio"] not in known]
    with ThreadPoolExecutor(4) as pool, memory.open("a", encoding="utf-8", buffering=1) as log:
        for line, heard in zip(new, pool.map(hear, new), strict=True):
            known[line["audio"]] = heard
            log.write(json.dumps([line["audio"], heard], ensure_ascii=False) + "\n")
            if len(known) % 1000 == 0:
                print(f"heard {len(known)}/{len(lines)}", flush=True)
    shares, reasons = defaultdict(list), defaultdict(int)
    for line in lines:
        line["heard"] = known[line["audio"]]
        line["wrong"], line["refused"] = verdict(line["text"], line["heard"], args.most)
        shares[line["speaker"]].append(line["wrong"])
    poor = {speaker for speaker, values in shares.items() if median(values) > args.speaker}
    with (args.folder / "refused.jsonl").open("w", encoding="utf-8") as refused, (args.folder / "checked.tmp").open("w", encoding="utf-8") as kept:
        for line in lines:
            line["refused"] = line["refused"] or ("speaker" if line["speaker"] in poor else None)
            reasons[line["audio"].split("/")[0], line["refused"] or "kept"] += 1
            (refused if line["refused"] else kept).write(json.dumps(line, ensure_ascii=False) + "\n")
    (args.folder / "checked.tmp").replace(args.folder / "manifest.checked.jsonl")
    for (source, reason), count in sorted(reasons.items()):
        print(f"{source}: {count} {reason}")
    print(f"{len(poor)} of {len(shares)} speakers left out")


if __name__ == "__main__":
    main()
