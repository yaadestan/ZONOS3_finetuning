#!/usr/bin/env python3
"""Collect openly licensed (CC0) Persian speech into the JSONL manifest that ``preprocess.py --manifest`` reads.

No GPU is needed. Clips are taken until every source has its hours; a source is never downloaded further than that.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from io import BytesIO
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfFileSystem

SAME_LETTERS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ة": "ه", "ـ": None, "\u200d": None, "\u200f": None, "\u200e": None})
UNREADABLE = re.compile(r"[0-9۰-۹٠-٩A-Za-z@#%&*_=+<>{}\[\]\\/|~^$]")
SENTENCE_END = ".!?؟…"


def clean(text: str | None, *, whole: bool = False) -> str | None:
    """The transcript in one spelling, or None when it does not show how it was read (digits, Latin letters, signs).

    Only a ``whole`` sentence gets a missing full stop: a clip cut inside a sentence does not sound finished.
    """
    text = (text or "").translate(SAME_LETTERS).replace('"', "").replace("«", "").replace("»", "")
    if not text.strip() or UNREADABLE.search(text):
        return None
    text = re.sub(r"\s+([.!?؟،؛:…])", r"\1", " ".join(text.split()))
    text = text.strip(" -")
    if not whole or text[-1:] in SENTENCE_END:
        return text
    return text.rstrip("،؛: ") + "."


def trim(samples: np.ndarray, rate: int, margin: float = 0.12) -> np.ndarray:
    """The clip without the silence around the speech, except for a short margin.

    Crowd recordings start with up to 1.3 s of it, which would teach the model to wait before it speaks.
    """
    size = rate // 100
    frames = samples[: len(samples) // size * size].reshape(-1, size)
    if not len(frames):
        return samples
    level = 20 * np.log10(np.sqrt((frames**2).mean(axis=1)) + 1e-6)
    spoken = np.flatnonzero(level > np.percentile(level, 90) - 35)
    return samples[max(0, int(spoken[0] * size - margin * rate)) : int((spoken[-1] + 1) * size + margin * rate)]


@dataclass(frozen=True)
class Source:
    name: str
    files: str
    columns: tuple[str, ...]
    hours: float
    speaker: str | None = None  # None: every row names its own
    clips: int | None = None

    def rows(self) -> Iterator[dict]:
        hub = HfFileSystem()
        for path in sorted(hub.glob(self.files)):
            with hub.open(path, "rb") as stream:
                for batch in pq.ParquetFile(stream).iter_batches(columns=list(self.columns), batch_size=16):
                    for index in range(batch.num_rows):
                        yield {name: batch.column(name)[index] for name in batch.schema.names}

    def clip(self, row: dict) -> tuple[str | None, str, np.ndarray, int]:
        """Text, speaker, samples and sample rate of one row."""
        if self.speaker is None:
            samples, rate = sf.read(BytesIO(row["audio"].as_py()["bytes"]), dtype="float32")
            return clean(row["text"].as_py(), whole=True), f"{self.name}-{row['speaker_id'].as_py()}", samples, rate
        samples = row["audio"].values.to_numpy(zero_copy_only=False).astype(np.float32)
        text = clean(row["transcript"].as_py())
        if "CER" in row and (row["CER"].as_py() is None or row["CER"].as_py() > 0.05):
            text = None  # the recogniser heard something else than the transcript
        return text, self.speaker, samples, int(row["samplerate"].as_py())


SOURCES = (
    # Many speakers, partly informal, 16 kHz: the bandwidth condition of the model keeps that apart from full-band clips.
    Source("neyshekar", "datasets/shekar-ai/Neyshekar/data/train-*.parquet", ("audio", "text", "speaker_id"), 14),
    Source("mana", "datasets/MahtaFetrat/Mana-TTS/**/*.parquet", ("transcript", "CER", "audio", "samplerate"), 7, "mana"),
    Source("informal", "datasets/MahtaFetrat/GPTInformal-Persian/**/*.parquet", ("transcript", "audio", "samplerate"), 4, "informal"),
)


def collect(source: Source, hours: float, args: argparse.Namespace, manifest) -> None:
    taken, spoken, dropped, count = 0.0, defaultdict(float), 0, 0
    folder = args.output / source.name
    folder.mkdir(parents=True, exist_ok=True)
    for row in source.rows():
        if taken >= hours * 3600 or count == source.clips:
            break
        text, speaker, samples, rate = source.clip(row)
        samples = trim(samples, rate)
        seconds = len(samples) / rate
        full = source.speaker is None and spoken[speaker] + seconds > args.speaker_minutes * 60
        if text is None or full or not args.shortest <= seconds <= args.longest or np.abs(samples).max() < 0.02:
            dropped += 1
            continue
        path = folder / f"{count:06d}.flac"
        sf.write(path, samples, rate)
        line = {"audio": path.relative_to(args.output).as_posix(), "text": text, "speaker": speaker}
        manifest.write(json.dumps(line, ensure_ascii=False) + "\n")
        count, taken = count + 1, taken + seconds
        spoken[speaker] += seconds
    print(f"{source.name}: {count} clips, {taken / 3600:.2f} h, {len(spoken)} speakers, {dropped} left out", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/persian"))
    parser.add_argument("--hours", type=float, default=25, help="Hours in all; the sources keep their shares")
    parser.add_argument("--speaker-minutes", type=float, default=30, help="Most minutes of one speaker of a crowd source")
    parser.add_argument("--test", action="store_true", help="Instead: 40 sentences of people who are not in the training data")
    parser.add_argument("--shortest", type=float, default=1.5)
    parser.add_argument("--longest", type=float, default=15)
    args = parser.parse_args()
    sources = SOURCES
    if args.test:
        crowd = SOURCES[0]
        sources = (replace(crowd, files=crowd.files.replace("train-", "test-"), clips=40),)
        args.shortest, args.longest, args.speaker_minutes = 3, 9, 0.25
    args.output.mkdir(parents=True, exist_ok=True)
    whole = sum(source.hours for source in sources)
    unfinished = args.output / "manifest.tmp"
    with unfinished.open("w", encoding="utf-8") as manifest:
        for source in sources:
            collect(source, args.hours * source.hours / whole, args, manifest)
    unfinished.replace(args.output / "manifest.jsonl")


if __name__ == "__main__":
    main()
