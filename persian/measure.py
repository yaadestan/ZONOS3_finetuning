#!/usr/bin/env python3
"""Measure the clips of a prepared manifest: noise, bandwidth, silence, speaking rate, and what a recogniser hears."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

root, source, heard = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
lines = [json.loads(x) for x in (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
lines = [x for x in lines if x["audio"].startswith(source + "/")]


def sound(path):
    x, rate = sf.read(path, dtype="float32")
    n = rate // 50
    frames = x[: len(x) // n * n].reshape(-1, n)
    level = 20 * np.log10(np.sqrt((frames**2).mean(1)) + 1e-6)
    speech, noise = np.percentile(level, 90), np.percentile(level, 5)
    loud = np.where(level > speech - 30)[0]
    power = (np.abs(np.fft.rfft(frames[level > speech - 15] * np.hanning(n))) ** 2).mean(0)
    db = 10 * np.log10(power / power.max() + 1e-12)
    top = np.fft.rfftfreq(n, 1 / rate)[np.where(db > -60)[0][-1]]
    return dict(seconds=len(x) / rate, speech=speech, snr=speech - noise, top=top, clipped=(np.abs(x) > 0.99).mean() * 1e4,
                before=loud[0] / 50, after=(len(level) - 1 - loud[-1]) / 50)


rows = [sound(root / x["audio"]) | {"cps": 0, "speaker": x["speaker"]} for x in lines]
for row, x in zip(rows, lines, strict=True):
    row["cps"] = len(re.sub(r"\W", "", x["text"])) / max(row["seconds"] - row["before"] - row["after"], 0.3)
print(source, len(rows), "clips", len({r["speaker"] for r in rows}), "speakers; percentiles 5 25 50 75 95")
for key in ("seconds", "speech", "snr", "top", "clipped", "before", "after", "cps"):
    print(f"  {key:8}", *(f"{v:9.2f}" for v in np.percentile([r[key] for r in rows], [5, 25, 50, 75, 95])))
print("  speakers' minutes", sorted((round(sum(r["seconds"] for r in rows if r["speaker"] == s) / 60) for s in {r["speaker"] for r in rows}), reverse=True)[:12])
print("  no closing mark:", sum(x["text"][-1] not in ".!?؟…" for x in lines))

if heard:
    from faster_whisper import WhisperModel

    model = WhisperModel("large-v3-turbo", compute_type="int8", cpu_threads=4)
    plain = lambda t: re.sub(r"[^آ-ی]", "", t.replace("ي", "ی").replace("ك", "ک").replace("أ", "ا").replace("ۀ", "ه"))  # noqa: E731
    results = []
    for at in np.random.default_rng(1).permutation(len(lines))[:heard]:
        x, rate = sf.read(root / lines[at]["audio"], dtype="float32")
        parts, _ = model.transcribe(soxr.resample(x, rate, 16000), language="fa", beam_size=1)
        said, want = " ".join(p.text for p in parts), lines[at]["text"]
        a, b = plain(want), plain(said)
        row = list(range(len(b) + 1))
        for i, ca in enumerate(a, 1):
            old, row[0] = row[0], i
            for j, cb in enumerate(b, 1):
                old, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, old + (ca != cb))
        results.append((row[-1] / max(len(a), 1), want, said, lines[at]["speaker"], rows[at]["snr"]))
    errors = np.array([r[0] for r in results])
    print("  heard", len(errors), "CER percentiles 25 50 75 90", np.percentile(errors, [25, 50, 75, 90]).round(3),
          "mean", errors.mean().round(3), "over 0.3:", (errors > 0.3).mean().round(3))
    for r in sorted(results, key=lambda r: -r[0])[:14]:
        print(f"  {r[0]:.2f} snr {r[4]:.0f} {r[3]} | {r[1]} | {r[2]}")
