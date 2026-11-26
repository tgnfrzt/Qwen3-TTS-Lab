"""Verify all generated TTS benchmark WAVs with RMS stats + faster-whisper intelligibility."""

from __future__ import annotations

import json
import math
import re
import wave
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

SAMPLES_DIR = Path(r"E:\ai-agent\tts_lab\samples")
OUT_JSON = Path(r"E:\ai-agent\tts_lab\benchmark_results.json")

BASE_TARGET = (
    "In 1999, NASA lost a 125 million dollar Mars orbiter because one team used pounds, "
    "and the other used newtons. Nobody caught it—until the spacecraft burned up in the Martian sky. "
    "One typo. Total destruction."
)
EXPR_TARGET = (
    "Wait, let me get this straight. NASA spent 125 million dollars... "
    "and nobody checked whether the math was in pounds or newtons? One typo. Total destruction."
)


def _norm_words(s: str) -> list[str]:
    clean = s.replace("1999", "nineteen ninety nine").replace("125", "one hundred twenty five")
    return re.findall(r"[a-z0-9]+", clean.lower())


def _word_match_pct(target_text: str, heard_text: str) -> float:
    # Check key content words present in transcript
    stop = {"a", "an", "the", "and", "or", "in", "it", "one"}
    t_words = [w for w in re.findall(r"[a-z0-9]+", target_text.lower()) if w not in stop and not w.isdigit()]
    h_str = heard_text.lower()
    if not t_words:
        return 0.0
    hits = sum(1 for w in t_words if w in h_str)
    return round(100.0 * hits / len(t_words), 1)


def main() -> None:
    model = WhisperModel("base", device="cpu", compute_type="int8")
    rows: list[dict[str, Any]] = []

    for wav_path in sorted(SAMPLES_DIR.glob("*.wav")):
        meta_path = wav_path.with_suffix(".json")
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        with wave.open(str(wav_path), "rb") as wf:
            dur = round(wf.getnframes() / float(wf.getframerate()), 2)

        rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        rms_db = round(20.0 * math.log10(max(rms, 1e-9)), 1)

        if sr != 16000 and len(audio):
            n_out = max(1, int(round(len(audio) * 16000.0 / float(sr))))
            audio_16k = np.interp(
                np.linspace(0.0, len(audio) - 1, num=n_out),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)
        else:
            audio_16k = audio.astype(np.float32)

        segments, _ = model.transcribe(audio_16k, vad_filter=False)
        heard = " ".join((seg.text or "").strip() for seg in segments if (seg.text or "").strip())

        target = meta.get("text") or (EXPR_TARGET if "expressive" in wav_path.name else BASE_TARGET)
        match_pct = _word_match_pct(target, heard)

        entry = {
            "filename": wav_path.name,
            "label": meta.get("label", wav_path.stem),
            "model": meta.get("model", wav_path.stem),
            "device": meta.get("device", "unknown"),
            "gen_time_sec": meta.get("gen_time_sec"),
            "duration_sec": dur,
            "sample_rate": sr,
            "rms_db": rms_db,
            "peak": round(peak, 3),
            "non_silent": rms > 0.005,
            "whisper_text": heard,
            "word_match_pct": match_pct,
            "size_kb": round(wav_path.stat().st_size / 1024.0, 1),
            "notes": meta.get("notes", ""),
        }
        rows.append(entry)
        print(
            f"{entry['filename']} | dev={entry['device']} | gen={entry['gen_time_sec']}s | "
            f"dur={dur}s | rms={rms_db}dB | match={match_pct}% | heard={heard!r}"
        )

    OUT_JSON.write_text(json.dumps({"samples": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved benchmark report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
