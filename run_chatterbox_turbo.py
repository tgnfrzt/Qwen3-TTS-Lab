"""Synthesize Chatterbox Turbo samples (cloned narrator + expressive [chuckle]/[sigh] tags)."""

from __future__ import annotations

import json
import os
import time
import wave
from pathlib import Path

os.environ.setdefault("HF_HOME", r"E:\ai-agent\models\tts_lab\hf_cache")

import numpy as np
import soundfile as sf
import torch
from chatterbox.tts_turbo import ChatterboxTurboTTS

SAMPLES_DIR = Path(r"E:\ai-agent\tts_lab\samples")

BASE_CHUNKS = [
    "In 1999, NASA lost a 125 million dollar Mars orbiter because one team used pounds, and the other used newtons.",
    "Nobody caught it, until the spacecraft burned up in the Martian sky. One typo. Total destruction.",
]

EXPR_CHUNKS = [
    "Wait, let me get this straight. [chuckle] NASA spent 125 million dollars,",
    "and nobody checked whether the math was in pounds or newtons? [sigh]",
    "One typo. Total destruction.",
]


def _pick_reference_clip() -> Path:
    for cand in (
        SAMPLES_DIR / "02_qwen3_tts_0.6b_ryan.wav",
        SAMPLES_DIR / "01_kokoro_82m_baseline.wav",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("No reference WAV found for ChatterboxTurboTTS audio_prompt_path.")


def _synth_chunks(model: ChatterboxTurboTTS, chunks: list[str], ref_path: Path) -> np.ndarray:
    pause = np.zeros(int(model.sr * 0.18), dtype=np.float32)
    parts: list[np.ndarray] = []
    for txt in chunks:
        wav = model.generate(txt, audio_prompt_path=str(ref_path))
        arr = wav.squeeze().detach().cpu().numpy().astype(np.float32)
        parts.append(arr)
        parts.append(pause)
    return np.concatenate(parts)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    ref_path = _pick_reference_clip()
    print(f"Using reference voice prompt: {ref_path.name}")

    attempts = []
    if torch.cuda.is_available():
        attempts.append(("cuda", "GPU CUDA (GTX 1650)"))
    attempts.append(("cpu", "CPU RAM"))

    last_err = None
    for dev, label in attempts:
        try:
            print(f"Loading ChatterboxTurboTTS on {label}...")
            model = ChatterboxTurboTTS.from_pretrained(device=dev)
            for fname, chunks, pretty in [
                ("03_chatterbox_turbo.wav", BASE_CHUNKS, f"03 · Chatterbox Turbo (cloned from {ref_path.stem})"),
                ("03b_chatterbox_turbo_expressive.wav", EXPR_CHUNKS, "03b · Chatterbox Turbo Expressive ([chuckle]/[sigh])"),
            ]:
                t0 = time.perf_counter()
                arr = _synth_chunks(model, chunks, ref_path)
                elapsed = round(time.perf_counter() - t0, 2)
                out_wav = SAMPLES_DIR / fname
                sf.write(str(out_wav), arr, int(model.sr), subtype="PCM_16")
                with wave.open(str(out_wav), "rb") as wf:
                    dur = round(wf.getnframes() / float(wf.getframerate()), 2)
                meta = {
                    "filename": out_wav.name,
                    "model": "Chatterbox Turbo (350M)",
                    "label": pretty,
                    "device": label,
                    "gen_time_sec": elapsed,
                    "duration_sec": dur,
                    "sample_rate": int(model.sr),
                    "text": " ".join(chunks),
                    "notes": f"Voice-cloned from {ref_path.name}",
                }
                out_wav.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                print(json.dumps(meta, indent=2))
            return
        except Exception as exc:
            last_err = exc
            print(f"Chatterbox {label} failed: {exc}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    raise RuntimeError(f"All Chatterbox Turbo attempts failed: {last_err}")


if __name__ == "__main__":
    main()
