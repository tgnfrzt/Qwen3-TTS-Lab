"""Synthesize Qwen3-TTS 0.6B CustomVoice sample cleanly on GTX 1650 (fp16) or CPU fallback."""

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
from qwen_tts import Qwen3TTSModel

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
SAMPLES_DIR = Path(r"E:\ai-agent\tts_lab\samples")
OUT_WAV = SAMPLES_DIR / "02_qwen3_tts_0.6b_ryan.wav"

BASE_SCRIPT = (
    "In 1999, NASA lost a 125 million dollar Mars orbiter because one team used pounds, "
    "and the other used newtons. Nobody caught it—until the spacecraft burned up in the Martian sky. "
    "One typo. Total destruction."
)


def _load_and_synth(device: str, dtype: torch.dtype) -> tuple[np.ndarray, int]:
    model = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=device, dtype=dtype)
    wavs, sr = model.generate_custom_voice(
        text=BASE_SCRIPT,
        language="English",
        speaker="Ryan",
        instruct="Engaging documentary narrator, warm authoritative voice with dramatic tension and natural pauses.",
    )
    arr = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
    return np.asarray(arr, dtype=np.float32), int(sr)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    # GTX 1650 (Turing sm_75) lacks bf16 and Qwen3-TTS logits overflow fp16 -> test cuda fp32 cleanly, else CPU fp32
    attempts = []
    if torch.cuda.is_available():
        attempts.append(("cuda:0", torch.float32, "GPU CUDA (GTX 1650 fp32)"))
    attempts.append(("cpu", torch.float32, "CPU RAM (fp32)"))

    last_err = None
    for dev, dt, label in attempts:
        t0 = time.perf_counter()
        try:
            print(f"Trying {MODEL_ID} on {label}...")
            arr, sr = _load_and_synth(dev, dt)
            if not np.isfinite(arr).all() or float(np.max(np.abs(arr))) < 1e-4:
                raise RuntimeError(f"Non-finite or silent output produced on {label}")
            elapsed = round(time.perf_counter() - t0, 2)
            sf.write(str(OUT_WAV), arr, sr, subtype="PCM_16")
            with wave.open(str(OUT_WAV), "rb") as wf:
                dur = round(wf.getnframes() / float(wf.getframerate()), 2)
            meta = {
                "filename": OUT_WAV.name,
                "model": "Qwen3-TTS 0.6B CustomVoice",
                "label": "02 · Qwen3-TTS 0.6B (Ryan · Instruct)",
                "device": label,
                "gen_time_sec": elapsed,
                "duration_sec": dur,
                "sample_rate": sr,
                "text": BASE_SCRIPT,
            }
            OUT_WAV.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(json.dumps(meta, indent=2))
            return
        except Exception as exc:
            last_err = exc
            print(f"Attempt {label} failed: {exc}")
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    raise RuntimeError(f"All Qwen3-TTS attempts failed: {last_err}")


if __name__ == "__main__":
    main()
