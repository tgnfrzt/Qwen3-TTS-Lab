"""OpenAI-compatible FastAPI server for Qwen3-TTS 0.6B GPU voice synthesis."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel
import uvicorn

from qwen_tts_core import (
    BUILTIN_SPEAKERS,
    MODEL_ID,
    VOICE_ALIASES,
    VOICE_PROFILES,
    Qwen3TTSManager,
    wav_bytes_from_array,
)

app = FastAPI(title="Qwen3-TTS 0.6B Local GPU Server")
MANAGER = Qwen3TTSManager()

FFMPEG_CANDIDATES = [
    os.getenv("FFMPEG_PATH"),
    shutil.which("ffmpeg"),
]


def _find_ffmpeg() -> str:
    for c in FFMPEG_CANDIDATES:
        if c and os.path.isfile(c):
            return c
    return "ffmpeg"


class SpeechRequest(BaseModel):
    model: str = "qwen3-tts-0.6b"
    input: str
    voice: str = "ryan_documentary"
    instruct: str | None = None
    language: str | None = None
    response_format: str = "wav"
    pause_sec: float = 0.22
    max_chunk_chars: int = 230
    speed: float = 1.0


@app.get("/")
@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "qwen3-tts",
        "model": MODEL_ID,
        "model_loaded": MANAGER.is_loaded,
        "device": MANAGER.device_label,
        "voices_count": len(VOICE_PROFILES) + len(BUILTIN_SPEAKERS),
    }


@app.get("/models")
@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": "qwen3-tts-0.6b", "object": "model", "owned_by": "Qwen"},
        ],
    }


@app.get("/audio/voices")
@app.get("/v1/audio/voices")
def list_voices() -> dict[str, Any]:
    return {
        "voices": sorted(set(list(VOICE_PROFILES.keys()) + list(BUILTIN_SPEAKERS))),
        "presets": VOICE_PROFILES,
        "builtin_speakers": list(BUILTIN_SPEAKERS),
        "aliases": VOICE_ALIASES,
    }


@app.post("/audio/unload")
@app.post("/v1/audio/unload")
def unload_model() -> dict[str, Any]:
    unloaded = MANAGER.unload()
    return {"ok": True, "unloaded": unloaded, "device": MANAGER.device_label}


@app.post("/audio/speech")
@app.post("/v1/audio/speech")
def generate_speech(req: SpeechRequest) -> Response:
    text = (req.input or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="'input' text is required")

    try:
        arr, sr, _meta = MANAGER.synthesize(
            text=text,
            voice=req.voice,
            instruct=req.instruct,
            language=req.language,
            pause_sec=req.pause_sec,
            max_chunk_chars=req.max_chunk_chars,
        )
        wav_data = wav_bytes_from_array(arr, sr)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Qwen3-TTS synthesis error: {exc}")

    fmt = (req.response_format or "wav").strip().lower()
    if fmt == "mp3":
        ff = _find_ffmpeg()
        with tempfile.TemporaryDirectory() as td:
            in_w = Path(td) / "in.wav"
            out_m = Path(td) / "out.mp3"
            in_w.write_bytes(wav_data)
            res = subprocess.run(
                [ff, "-y", "-i", str(in_w), "-c:a", "libmp3lame", "-b:a", "192k", str(out_m)],
                capture_output=True,
                timeout=60,
            )
            if res.returncode != 0 or not out_m.is_file():
                raise HTTPException(status_code=500, detail="MP3 conversion via ffmpeg failed")
            return Response(content=out_m.read_bytes(), media_type="audio/mpeg")

    return Response(content=wav_data, media_type="audio/wav")


if __name__ == "__main__":
    host = os.environ.get("QWEN_TTS_HOST", "0.0.0.0")
    port = int(os.environ.get("QWEN_TTS_PORT", os.environ.get("PORT", "8880")))
    print(f"[Qwen3-TTS] Starting server on http://{host}:{port} (lazy GPU load + idle auto-unload)")
    uvicorn.run(app, host=host, port=port, log_level="info")
