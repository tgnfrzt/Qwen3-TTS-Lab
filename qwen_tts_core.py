"""Shared lazy-loading Qwen3-TTS 0.6B GPU engine with voice profiles, chunking & idle auto-unload."""

from __future__ import annotations

import gc
import io
import os
import re
import threading
import wave
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", r"E:\ai-agent\models\tts_lab\hf_cache")

import numpy as np
import soundfile as sf

MODEL_ID = "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
SAMPLE_RATE = 24000
IDLE_UNLOAD_SEC = 180.0  # Unload model from GTX 1650 VRAM after 3 min idle

BUILTIN_SPEAKERS = (
    "Ryan",
    "Aiden",
    "Vivian",
    "Serena",
    "Uncle_Fu",
    "Dylan",
    "Eric",
    "Ono_Anna",
    "Sohee",
)

VOICE_PROFILES: dict[str, dict[str, str]] = {
    "mr_nightmare": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Deep, calm, eerie late-night horror storyteller, slow deliberate pacing with subtle suspenseful pauses.",
        "label": "Mr. Nightmare Signature (Ryan · Dark Horror)",
    },
    "mr_nightmare_calm": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Soft, velvety, unsettling midnight horror narrator with hushed tension and steady pauses.",
        "label": "Velvet Midnight Storyteller (Aiden · Calm Horror)",
    },
    "chilling_deep": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Dark, gravelly, serious investigative true-crime narrator with heavy dramatic weight.",
        "label": "Deep Suspense (Ryan · True Crime)",
    },
    "dark_storyteller": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Engaging, punchy viral storyteller with crisp emphasis and urgent momentum.",
        "label": "Dark Storyteller (Ryan · Viral Shorts)",
    },
    "ominous_british": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Dark, somber, articulate gothic storyteller with deliberate dread and chilling restraint.",
        "label": "Ominous Storyteller (Aiden · Dark Gothic)",
    },
    "ryan_documentary": {
        "speaker": "Ryan",
        "language": "English",
        "instruct": "Engaging documentary narrator, warm authoritative voice with dramatic tension and natural pauses.",
        "label": "Ryan Documentary (Engaging Explainer)",
    },
    "aiden_narrator": {
        "speaker": "Aiden",
        "language": "English",
        "instruct": "Warm, natural, expressive conversational narrator with clear diction.",
        "label": "Aiden Narrator (Warm Conversational)",
    },
    "serena": {
        "speaker": "Serena",
        "language": "English",
        "instruct": "Expressive, charismatic female storyteller with natural pacing and clear emotion.",
        "label": "Serena (Female Storyteller)",
    },
}

VOICE_ALIASES: dict[str, str] = {
    "mr_nightmare_signature": "mr_nightmare",
    "mr_nightmare_deep": "mr_nightmare",
    "horror_deep": "mr_nightmare",
    "en-us-ericneural": "mr_nightmare",
    "am_onyx": "mr_nightmare",
    "onyx": "mr_nightmare",
    "kokoro_onyx": "mr_nightmare",
    "qwen_ryan_deep": "mr_nightmare",
    "soothing_horror": "mr_nightmare_calm",
    "bm_george": "mr_nightmare_calm",
    "en-gb-ryanneural": "ominous_british",
    "qwen_aiden_suspense": "mr_nightmare_calm",
    "en-us-guyneural": "chilling_deep",
    "am_fenrir": "chilling_deep",
    "kokoro_fenrir": "chilling_deep",
    "en-us-christopherneural": "dark_storyteller",
    "en-us-andrewneural": "ryan_documentary",
    "shorts": "dark_storyteller",
    "fast": "dark_storyteller",
    "energetic": "dark_storyteller",
    "am_michael": "ryan_documentary",
    "documentary": "ryan_documentary",
    "ryan": "ryan_documentary",
    "aiden": "aiden_narrator",
    "af_bella": "serena",
    "af_heart": "serena",
    "af_nova": "serena",
}


def resolve_voice_profile(
    voice: str | None,
    instruct_override: str | None = None,
    language_override: str | None = None,
) -> tuple[str, str, str, str]:
    """Resolve preset name or speaker alias into (profile_key, speaker, language, instruct)."""
    raw = (voice or "ryan_documentary").strip()
    key_lower = raw.lower()
    if key_lower in VOICE_PROFILES:
        prof = VOICE_PROFILES[key_lower]
        return (
            key_lower,
            prof["speaker"],
            language_override or prof["language"],
            instruct_override if instruct_override is not None else prof["instruct"],
        )
    if key_lower in VOICE_ALIASES:
        mapped = VOICE_ALIASES[key_lower]
        prof = VOICE_PROFILES[mapped]
        return (
            mapped,
            prof["speaker"],
            language_override or prof["language"],
            instruct_override if instruct_override is not None else prof["instruct"],
        )
    # Check direct built-in CustomVoice speaker (case-insensitive)
    for spk in BUILTIN_SPEAKERS:
        if spk.lower() == key_lower:
            return (
                spk.lower(),
                spk,
                language_override or "English",
                instruct_override if instruct_override is not None else "Clear, expressive, natural narrator.",
            )
    prof = VOICE_PROFILES["ryan_documentary"]
    return (
        "ryan_documentary",
        prof["speaker"],
        language_override or prof["language"],
        instruct_override if instruct_override is not None else prof["instruct"],
    )


def split_text_chunks(text: str, max_chars: int = 230) -> list[str]:
    """Split text along natural sentence boundaries without exceeding safe chunk sizes."""
    clean = re.sub(r"\.{2,}", ", ", (text or ""))
    clean = re.sub(r"\s+", " ", clean).strip()
    if not clean:
        return []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        if len(sent) > max_chars and any(sep in sent for sep in (",", "—", ";")):
            if cur:
                chunks.append(cur)
                cur = ""
            sub_cur = ""
            for part in re.split(r"(?<=[,;—])\s+", sent):
                if len(sub_cur) + 1 + len(part) <= max_chars:
                    sub_cur = f"{sub_cur} {part}".strip() if sub_cur else part
                else:
                    if sub_cur:
                        chunks.append(sub_cur)
                    sub_cur = part
            if sub_cur:
                chunks.append(sub_cur)
        elif cur and len(cur) + 1 + len(sent) <= max_chars:
            cur = f"{cur} {sent}"
        else:
            if cur:
                chunks.append(cur)
            cur = sent
    if cur:
        chunks.append(cur)
    return chunks


class Qwen3TTSManager:
    """Thread-safe lazy loader for Qwen3-TTS 0.6B with GTX 1650 fp32 guard and idle VRAM unload."""

    def __init__(self, idle_unload_sec: float = IDLE_UNLOAD_SEC) -> None:
        self._lock = threading.RLock()
        self._model: Any = None
        self._device_label: str = "unloaded"
        self._idle_sec = float(idle_unload_sec)
        self._unload_timer: threading.Timer | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def device_label(self) -> str:
        return self._device_label

    def _cancel_timer_locked(self) -> None:
        if self._unload_timer is not None:
            self._unload_timer.cancel()
            self._unload_timer = None

    def _arm_timer_locked(self) -> None:
        self._cancel_timer_locked()
        if self._idle_sec > 0:
            t = threading.Timer(self._idle_sec, self.unload)
            t.daemon = True
            t.start()
            self._unload_timer = t

    def unload(self) -> bool:
        with self._lock:
            self._cancel_timer_locked()
            if self._model is None:
                return False
            del self._model
            self._model = None
            self._device_label = "unloaded"
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            print("[Qwen3-TTS] Unloaded model from memory/VRAM.")
            return True

    def _ensure_loaded_locked(self) -> Any:
        if self._model is not None:
            return self._model
        import torch
        from qwen_tts import Qwen3TTSModel

        attempts: list[tuple[str, torch.dtype, str]] = []
        if torch.cuda.is_available():
            # Turing sm_75 (GTX 1650) lacks native bf16 and fp16 overflows logits -> strictly use float32
            attempts.append(("cuda:0", torch.float32, "GPU CUDA (GTX 1650 fp32)"))
        attempts.append(("cpu", torch.float32, "CPU RAM (fp32)"))

        last_err: Exception | None = None
        for dev, dt, label in attempts:
            try:
                print(f"[Qwen3-TTS] Loading {MODEL_ID} onto {label}...")
                mdl = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map=dev, dtype=dt)
                self._model = mdl
                self._device_label = label
                print(f"[Qwen3-TTS] Loaded cleanly on {label}.")
                return mdl
            except Exception as exc:
                last_err = exc
                print(f"[Qwen3-TTS] Load on {label} failed: {exc}")
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
        raise RuntimeError(f"Failed to load {MODEL_ID}: {last_err}")

    def synthesize(
        self,
        text: str,
        voice: str | None = "ryan_documentary",
        instruct: str | None = None,
        language: str | None = None,
        pause_sec: float = 0.22,
        max_chunk_chars: int = 230,
    ) -> tuple[np.ndarray, int, dict[str, Any]]:
        """Synthesize full text (chunked cleanly) into float32 numpy waveform at 24kHz."""
        profile_key, speaker, lang, eff_instruct = resolve_voice_profile(voice, instruct, language)
        chunks = split_text_chunks(text, max_chars=max_chunk_chars)
        if not chunks:
            return np.zeros(int(SAMPLE_RATE * 0.4), dtype=np.float32), SAMPLE_RATE, {
                "profile": profile_key,
                "speaker": speaker,
                "device": self._device_label,
            }

        with self._lock:
            self._cancel_timer_locked()
            mdl = self._ensure_loaded_locked()
            segments: list[np.ndarray] = []
            pause_arr = np.zeros(max(1, int(SAMPLE_RATE * max(pause_sec, 0.0))), dtype=np.float32) if pause_sec > 0 else None

            sr_out = SAMPLE_RATE
            for idx, chunk in enumerate(chunks):
                try:
                    wavs, sr = mdl.generate_custom_voice(
                        text=chunk,
                        language=lang,
                        speaker=speaker,
                        instruct=eff_instruct,
                    )
                except Exception as exc:
                    if "cuda" in self._device_label.lower():
                        print(f"[Qwen3-TTS] CUDA synthesis error ({exc}); switching cleanly to CPU fp32...")
                        self.unload()
                        from qwen_tts import Qwen3TTSModel
                        import torch

                        mdl = Qwen3TTSModel.from_pretrained(MODEL_ID, device_map="cpu", dtype=torch.float32)
                        self._model = mdl
                        self._device_label = "CPU RAM (fp32 fallback)"
                        wavs, sr = mdl.generate_custom_voice(
                            text=chunk,
                            language=lang,
                            speaker=speaker,
                            instruct=eff_instruct,
                        )
                    else:
                        raise

                sr_out = int(sr)
                arr = wavs[0] if isinstance(wavs, (list, tuple)) else wavs
                arr = np.asarray(arr, dtype=np.float32).reshape(-1)
                if not np.isfinite(arr).all():
                    raise RuntimeError(f"Non-finite audio generated for chunk: {chunk[:40]}")

                # Trim dead digital silence tails while preserving breathing space
                active = np.where(np.abs(arr) > 0.002)[0]
                if len(active) > 0:
                    s_i = max(0, int(active[0]) - int(0.03 * sr_out))
                    e_i = min(len(arr), int(active[-1]) + int(0.06 * sr_out))
                    arr = arr[s_i:e_i]
                segments.append(arr)
                if pause_arr is not None and idx < len(chunks) - 1:
                    segments.append(pause_arr)

            self._arm_timer_locked()
            full_arr = np.concatenate(segments) if len(segments) > 1 else segments[0]
            return full_arr, sr_out, {
                "profile": profile_key,
                "speaker": speaker,
                "language": lang,
                "instruct": eff_instruct,
                "device": self._device_label,
                "chunks": len(chunks),
            }


def wav_bytes_from_array(arr: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, arr, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def save_wav_array(out_path: str | Path, arr: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), arr, sr, format="WAV", subtype="PCM_16")
    with wave.open(str(p), "rb") as wf:
        return round(wf.getnframes() / float(wf.getframerate() or sr), 3)
