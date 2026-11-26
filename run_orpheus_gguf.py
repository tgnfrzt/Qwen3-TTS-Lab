"""Synthesize Orpheus 3B GGUF benchmark samples via llama-server + SNAC 24kHz."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HOME", r"E:\ai-agent\models\tts_lab\hf_cache")

import numpy as np
import requests
import torch
from huggingface_hub import hf_hub_download
from snac import SNAC

MODEL_REPO = "isaiahbjork/orpheus-3b-0.1-ft-Q4_K_M-GGUF"
MODEL_FILENAME = "orpheus-3b-0.1-ft-q4_k_m.gguf"
MODELS_DIR = Path(r"E:\ai-agent\models\tts_lab")
LLAMA_SERVER_EXE = Path(r"E:\llama-cpp\llama-server.exe")
SAMPLES_DIR = Path(r"E:\ai-agent\tts_lab\samples")
SERVER_PORT = 8091

BASE_SENTENCES = [
    "In 1999, NASA lost a 125 million dollar Mars orbiter because one team used pounds, and the other used newtons.",
    "Nobody caught it, until the spacecraft burned up in the Martian sky.",
    "One typo. Total destruction.",
]

EXPR_SENTENCES = [
    "Wait, let me get this straight. <chuckle> NASA spent 125 million dollars,",
    "and nobody checked whether the math was in pounds or newtons? <sigh>",
    "One typo. Total destruction.",
]


def _wait_health(port: int, proc: subprocess.Popen, timeout: float = 60.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _query_orpheus_tokens(prompt: str, api_url: str) -> list[int]:
    payload = {
        "model": "orpheus",
        "prompt": prompt,
        "max_tokens": 1400,
        "temperature": 0.6,
        "top_p": 0.9,
        "repeat_penalty": 1.1,
        "stop": ["<custom_token_2>", "<|eot_id|>"],
        "stream": False,
    }
    resp = requests.post(api_url, json=payload, timeout=180)
    resp.raise_for_status()
    txt = resp.json()["choices"][0].get("text", "")
    raw_nums = [int(m) for m in re.findall(r"<custom_token_(\d+)>", txt)]
    codes: list[int] = []
    for num in raw_nums:
        if num < 10:
            continue
        idx = len(codes)
        code = num - 10 - ((idx % 7) * 4096)
        if 0 <= code < 4096:
            codes.append(code)
    return codes


def _decode_codes_to_float(codes: list[int], snac_model: SNAC, device: str) -> np.ndarray:
    n_frames = len(codes) // 7
    if n_frames <= 0:
        return np.zeros(0, dtype=np.float32)
    l0, l1, l2 = [], [], []
    for j in range(n_frames):
        b = 7 * j
        l0.append(codes[b])
        l1.extend((codes[b + 1], codes[b + 4]))
        l2.extend((codes[b + 2], codes[b + 3], codes[b + 5], codes[b + 6]))
    tensors = [
        torch.tensor(l0, dtype=torch.int32, device=device).unsqueeze(0),
        torch.tensor(l1, dtype=torch.int32, device=device).unsqueeze(0),
        torch.tensor(l2, dtype=torch.int32, device=device).unsqueeze(0),
    ]
    with torch.inference_mode():
        audio_hat = snac_model.decode(tensors)
    return audio_hat.squeeze().detach().cpu().numpy().astype(np.float32)


def _synth_sentences(
    sentences: list[str],
    voice: str,
    api_url: str,
    snac_model: SNAC,
    device: str,
) -> tuple[np.ndarray, int]:
    chunks: list[np.ndarray] = []
    pause = np.zeros(int(24000 * 0.16), dtype=np.float32)
    total_codes = 0
    for s in sentences:
        prompt_primary = f"<|audio|>{voice}: {s}<|eot_id|>"
        codes = _query_orpheus_tokens(prompt_primary, api_url)
        if len(codes) < 14:
            prompt_alt = f"<custom_token_3><|begin_of_text|>{voice}: {s}<|eot_id|><custom_token_4><custom_token_5><custom_token_1>"
            codes = _query_orpheus_tokens(prompt_alt, api_url)
        total_codes += len(codes)
        wav = _decode_codes_to_float(codes, snac_model, device)
        if len(wav):
            chunks.append(wav)
            chunks.append(pause)
    if not chunks:
        return np.zeros(0, dtype=np.float32), total_codes
    return np.concatenate(chunks), total_codes


def _save_wav(path: Path, arr: np.ndarray, sr: int = 24000) -> float:
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return round(len(arr) / float(sr), 2)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    gguf_path = MODELS_DIR / MODEL_FILENAME
    if not gguf_path.is_file():
        print(f"Downloading {MODEL_REPO}/{MODEL_FILENAME}...")
        dl = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILENAME, local_dir=str(MODELS_DIR))
        gguf_path = Path(dl)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)

    proc: subprocess.Popen | None = None
    ngl_used = 99
    for ngl in (99, 18, 0):
        cmd = [
            str(LLAMA_SERVER_EXE),
            "-m", str(gguf_path),
            "--host", "127.0.0.1",
            "--port", str(SERVER_PORT),
            "-c", "2048",
            "-ngl", str(ngl),
        ]
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if _wait_health(SERVER_PORT, proc, timeout=45.0):
            ngl_used = ngl
            break
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            pass
        proc = None

    if proc is None:
        raise RuntimeError("Failed to start llama-server for Orpheus GGUF.")

    api_url = f"http://127.0.0.1:{SERVER_PORT}/v1/completions"
    dev_label = f"GPU llama.cpp (-ngl {ngl_used}) + SNAC {device}" if ngl_used > 0 else f"CPU RAM llama.cpp + SNAC {device}"
    try:
        for fname, voice, sents, label in [
            ("04_orpheus_3b_gguf_leo.wav", "leo", BASE_SENTENCES, "04 · Orpheus 3B Q4_K_M GGUF (leo)"),
            ("04b_orpheus_3b_gguf_tara_expressive.wav", "tara", EXPR_SENTENCES, "04b · Orpheus 3B Expressive (<chuckle>/<sigh>)"),
        ]:
            t0 = time.perf_counter()
            audio, n_codes = _synth_sentences(sents, voice, api_url, snac_model, device)
            elapsed = round(time.perf_counter() - t0, 2)
            out_wav = SAMPLES_DIR / fname
            dur = _save_wav(out_wav, audio, 24000)
            meta = {
                "filename": out_wav.name,
                "model": "Orpheus 3B Q4_K_M GGUF",
                "label": label,
                "device": dev_label,
                "gen_time_sec": elapsed,
                "duration_sec": dur,
                "sample_rate": 24000,
                "tokens_decoded": n_codes,
                "text": " ".join(sents),
            }
            out_wav.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(json.dumps(meta, indent=2))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    main()
