# 🎙️ Qwen3-TTS Lab (Local GPU Voice Server & Benchmarks)

![Status: Experimental](https://img.shields.io/badge/Status-Experimental%20%2F%20GPU%20Tooling-f59e0b?style=flat)
![Python: 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776ab?style=flat)

> **⚠️ Experimental / GPU Tooling:** OpenAI-compatible (`/v1/audio/speech`) CUDA server and comparison harness for **Qwen3-TTS 0.6B** on low-VRAM GPUs (GTX 1650 4 GB), designed for on-demand lifecycle integration with [tgnfrzt/Antigravity-ServiceHub](https://github.com/tgnfrzt/Antigravity-ServiceHub).

---

## 🌟 Highlights

- **OpenAI-Compatible FastAPI Endpoint (`qwen_tts_server.py`, `qwen_tts_core.py`)**: Drop-in `/v1/audio/speech` and `/v1/audio/voices` API plus `/audio/unload` endpoint to release VRAM when switching back to `llama.cpp` / NVENC workloads.
- **Zero-Dependency Wake Client (`qwen_tts_client.py`)**: Uses stdlib HTTP to wake `qwen3_tts` through ServiceHub (`/api/ensure`) when needed, plus CLI fallback (`qwen_tts_cli.py`).
- **TTS Model Benchmarks (`benchmark_results.json`, `run_qwen_tts.py`, `run_chatterbox_turbo.py`, `run_orpheus_gguf.py`)**: Side-by-side latency & quality tests comparing Qwen3-TTS, Chatterbox Turbo, Orpheus GGUF, and Kokoro.

---

## 🚀 Run Server

```powershell
# Optional: set FFMPEG_PATH if ffmpeg is not in PATH
set QWEN_TTS_PORT=8880
python qwen_tts_server.py
```
