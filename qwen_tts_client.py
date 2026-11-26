"""Lightweight stdlib client for waking/reusing Qwen3-TTS via ServiceHub."""

from __future__ import annotations

import json
import os
import urllib.request


def _is_healthy(base_url: str, timeout: float = 1.2) -> bool:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/health", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def ensure_qwen_tts_server(
    default_url: str | None = None,
    hub_url: str | None = None,
    wait_sec: float = 25.0,
) -> str | None:
    """
    Ensure Qwen3-TTS server is running on demand via ServiceHub.
    Returns the responsive base URL (e.g. 'http://127.0.0.1:8880'), or None if unavailable.
    """
    base = (default_url or os.environ.get("QWEN_TTS_URL") or "http://127.0.0.1:8880").strip().rstrip("/")
    if _is_healthy(base, timeout=1.2):
        return base

    hub = (hub_url or os.environ.get("SERVICEHUB_URL") or "http://127.0.0.1:31950").strip().rstrip("/")
    try:
        payload = json.dumps({"service_id": "qwen3_tts", "wait": float(wait_sec)}).encode("utf-8")
        req = urllib.request.Request(
            f"{hub}/api/ensure",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=float(wait_sec) + 5.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("ok"):
            ensured_url = str(data.get("url") or base).strip().rstrip("/")
            if _is_healthy(ensured_url, timeout=2.0):
                return ensured_url
    except Exception:
        pass
    return None
