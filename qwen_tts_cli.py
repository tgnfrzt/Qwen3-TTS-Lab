"""One-shot Qwen3-TTS 0.6B GPU CLI fallback when :8880 server is not running."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TTS_LAB_DIR = Path(__file__).resolve().parent
if str(TTS_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(TTS_LAB_DIR))

from qwen_tts_core import Qwen3TTSManager, save_wav_array  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize speech with local Qwen3-TTS 0.6B GPU.")
    parser.add_argument("--text", default="", help="Text to synthesize")
    parser.add_argument("--text-file", default="", help="UTF-8 file containing text to synthesize")
    parser.add_argument("--voice", default="ryan_documentary", help="Preset or CustomVoice speaker")
    parser.add_argument("--instruct", default=None, help="Optional speaking style instruction")
    parser.add_argument("--language", default=None, help="Optional language override")
    parser.add_argument("--pause", type=float, default=0.22, help="Inter-chunk pause in seconds")
    parser.add_argument("--max-chars", type=int, default=230, help="Max characters per chunk")
    parser.add_argument("--out", required=True, help="Output WAV file path")
    args = parser.parse_args()

    text = args.text
    if args.text_file:
        text = Path(args.text_file).read_text(encoding="utf-8")
    if not text.strip():
        print("Error: Provide --text or --text-file.", file=sys.stderr)
        return 1

    mgr = Qwen3TTSManager(idle_unload_sec=0)
    try:
        arr, sr, meta = mgr.synthesize(
            text=text,
            voice=args.voice,
            instruct=args.instruct,
            language=args.language,
            pause_sec=args.pause,
            max_chunk_chars=args.max_chars,
        )
        dur = save_wav_array(args.out, arr, sr)
        print(json.dumps({"ok": True, "out": str(args.out), "duration_sec": dur, **meta}))
        return 0
    finally:
        mgr.unload()


if __name__ == "__main__":
    raise SystemExit(main())
