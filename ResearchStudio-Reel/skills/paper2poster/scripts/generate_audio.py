#!/usr/bin/env python3
"""
Synthesize per-section narration audio for a paper's poster/blog/video.

Consumes the `narration.json` that paper2assets already produced
(build_package.py):

    {
      "provider": "auto" | "kokoro" | "piper" | null,  # optional; CLI overrides
      "voice":    "<voice name>" | null,               # optional; CLI overrides
      "sections": [
        {"id": "title",  "heading": "Title",  "text": "..."},
        {"id": "method", "heading": "Method", "text": "..."},
        ...
      ]
    }

Output: one `<id>.mp3` per section in <outdir>/, plus a manifest.json.
The poster's Listen buttons + Full Listen control look for exactly these
files at `<outdir>/audio/<id>.mp3` (ids must match the template PLAYLIST).

Local-first CPU TTS backends (zero closed-source cloud dependencies by default):
  - kokoro (PRIMARY): `kokoro-onnx` with ONNX weights under
    `$LOCAL_TTS_MODELS_DIR/kokoro` (or `~/.cache/local-tts/kokoro`).
  - piper  (FALLBACK): `piper-tts` / `piper` CLI with ONNX voices under
    `$LOCAL_TTS_MODELS_DIR/piper` (or `~/.cache/local-tts/piper`).
  - auto   (DEFAULT): tries `kokoro`, automatically falls back to `piper`.
  - edge   (OPT-IN legacy cloud): only used when explicitly requested via
    `--provider edge` (or `RESEARCHSTUDIO_ALLOW_CLOUD_TTS=1`).

Missing local TTS runtime/models -> exits cleanly with install guidance and
writes nothing; the poster HTML/PDF still render, only Listen stays silent.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

KOKORO_DEFAULT_VOICE = os.environ.get("KOKORO_VOICE", "am_michael")
PIPER_DEFAULT_VOICE = os.environ.get("PIPER_VOICE", "en_US-lessac-medium")
EDGE_DEFAULT_VOICE = "en-US-AndrewNeural"

_LEGACY_TO_KOKORO = {
    "en-us-andrewneural": "am_michael",
    "en-us-arianeural": "af_heart",
    "en-us-guyneural": "am_adam",
    "en-us-jennyneural": "af_bella",
    "alloy": "af_heart",
    "echo": "am_adam",
    "fable": "bf_emma",
    "onyx": "am_michael",
    "nova": "af_bella",
    "shimmer": "af_sky",
}


def _models_base_dir() -> Path:
    override = os.environ.get("LOCAL_TTS_MODELS_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
    return base / "local-tts"


def _find_kokoro_assets() -> tuple[Path | None, Path | None]:
    kokoro_dir = Path(
        os.environ.get("KOKORO_MODELS_DIR") or (_models_base_dir() / "kokoro")
    ).expanduser()
    model_env = os.environ.get("KOKORO_MODEL_PATH")
    voices_env = os.environ.get("KOKORO_VOICES_PATH")
    model = Path(model_env).expanduser() if model_env else (kokoro_dir / "kokoro-v1.0.onnx")
    voices = Path(voices_env).expanduser() if voices_env else (kokoro_dir / "voices-v1.0.bin")
    if not model.is_file() and kokoro_dir.is_dir():
        found = sorted(kokoro_dir.glob("kokoro*.onnx"))
        if found:
            model = found[0]
    if not voices.is_file() and kokoro_dir.is_dir():
        found = sorted(kokoro_dir.glob("voices*.bin"))
        if found:
            voices = found[0]
    return (model if model.is_file() else None, voices if voices.is_file() else None)


def _find_piper_model(voice: str) -> Path | None:
    candidate = Path(voice).expanduser()
    if candidate.is_file():
        return candidate
    piper_dir = Path(
        os.environ.get("PIPER_MODELS_DIR") or (_models_base_dir() / "piper")
    ).expanduser()
    stem = voice[:-5] if voice.endswith(".onnx") else voice
    direct = piper_dir / f"{stem}.onnx"
    if direct.is_file():
        return direct
    if piper_dir.is_dir():
        found = sorted(piper_dir.glob("*.onnx"))
        if found:
            return found[0]
    return None


def _kokoro_ready() -> bool:
    if importlib.util.find_spec("kokoro_onnx") is None:
        return False
    model, voices = _find_kokoro_assets()
    return model is not None and voices is not None


def _piper_ready(voice: str = PIPER_DEFAULT_VOICE) -> bool:
    has_runtime = (
        importlib.util.find_spec("piper") is not None
        or shutil.which("piper") is not None
    )
    return has_runtime and _find_piper_model(voice) is not None


def resolve_kokoro_voice(voice: str | None) -> str:
    if not voice:
        return KOKORO_DEFAULT_VOICE
    cleaned = voice.strip()
    mapped = _LEGACY_TO_KOKORO.get(cleaned.lower())
    if mapped:
        return mapped
    if re.match(r"^[a-z]{2}_[a-z0-9_]+$", cleaned):
        return cleaned
    return KOKORO_DEFAULT_VOICE


def resolve_piper_voice(voice: str | None) -> str:
    if not voice:
        return PIPER_DEFAULT_VOICE
    cleaned = voice.strip()
    if cleaned.endswith(".onnx") or re.match(r"^[a-z]{2}_[A-Z]{2}-", cleaned):
        return cleaned
    return PIPER_DEFAULT_VOICE


def _encode_wav_to_mp3(wav_path: Path, mp3_path: Path) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        sys.exit("ffmpeg is required on PATH to encode local TTS WAV output to MP3.")
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(wav_path),
            "-c:a",
            "libmp3lame",
            "-q:a",
            "2",
            str(mp3_path),
        ],
        check=True,
    )


def synth_kokoro(sections: list[dict], outdir: Path, voice: str) -> list[dict]:
    import numpy as np
    from kokoro_onnx import Kokoro  # type: ignore

    model, voices = _find_kokoro_assets()
    if model is None or voices is None:
        sys.exit(
            "Kokoro ONNX model files missing. Place kokoro-v1.0.onnx and voices-v1.0.bin "
            f"under {_models_base_dir() / 'kokoro'} (or pass --provider piper)."
        )
    resolved_voice = resolve_kokoro_voice(voice)
    lang = os.environ.get("KOKORO_LANG", "en-us")
    speed = float(os.environ.get("KOKORO_SPEED", "1.0"))
    engine = Kokoro(str(model), str(voices))

    manifest: list[dict] = []
    for sec in sections:
        sid = sec["id"]
        text = (sec.get("text") or "").strip()
        if not text:
            print(f"[tts/kokoro] {sid}: empty text, skipped", file=sys.stderr)
            continue
        out_path = outdir / f"{sid}.mp3"
        print(f"[tts/kokoro] {sid} ({len(text)} chars, voice={resolved_voice}) -> {out_path.name}")
        samples, sample_rate = engine.create(text, voice=resolved_voice, speed=speed, lang=lang)
        pcm16 = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767.0).astype(np.int16)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)
        try:
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16.tobytes())
            _encode_wav_to_mp3(wav_path, out_path)
        finally:
            wav_path.unlink(missing_ok=True)
        manifest.append(
            {
                "id": sid,
                "heading": sec.get("heading", sid),
                "file": f"{sid}.mp3",
                "bytes": out_path.stat().st_size,
                "provider": "kokoro",
                "voice": resolved_voice,
            }
        )
    return manifest


def synth_piper(sections: list[dict], outdir: Path, voice: str) -> list[dict]:
    resolved_voice = resolve_piper_voice(voice)
    model_path = _find_piper_model(resolved_voice)
    if model_path is None:
        sys.exit(
            f"Piper voice model missing for {resolved_voice!r} under "
            f"{_models_base_dir() / 'piper'}."
        )
    use_python = importlib.util.find_spec("piper") is not None
    pv = None
    if use_python:
        from piper import PiperVoice  # type: ignore

        pv = PiperVoice.load(str(model_path))
    else:
        piper_bin = shutil.which("piper")
        if not piper_bin:
            sys.exit("piper-tts is not installed. Install with: pip install piper-tts")

    manifest: list[dict] = []
    for sec in sections:
        sid = sec["id"]
        text = (sec.get("text") or "").strip()
        if not text:
            print(f"[tts/piper] {sid}: empty text, skipped", file=sys.stderr)
            continue
        out_path = outdir / f"{sid}.mp3"
        print(f"[tts/piper] {sid} ({len(text)} chars, voice={model_path.stem}) -> {out_path.name}")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            wav_path = Path(tmp.name)
        try:
            if pv is not None:
                with wave.open(str(wav_path), "wb") as wf:
                    if hasattr(pv, "synthesize_wav"):
                        pv.synthesize_wav(text, wf)
                    else:
                        pv.synthesize(text, wf)
            else:
                subprocess.run(
                    [
                        shutil.which("piper") or "piper",
                        "--model",
                        str(model_path),
                        "--output_file",
                        str(wav_path),
                    ],
                    input=text.encode("utf-8"),
                    check=True,
                )
            _encode_wav_to_mp3(wav_path, out_path)
        finally:
            wav_path.unlink(missing_ok=True)
        manifest.append(
            {
                "id": sid,
                "heading": sec.get("heading", sid),
                "file": f"{sid}.mp3",
                "bytes": out_path.stat().st_size,
                "provider": "piper",
                "voice": model_path.stem,
            }
        )
    return manifest


def synth_edge(sections: list[dict], outdir: Path, voice: str) -> list[dict]:
    try:
        import edge_tts  # type: ignore
    except ImportError:
        sys.exit(
            "edge-tts is not installed (optional cloud backend). "
            "Use local default --provider auto (kokoro/piper) instead."
        )

    async def run() -> list[dict]:
        manifest: list[dict] = []
        for sec in sections:
            sid = sec["id"]
            text = (sec.get("text") or "").strip()
            if not text:
                print(f"[tts/edge] {sid}: empty text, skipped", file=sys.stderr)
                continue
            out_path = outdir / f"{sid}.mp3"
            print(f"[tts/edge] {sid} ({len(text)} chars, voice={voice}) -> {out_path.name}")
            await edge_tts.Communicate(text, voice).save(str(out_path))
            manifest.append(
                {
                    "id": sid,
                    "heading": sec.get("heading", sid),
                    "file": f"{sid}.mp3",
                    "bytes": out_path.stat().st_size,
                    "provider": "edge",
                    "voice": voice,
                }
            )
        return manifest

    return asyncio.run(run())


def resolve_provider(cli_provider: str | None, doc_provider: str | None) -> str:
    """Resolve provider: local auto (kokoro -> piper) by default; legacy edge/azure coerced local."""
    allow_cloud = os.environ.get("RESEARCHSTUDIO_ALLOW_CLOUD_TTS") == "1"
    requested = (cli_provider or "").strip().lower()
    if not requested:
        raw_doc = (doc_provider or "").strip().lower()
        if raw_doc in ("edge", "azure") and not allow_cloud:
            requested = "auto"
        else:
            requested = raw_doc or "auto"

    if requested in ("auto", "local"):
        if _kokoro_ready():
            return "kokoro"
        if _piper_ready():
            return "piper"
        sys.exit(
            "No local TTS engine is ready (checked kokoro-onnx and piper-tts under "
            f"{_models_base_dir()}).\n"
            "Audio narration was SKIPPED. The poster HTML/PDF still render correctly; "
            "only the Listen buttons stay silent."
        )
    if requested in ("kokoro", "piper", "edge"):
        return requested
    sys.exit(f"Unsupported TTS provider: {requested!r} (expected auto|kokoro|piper|edge).")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Synthesize poster narration mp3s from a paper2assets narration.json (local Kokoro/Piper default)"
    )
    ap.add_argument("script", help="Path to narration.json")
    ap.add_argument("--outdir", required=True, help="Directory to write <id>.mp3 files")
    ap.add_argument(
        "--provider",
        choices=["auto", "kokoro", "piper", "edge"],
        default=None,
        help="TTS backend. Default: auto (local kokoro-onnx, fallback piper-tts).",
    )
    ap.add_argument(
        "--voice",
        default=None,
        help="Override voice for the chosen provider (kokoro: am_michael/af_heart; piper: en_US-lessac-medium).",
    )
    a = ap.parse_args()

    doc = json.loads(Path(a.script).read_text(encoding="utf-8"))
    sections = doc.get("sections") or []
    if not sections:
        sys.exit("narration.json has no 'sections' array (nothing to synthesize).")

    provider = resolve_provider(a.provider, doc.get("provider"))
    raw_voice = a.voice or doc.get("voice")
    if provider == "kokoro":
        voice = resolve_kokoro_voice(raw_voice)
        synth = synth_kokoro
    elif provider == "piper":
        voice = resolve_piper_voice(raw_voice)
        synth = synth_piper
    else:
        voice = raw_voice or EDGE_DEFAULT_VOICE
        synth = synth_edge

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = synth(sections, outdir, voice)

    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\n[tts] wrote {len(manifest)} clips to {outdir} (provider={provider}, voice={voice})")


if __name__ == "__main__":
    main()
