"""Unit tests for local-first paper2poster generate_audio.py."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_PATH = Path(__file__).resolve().parent / "generate_audio.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("paper2poster_generate_audio", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GenerateAudioTests(unittest.TestCase):
    def test_legacy_edge_and_azure_coerce_to_local_auto(self) -> None:
        mod = _load_module()
        with mock.patch.object(mod, "_kokoro_ready", return_value=True), mock.patch.object(
            mod, "_piper_ready", return_value=True
        ):
            self.assertEqual(mod.resolve_provider(None, "edge"), "kokoro")
            self.assertEqual(mod.resolve_provider(None, "azure"), "kokoro")
            self.assertEqual(mod.resolve_provider(None, None), "kokoro")
        with mock.patch.object(mod, "_kokoro_ready", return_value=False), mock.patch.object(
            mod, "_piper_ready", return_value=True
        ):
            self.assertEqual(mod.resolve_provider(None, "edge"), "piper")

    def test_voice_mapping_handles_legacy_names(self) -> None:
        mod = _load_module()
        self.assertEqual(mod.resolve_kokoro_voice("en-US-AndrewNeural"), "am_michael")
        self.assertEqual(mod.resolve_kokoro_voice("alloy"), "af_heart")
        self.assertEqual(mod.resolve_kokoro_voice("af_bella"), "af_bella")
        self.assertEqual(mod.resolve_piper_voice("en-US-AndrewNeural"), mod.PIPER_DEFAULT_VOICE)

    def test_cli_writes_manifest_with_local_provider(self) -> None:
        mod = _load_module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            narration = root / "narration.json"
            outdir = root / "audio"
            narration.write_text(
                json.dumps(
                    {
                        "provider": "edge",
                        "voice": "en-US-AndrewNeural",
                        "sections": [{"id": "title", "heading": "Title", "text": "Hello local world."}],
                    }
                ),
                encoding="utf-8",
            )

            def fake_kokoro(sections, out, voice):
                out.mkdir(parents=True, exist_ok=True)
                mp3 = out / "title.mp3"
                mp3.write_bytes(b"ID3-fake-mp3")
                return [
                    {
                        "id": "title",
                        "heading": "Title",
                        "file": "title.mp3",
                        "bytes": mp3.stat().st_size,
                        "provider": "kokoro",
                        "voice": voice,
                    }
                ]

            with mock.patch.object(mod, "_kokoro_ready", return_value=True), mock.patch.object(
                mod, "synth_kokoro", side_effect=fake_kokoro
            ), mock.patch.object(sys, "argv", ["generate_audio.py", str(narration), "--outdir", str(outdir)]):
                mod.main()

            manifest = json.loads((outdir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest), 1)
            self.assertEqual(manifest[0]["provider"], "kokoro")
            self.assertEqual(manifest[0]["voice"], "am_michael")


if __name__ == "__main__":
    unittest.main()
