"""Fish speech CLI and offline converter checks. No model, network or TTS."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fish_pack
import fish_voice_pack as voice


class FishTests(unittest.TestCase):
    def test_native_and_mel(self):
        actual = np.frombuffer(subprocess.check_output(["build/fish_test"]), "<f4").reshape(100, 128)
        samples = np.sin((2*np.pi*440*np.arange(16000)/16000).astype(np.float32))*.25
        padded = np.pad(samples, (0, 240))
        frames = np.lib.stride_tricks.sliding_window_view(padded, 400)[::160]
        power = np.abs(np.fft.rfft(frames*np.hanning(401)[:-1]))**2
        mels = np.linspace(0, 15+np.log(8)*27/np.log(6.4), 130)
        edges = np.where(mels < 15, 1000*mels/15, 1000*6.4**((mels-15)/27))
        ramps = np.subtract.outer(edges, np.fft.rfftfreq(400, 1/16000))
        widths = np.diff(edges)[:, None]
        filters = np.maximum(0, np.minimum(-ramps[:-2]/widths[:-1], ramps[2:]/widths[1:]))
        filters *= (2/(edges[2:]-edges[:-2]))[:, None]
        expected = (np.maximum(np.log10(np.maximum(power @ filters.T, 1e-10)), -6.55840248)+4)/4
        np.testing.assert_allclose(actual, expected, atol=5e-4)

        centered = np.pad(samples, (200, 200), mode="reflect")
        windows = np.lib.stride_tricks.sliding_window_view(centered, 400)[::160]
        power = np.abs(np.fft.rfft(windows*np.hanning(401)[:-1]))**2
        logs = np.log10(np.maximum(power @ filters.T, 1e-10))
        expected = (np.maximum(logs[:-1], logs.max()-8).T+4)/4
        actual = np.frombuffer(subprocess.check_output(["build/fish_test", "--asr"]), "<f4")
        np.testing.assert_allclose(actual.reshape(128, 100), expected, atol=5e-4)

    def test_q4(self):
        x = np.array([1, 2, 4, 8]*16 + [-3]*64, dtype="<f4")
        packed = fish_pack.q4((x.view("<u4") >> 16).astype("<u2").tobytes())
        self.assertEqual(len(packed), 72)
        for i in range(2):
            scale, bias = np.frombuffer(packed, "<f2", 2, 36*i)
            codes = np.frombuffer(packed, np.uint8, 32, 36*i+4)
            values = np.stack([codes & 15, codes >> 4], axis=1).flatten()*scale+bias
            np.testing.assert_allclose(values, x[i*64:i*64+64], atol=.24)

    def test_conversion(self):
        key = "model.language_model.layers.0.mlp.experts.gate_up_proj"
        header = json.dumps({
            key: dict(shape=[1, 2, 64], dtype="BF16", data_offsets=[0, 256]),
            "mtp.fc.weight": dict(shape=[1], dtype="BF16", data_offsets=[256, 258]),
            "lm_head.weight": dict(shape=[1], dtype="BF16", data_offsets=[258, 260]),
        }).encode()
        raw = len(header).to_bytes(8, "little")+header+bytes(258)+b"\x80\x3f"
        output = io.BytesIO()
        keys = fish_pack.convert(io.BytesIO(raw), output, len(raw), hashlib.sha256(raw).hexdigest())
        self.assertEqual(keys, [key, "lm_head.weight"])
        b = output.getvalue()
        end = 8+int.from_bytes(b[:8], "little")
        self.assertEqual(json.loads(b[8:end])[key]["shape"], [1, 2, 9])
        self.assertEqual(b[end:], bytes(72)+b"\x80\x3f")
        for bad in (raw, raw[:-1], b""):
            with self.assertRaises(ValueError):
                fish_pack.convert(io.BytesIO(bad), io.BytesIO(), len(raw), "bad")

    def test_voice_files(self):
        from contextlib import nullcontext
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            raw = b"test graph"
            entry = {"size": len(raw), "lfs": {"sha256": hashlib.sha256(raw).hexdigest()}}
            def fetch():
                voice.fetch(out, "int4/model.onnx", entry, "local", "pin")

            with patch.object(voice, "ranges", return_value=nullcontext(io.BytesIO(b"bad"))):
                with self.assertRaises(ValueError):
                    fetch()
                self.assertEqual(list(out.iterdir()), [])
            with patch.object(voice, "ranges", return_value=nullcontext(io.BytesIO(raw))) as ranges:
                fetch()
                fetch()
                self.assertEqual(ranges.call_count, 1)
                path = out / "model.onnx"
                path.write_bytes(b"preserve")
                with self.assertRaises(ValueError):
                    fetch()
                self.assertEqual(path.read_bytes(), b"preserve")

    def test_modes(self):
        for options in ("--gemma --metal --listen", "--gemma --listen --text-only",
                        "--fish bad --system --s2 bad --listen",
                        "--gemma --headphones a b", "--gemma --s2", "--mic-check invalid",
                        "--gemma --smart --direct a b", "--qwen --direct a b",
                        "--model --listen", "--qwen --think --no-think a b",
                        "--transcribe dir", "--fish dir --think a b"):
            result = subprocess.run(["build/quench-speech", *options.split()], capture_output=True)
            self.assertEqual(result.returncode, 2, options)

    def test_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "input.wav"
            output = root / "output.wav"
            for rate in (4000, 16000, 22050):
                with wave.open(str(path), "wb") as f:
                    f.setparams((1, 2, rate, 0, "NONE", ""))
                    f.writeframes(bytes(320))
                result = subprocess.run(["build/quench-speech", "--fish", root, path, output],
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 1)
                self.assertIn("PCM16" if rate == 4000 else "fish_omni", result.stderr)
                self.assertFalse(output.exists())
            output.write_bytes(b"preserve")
            r = subprocess.run(["build/quench-speech", "--gemma", path, output],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 1)
            self.assertIn("fresh output", r.stderr)
            self.assertEqual(output.read_bytes(), b"preserve")


if __name__ == "__main__":
    unittest.main()
