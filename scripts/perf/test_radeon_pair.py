import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from radeon_pair import check_model, check_reference, match_adapter, step, summarize


class PairTest(unittest.TestCase):
    hip = "1 pci=0000:0c:00.0 name=GPU arch=gfx1100 integrated=false wave=32"
    vk = """GPU0:
    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    vendorID = 0x1002
    pciDomain = 0
    pciBus = 12
    pciDevice = 0
    pciFunction = 0
    deviceUUID = 12345678-1234-5678-9abc-123456789abc
"""

    def test_match_by_address_not_ordinal(self):
        self.assertEqual(match_adapter(self.hip, self.vk, 1),
                         ("0000:0c:00.0", "12345678123456789abc123456789abc"))
        for hip, vk in [
            (self.hip.replace("false", "true"), self.vk),
            (self.hip, self.vk.replace("DISCRETE", "INTEGRATED")),
            (self.hip, self.vk.replace("= 12\n", "= 11\n")),
            (self.hip, self.vk.replace("0x1002", "0x10de")),
            (self.hip, self.vk + self.vk),
        ]:
            with self.assertRaises(ValueError):
                match_adapter(hip, vk, 1)

    def test_missing_reference_fails_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            check_reference(Path(tmp))

    def test_reject_different_model(self):
        wrong = dict(loaded_backend="qwen", loaded_model="1.7b-base")
        proc = SimpleNamespace(stdout=io.StringIO(json.dumps(wrong)))
        with self.assertRaises(ValueError):
            check_model(proc, io.StringIO(), "qwen", "0.6b-customvoice")

    def test_reject_inactive_backend(self):
        row = dict(device="Rocm", iteration=1, generate_ms=100, stream_end=True,
                   rtf=.5, rocm=dict(hip_dispatch=0, rocblas=0))
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=[json.dumps(row)])
        with self.assertRaises(ValueError):
            step(proc, "rocm", 1, io.StringIO())

    def test_hot_statistics(self):
        rows = [dict(first_pcm_ms=i, generate_ms=i, audio_seconds=1, rtf=i / 1000)
                for i in [2, 3, 1, 6, 4, 5]]
        result = summarize({"x": rows})["x"]
        self.assertEqual(result["generate_ms"], dict(median=3.5, p95=6))
        self.assertEqual(result["speed_x"]["p95"], 1000)


if __name__ == "__main__":
    unittest.main()
