import json
import tempfile
import unittest
from pathlib import Path

from gpu_matrix import compare_pair
from radeon_pair import MODELS, ORDER, WARMUPS
from test_radeon_pair import sample


class PairTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.report = dict(model="qwen", text="short", seed=42, warmups=WARMUPS, order=ORDER)
        self.write("vulkan", 100)
        self.write("metal", 90)

    def write(self, device, ms, reason="eos"):
        header = dict(loaded_backend="qwen", loaded_model=MODELS["qwen"][0])
        with (self.root / (device + ".jsonl")).open("w") as f:
            print(json.dumps(header), file=f)
            for i in range(9):
                total = 2000 if i < 3 else ms
                row = dict(sample(device, i), generate_ms=total, rtf=total / 1000, backend="qwen",
                           completion_reason=reason, rocm=None)
                print(json.dumps(row), file=f)

    def compare(self, native="metal"):
        (self.root / "summary.json").write_text(json.dumps(self.report))
        return compare_pair(self.root, "test", native)

    def test_ratio_is_vulkan_speed_over_native_excluding_warmups(self):
        row = self.compare()
        self.assertAlmostEqual(row["speed_ratio"], .90)
        self.assertTrue(row["target_met"])
        self.write("cuda", 80)
        self.assertFalse(self.compare("cuda")["target_met"])

    def test_rejects_wrong_device_truncation_and_missing_round(self):
        with self.assertRaises(ValueError):
            self.compare("vulkan")
        self.write("metal", 90, "frame_limit")
        with self.assertRaisesRegex(ValueError, "natural"):
            self.compare()
        self.report["order"] = "ABBA"
        with self.assertRaises(ValueError):
            self.compare()

    def test_rejects_mixed_pair_files(self):
        self.report["vulkan_plan"] = "unrelated plan"
        with self.assertRaisesRegex(ValueError, "plan"):
            self.compare()
        del self.report["vulkan_plan"]
        self.report["cold"] = {"metal": {"generate_ms": 9}}
        with self.assertRaisesRegex(ValueError, "cold"):
            self.compare()
        del self.report["cold"]
        log = self.root / "metal.jsonl"
        log.write_text("\n".join(log.read_text().splitlines()[:-1]))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            self.compare()

    def test_requires_reference(self):
        self.report.update(model="voxcpm", reference=dict(wav_sha256="wrong"))
        with self.assertRaisesRegex(ValueError, "continuation"):
            self.compare()
