import hashlib
import io
import json
import math
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from unittest import mock

import radeon_pair as pair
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

    hip3 = hip.replace("0c:", "03:")
    no_pci = """GPU0:
    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    vendorID = 0x1002
    deviceID = 0x7590
    deviceUUID = 12345678-1234-5678-9ABC-123456789ABC
"""
    display = dict(
        Class="Display", InstanceId=r"PCI\VEN_1002&DEV_7590&SUBSYS_12345678\4&123&0&0000",
        BusNumber=None, Address=0,
        LocationInformation=r"@System32\drivers\pci.sys,#65536;PCI bus %1, device %2, function %3;(3,0,0)",
    )

    def test_connected_pnp_registry_and_location_information(self):
        igpu = self.no_pci.replace("DISCRETE", "INTEGRATED").replace("7590", "164e")
        igpu = igpu.replace("GPU0", "GPU1").replace("12345678-", "22345678-")
        instance = self.display["InstanceId"]
        listing = f"实例 ID: {instance}\r\n".encode("utf-16le")
        registry = mock.MagicMock()
        registry.QueryValueEx.side_effect = lambda key, name: (self.display[name], 0)
        evidence = {}
        with mock.patch.dict(sys.modules, winreg=registry), mock.patch.object(pair.os, "name", "nt"), \
                mock.patch.object(pair.subprocess, "check_output", return_value=listing) as query:
            result = match_adapter(self.hip3, self.no_pci + igpu, 1, evidence=evidence)
        self.assertEqual(result, ("0000:03:00.0", "12345678123456789abc123456789abc"))
        self.assertEqual(evidence, dict(method="windows_pnp", vendor_id="1002", device_id="7590"))
        self.assertIn("/connected", query.call_args.args[0])
        self.assertIn("Display", query.call_args.args[0])
        self.assertEqual(registry.OpenKey.call_args.args[1], "SYSTEM\\CurrentControlSet\\Enum\\" + instance)

    def test_dynamic_pnp_address_and_device_id(self):
        other = dict(self.display, BusNumber=12, Address=(17 << 16) | 2,
                     LocationInformation="", InstanceId=r"PCI\VEN_1002&DEV_73BF\1")
        hip = self.hip.replace("00.0", "11.2")
        vk = self.no_pci.replace("7590", "73bf")
        self.assertEqual(match_adapter(hip, vk, 1, [self.display, other])[0], "0000:0c:11.2")
        with self.assertRaises(ValueError):
            match_adapter(hip, vk, 1, [dict(other, Address=17 << 16)])

    def test_pnp_does_not_override_pci(self):
        with mock.patch.object(pair, "windows_displays", side_effect=AssertionError):
            match_adapter(self.hip, self.vk, 1)
            for vk in (self.vk, self.no_pci + "    pciBus = 3\n"):
                with self.assertRaises(ValueError):
                    match_adapter(self.hip3, vk, 1, [self.display])

    def test_reject_wrong_or_ambiguous_pnp(self):
        for records in [
            [], [dict(self.display, Class="MEDIA")], [self.display, self.display],
            [dict(self.display, BusNumber=12)], [dict(self.display, Address=1)],
            [dict(self.display, LocationInformation=None)],
            [dict(self.display, InstanceId=r"PCI\VEN_1002&DEV_7591\1")],
            [dict(self.display, InstanceId=r"PCI\VEN_10DE&DEV_7590\1")],
            [self.display, dict(self.display, BusNumber=5, LocationInformation="")],
        ]:
            with self.subTest(records=records), self.assertRaises(ValueError):
                match_adapter(self.hip3, self.no_pci, 1, records)

    def test_reject_ambiguous_or_invalid_adapters(self):
        vk = self.no_pci
        hip = self.hip3
        other = vk.replace("GPU0", "GPU1")
        for h, v in [
            (hip.replace("false", "true"), vk), (hip.replace("0000:", "0001:"), vk),
            (hip + "\n" + hip, vk), (hip + "\n0" + hip[1:], vk),
            (hip, vk.replace("7590", "0000")), (hip, vk.replace("9ABC-", "9A-BC-")),
            (hip, vk.replace("DISCRETE", "INTEGRATED")), (hip, vk.replace("1002", "10de")),
            (hip, vk.replace("deviceID", "missing")), (hip, vk.replace("deviceUUID", "missing")),
            (hip, vk.split("deviceUUID")[0] + "deviceUUID = " + "0" * 32),
            (hip, vk + other.replace("12345678-", "22345678-")),
            (hip, vk + other.replace("DISCRETE", "INTEGRATED")),
        ]:
            with self.subTest(hip=h, vk=v), self.assertRaises(ValueError):
                match_adapter(h, v, 1, [self.display])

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
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            argv = ["radeon_pair.py", "--vulkan", "vk.exe", tmp, "--rocm", "hip.exe",
                    str(Path(tmp) / "other"), "--ordinal", "1", "--model", "voxcpm",
                    "--text", "short", "--out", str(out)]
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(pair.subprocess, "check_output") as probe, \
                    self.assertRaises(ValueError):
                pair.main()
            probe.assert_not_called()
            self.assertFalse(out.exists())

    def test_relative_data_root_is_absolute_when_starting_native_probe(self):
        args = SimpleNamespace(model="qwen", text="short", ordinal=1,
                               vulkan=(Path("vk.exe"), Path("homes/vk/data")),
                               vulkan_home=None)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(pair.subprocess, "Popen", side_effect=OSError("stop")) as start, \
                self.assertRaisesRegex(OSError, "stop"):
            pair.run(args, Path(tmp), "test")
        self.assertEqual(start.call_args.args[0][2], Path("homes/vk/data").resolve())

    def test_reject_different_model(self):
        wrong = dict(loaded_backend="qwen", loaded_model="1.7b-base")
        proc = SimpleNamespace(stdout=io.StringIO(json.dumps(wrong)))
        with self.assertRaises(ValueError):
            check_model(proc, io.StringIO(), "qwen", "0.6b-customvoice")

    def test_reject_inactive_backend(self):
        row = sample("rocm", 1)
        row["rocm"].update(hip_dispatch=0, rocblas=0)
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=[json.dumps(row)])
        with self.assertRaises(ValueError):
            step(proc, "rocm", 1, io.StringIO())

    def test_rocm_release_failure_invalidates_sample(self):
        row = sample("rocm", 1)
        row["rocm"]["free_failures"] = 0
        pair.validate_sample(row, "rocm", 1)
        for value in (1, -1, False, None):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "buffer release"):
                row["rocm"]["free_failures"] = value
                pair.validate_sample(row, "rocm", 1)

    def test_hip_only_is_valid_without_rocblas(self):
        row = sample("rocm", 1)
        row["rocm"]["rocblas"] = 0
        pair.validate_sample(row, "rocm", 1, "voxcpm")

    def test_reject_invalid_timings_or_counters(self):
        for field, value in [("first_pcm_ms", None), ("first_pcm_ms", 200), ("load_ms", -1),
                             ("generate_ms", 0), ("audio_seconds", math.nan), ("rtf", .2),
                             ("vk_dispatch", 0), ("vk_submit", -1), ("stream_end", False)]:
            row = sample("vulkan", 3)
            row[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                pair.validate_sample(row, "vulkan", 3)

    def test_matched_work_requires_finished_single_segments_and_five_pairs(self):
        rows = {name: [dict(sample(name, i), patches=62, model_eos="eos")
                       for i in range(3, 9)] for name in ("vulkan", "rocm")}
        rows["vulkan"][0]["patches"] = 61
        result = pair.matched_work(rows, "voxcpm")
        self.assertEqual(result["iterations"], [4, 5, 6, 7, 8])
        self.assertEqual(result["hot"]["rocm"]["generate_ms"]["median"], 106)
        for field, value in (("model_eos", "not_reached"), ("segments", 2)):
            row = rows["rocm"][1]
            before, row[field] = row[field], value
            self.assertNotIn("hot", pair.matched_work(rows, "voxcpm"))
            row[field] = before
        self.assertEqual(pair.matched_work(rows, "omnivoice")["status"], "unavailable")

    def test_hot_statistics(self):
        rows = [dict(first_pcm_ms=i, generate_ms=i, audio_seconds=1, rtf=i / 1000)
                for i in [2, 3, 1, 6, 4, 5]]
        result = summarize({"x": rows})["x"]
        self.assertEqual(result["generate_ms"], dict(median=3.5, p95=6))
        self.assertEqual(result["speed_x"]["p95"], 1000)


def sample(backend, index):
    elapsed = 1000 if index < 3 else 100 + index
    return dict(device=backend.capitalize(), backend="voxcpm", iteration=index, load_ms=400,
                first_pcm_ms=10, generate_ms=elapsed, audio_seconds=1, rtf=elapsed / 1000,
                stream_end=True, model_eos="not_exposed", segments=1,
                vk_dispatch=12 if backend == "vulkan" else 0, vk_submit=2, vk_host_wait=1,
                rocm=None if backend == "vulkan" else dict(
                    hip_dispatch=6, rocblas=3, explicit_sync=4, upload_bytes=42, download_bytes=100))


class ReferenceTest(unittest.TestCase):
    relative = Path("voxcpm/models/2b-q8_0/rev/voices/voxcpm/2b-q8_0/rev/voice_fixed")
    voice = dict(id="custom:fixed", backend="voxcpm", model="2b-q8_0", revision="rev",
                 name="fixed", transcript="test transcript")

    @staticmethod
    def wav(rate=24000, frames=228480, channels=1):
        align = channels * 4
        fmt = struct.pack("<HHIIHH", 3, channels, rate, rate * align, align, 32)
        size = frames * align
        return (b"RIFF" + struct.pack("<I", size + 36) + b"WAVEfmt " + struct.pack("<I", 16)
                + fmt + b"data" + struct.pack("<I", size) + bytes(size))

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / self.relative
        self.directory.mkdir(parents=True)
        (self.directory / "reference.wav").write_bytes(self.wav())
        (self.directory / "voice.json").write_text(json.dumps(self.voice), "utf8")
        self.cache = self.directory / "candle-reference-v1.json"
        self.cache.write_text("stale cache", "utf8")
        hashes = mock.patch.multiple(
            pair, WAV=hashlib.sha256(self.wav()).hexdigest(),
            TRANSCRIPT=hashlib.sha256(self.voice["transcript"].encode()).hexdigest())
        hashes.start()
        self.addCleanup(hashes.stop)

    def test_reference_staging_excludes_stale_features(self):
        copied = check_reference(self.root, self.root / "stage")
        self.assertEqual({p.name for p in copied.iterdir()}, {"voice.json", "reference.wav"})
        self.assertEqual(self.cache.read_text("utf8"), "stale cache")
        with self.assertRaises(ValueError):
            pair.check_cache(copied, "rocm")

    def test_reference_rejects_bad_format_even_with_matching_digest(self):
        for data in (self.wav(rate=16000), self.wav(frames=228479), self.wav(channels=2),
                     self.wav()[:-1], b"broken"):
            (self.directory / "reference.wav").write_bytes(data)
            with mock.patch.object(pair, "WAV", hashlib.sha256(data).hexdigest()), \
                    self.assertRaises(ValueError):
                check_reference(self.root)

    def test_reference_requires_hash_and_exact_voice_identity(self):
        with mock.patch.object(pair, "WAV", "0" * 64), self.assertRaises(ValueError):
            check_reference(self.root)
        for field in ("backend", "revision", "id", "model", "transcript"):
            (self.directory / "voice.json").write_text(json.dumps({**self.voice, field: "x"}), "utf8")
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_reference(self.root)

    def saved(self, device):
        identity = dict(implementation=f"voxcpm-candle-0.11.1:abcd-{device} {{ gpu_id: 0 }}:plan",
                        model="2b-q8_0", revision="rev", precision="f16", weights="a" * 64,
                        wav=pair.WAV, transcript=self.voice["transcript"])
        return dict(identity=identity, frames=60, features=[0.5] * (60 * 4 * 64))

    def test_cache_requires_matching_backend_continuation_and_finite_features(self):
        saved = self.saved("Rocm")
        for bad in [self.saved("Vulkan"), dict(saved, frames=59), dict(saved, features=[]),
                    dict(saved, identity=dict(saved["identity"], transcript=None)),
                    dict(saved, identity=dict(saved["identity"], wav="0" * 64)),
                    dict(saved, features=[math.nan] * (60 * 4 * 64))]:
            self.cache.write_text(json.dumps(bad), "utf8")
            with self.assertRaises(ValueError):
                pair.check_cache(self.directory, "rocm")

    def test_pair_cli_and_gated_native_probe_contract(self):
        other = self.root / "other"
        check_reference(self.root, other)
        out = self.root / "out"
        gates = []

        def probe(cmd, env, **kwargs):
            exe, model, data, wav, name, text, voice = cmd
            self.assertEqual((model, voice), ("voxcpm", "custom:fixed"))
            self.assertEqual(env["TALECHIME_PROBE_GATE"], "1")
            self.assertEqual(env["TALECHIME_PROBE_REPEATS"], "8")
            self.assertEqual(env["TALECHIME_ROCM_DEVICE"], "1")
            self.assertEqual(env["CANDLE_VULKAN_DEVICE"], "uuid:12345678123456789abc123456789abc")
            cache = data / self.relative / self.cache.name
            self.assertFalse(cache.exists())
            cache.write_text(json.dumps(self.saved(name.capitalize())), "utf8")
            header = dict(loaded_backend=model, loaded_model=env["TALECHIME_PROBE_MODEL"])
            rows = [header] + [sample(name, i) for i in range(9)]
            process = mock.MagicMock()
            process.__enter__.return_value = process
            process.stdout = io.StringIO("".join(json.dumps(row) + "\n" for row in rows))
            process.stdin.write.side_effect = lambda line: gates.append((name, line))
            process.wait.return_value = 0
            return process

        argv = ["radeon_pair.py", "--vulkan", "vk.exe", str(self.root),
                "--rocm", "hip.exe", str(other), "--ordinal", "1", "--text", "short",
                "--model", "voxcpm", "--out", str(out)]
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.object(pair.subprocess, "check_output", side_effect=[
                    PairTest.hip.encode(), PairTest.vk.encode()]), \
                mock.patch.object(pair.subprocess, "run"), \
                mock.patch.object(pair.subprocess, "Popen", side_effect=probe):
            pair.main()
        result = json.loads((out / "summary.json").read_text("utf8"))
        self.assertEqual(gates, [("vulkan" if side == "A" else "rocm", "go\n")
                                 for side in "AABB" + "ABBA" * 3])
        for name in ("vulkan", "rocm"):
            self.assertEqual(len((out / f"{name}.jsonl").read_text("utf8").splitlines()), 10)
            self.assertEqual(result["cold"][name]["load_ms"], 400)
            self.assertEqual(result["cold"][name]["generate_ms"], 1000)
            self.assertEqual(result["cold"][name]["model_eos"], "not_exposed")
            metrics = result["hot"][name]["generate_ms"]
            self.assertEqual(metrics["median"], 105.5)
            self.assertEqual(metrics["p95"], 108)
            self.assertAlmostEqual(metrics["stdev"], math.sqrt(3.5))
        self.assertEqual(result["hot"]["rocm"]["rocblas"]["median"], 3)
        self.assertEqual(result["hot"]["vulkan"]["vk_submit"]["median"], 2)
        self.assertEqual(result["reference"]["frames"], 60)
        self.assertNotIn(self.voice["transcript"], json.dumps(result))
        self.assertEqual(self.cache.read_text("utf8"), "stale cache")
        self.assertFalse(list(out.rglob("voice.json")))


if __name__ == "__main__":
    unittest.main()
