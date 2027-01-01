import base64
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from radeon_pair import MODELS, summarize
from radeon_report import SIDES, collect, render_report, waveform


def wav(samples, floating=True, extended=False, channels=1):
    code, bits, kind = (3, 32, "f") if floating else (1, 16, "h")
    align = channels * bits // 8
    fmt = struct.pack("<HHIIHH", 65534 if extended else code, channels, 24000,
                      24000 * align, align, bits)
    if extended:
        fmt += struct.pack("<HHII", 22, bits, 4, code)
        fmt += bytes.fromhex("00001000800000aa00389b71")
    data = struct.pack(f"<{len(samples)}{kind}", *samples)
    content = b"WAVEfmt " + struct.pack("<I", len(fmt)) + fmt
    content += b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(content)) + content


def row(side, i, model="qwen", factor=1):
    elapsed = (1000 if i < 3 else i * 10) * factor
    return dict(backend=model, device=side.capitalize(), iteration=i, load_ms=800,
                stream_end=True, model_eos="not_exposed", generate_ms=elapsed,
                first_pcm_ms=elapsed / 2, audio_seconds=1, rtf=elapsed / 1000,
                vk_dispatch=100 if side == "vulkan" else 0, vk_submit=3, vk_host_wait=2,
                rocm=dict(hip_dispatch=75, rocblas=0, explicit_sync=3, upload_bytes=121,
                          download_bytes=456) if side == "rocm" else None)


def fixture(folder, model="qwen", text="short", factor=1):
    folder.mkdir(parents=True, exist_ok=True)
    hot = {}
    for side in SIDES:
        header = dict(loaded_backend=model, loaded_model=MODELS[model][0])
        rows = [row(side, i, model, factor) for i in range(9)]
        hot[side] = rows[3:]
        (folder / f"{side}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in [header, *rows]), "utf8")
        samples = [0, 0.5 if side == "vulkan" else -0.25, 0, 0] * 6000
        (folder / f"{side}.3.wav").write_bytes(wav(samples, extended=side == "vulkan"))
    result = dict(model=model, text=text, seed=42, order="ABBA" * 3,
                  pci="0000:0c:00.0", uuid="a" * 32, hot=summarize(hot))
    (folder / "summary.json").write_text(json.dumps(result), "utf8")
    return result


def payload(html):
    return json.loads(html.split('id="data">')[1].split("</script>")[0])


class ReportTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_diagnostic_cannot_be_promoted_even_with_complete_data(self):
        folder = self.root / "smoke"
        fixture(folder)
        path = folder / "summary.json"
        info = json.loads(path.read_text("utf8"))
        info["diagnostic"] = True
        path.write_text(json.dumps(info), "utf8")
        run = collect(folder)[0]
        self.assertFalse(run["timing_ok"])
        self.assertTrue(run["diagnostic"])
        self.assertEqual(len(run["clips"]), 2)

    def test_group_monitoring_omits_missing_counters_and_rejects_corruption(self):
        folder = self.root / "group"
        fixture(folder)
        log = folder / "samples.jsonl"
        log.write_text('{"gpu":99,"mb":null}\n{"gpu":85,"cpu":22}\n', "utf8")
        run = collect(folder)[0]
        self.assertEqual(run["telemetry"]["gpu"], dict(median=92, peak=99, samples=2))
        self.assertNotIn("mb", run["telemetry"])
        log.write_text('{"gpu":101}', "utf8")
        run = collect(folder)[0]
        self.assertEqual(run["telemetry"], {})
        self.assertTrue(run["issues"])
        self.assertTrue(run["timing_ok"])

    def test_recursive_stages_keep_repeated_runs_and_common_hot_audio(self):
        for stage in ("01/default", "02/tuned"):
            fixture(self.root / stage / "short")
        folder = self.root / "01/default/other"
        fixture(folder)
        for side in SIDES:
            (folder / f"{side}.wav").write_bytes(wav([0.1]))
        (folder / "vulkan-segments").mkdir()
        (folder / "vulkan-segments/001.wav").write_bytes(wav([0.1]))
        runs = collect(self.root)
        self.assertEqual([r["stage"] for r in runs], ["01/default", "01/default", "02/tuned"])
        self.assertEqual(len({r["path"] for r in runs}), 3)
        for run in runs:
            self.assertTrue(run["timing_ok"], run["issues"])
            self.assertEqual(run["issues"], [])
            self.assertEqual(run["sides"]["vulkan"]["count"], 6)
            self.assertEqual(run["sides"]["vulkan"]["stats"]["generate_ms"],
                             dict(median=55, p95=80))
            self.assertEqual(run["sides"]["rocm"]["rounds"][3]["rocblas"], 0)
            self.assertEqual(run["sides"]["rocm"]["rounds"][3]["download_bytes"], 456)
            self.assertEqual(run["clips"]["vulkan"]["iteration"], 3)
            self.assertEqual(run["clips"]["rocm"]["peak"], 0.25)
        self.assertEqual(collect(folder, 0)[0]["clips"]["vulkan"]["iteration"], 0)
        self.assertEqual(collect(folder, 4)[0]["clips"], {})

    def test_new_summary_without_logs_preserves_cold_and_dispersion(self):
        header = fixture(self.root, "voxcpm", "long")
        header.update(cold={s: row(s, 0, "voxcpm") for s in SIDES},
                      reference=dict(precision="f16", frames=60, transcript="private"),
                      adapter=dict(method="windows_pnp"))
        header["hot"]["rocm"]["rocblas"] = dict(median=0, p95=0, stdev=0)
        header["hot"]["rocm"]["rtf"].update(stdev=0.01, min=0.03, max=0.08)
        (self.root / "summary.json").write_text(json.dumps(header), "utf8")
        (self.root / "rocm.jsonl").unlink()
        run = collect(self.root)[0]
        self.assertFalse(run["timing_ok"])
        self.assertEqual(run["sides"]["rocm"]["cold"]["load_ms"], 800)
        self.assertEqual(run["sides"]["rocm"]["stats"]["rocblas"]["median"], 0)
        self.assertEqual(run["sides"]["rocm"]["stats"]["rtf"]["stdev"], 0.01)
        self.assertEqual(run["evidence"]["reference"], dict(precision="f16", frames=60))
        self.assertEqual(run["evidence"]["adapter"]["method"], "windows_pnp")

    def test_interrupted_no_summary_and_invalid_rows_excluded_from_estimates(self):
        log = [dict(loaded_backend="qwen", loaded_model=MODELS["qwen"][0]),
               *[row("vulkan", i) for i in range(4)],
               dict(row("vulkan", 4), stream_end=False), dict(row("vulkan", 5), vk_dispatch=0),
               dict(row("vulkan", 6), rtf=float("nan")), row("vulkan", 3)]
        (self.root / "vulkan.jsonl").write_text(
            "\n".join(map(json.dumps, log)) + "\n{", "utf8")
        (self.root / "vulkan.err").write_text("sensitive stderr", "utf8")
        html = render_report(self.root)
        self.assertNotIn("sensitive stderr", html)
        run = payload(html)["runs"][0]
        self.assertFalse(run["timing_ok"])
        self.assertEqual((run["model"], run["text"]), ("qwen", "unknown"))
        vk = run["sides"]["vulkan"]
        self.assertEqual((vk["count"], vk["source"]), (1, "日志试算"))
        self.assertEqual(vk["stats"]["rtf"]["median"], 0.03)
        self.assertEqual(run["sides"]["rocm"]["source"], "无统计")
        self.assertTrue(any("损坏" in msg for msg in run["issues"]))

    def test_failed_or_inconsistent_results_not_comparable(self):
        header = fixture(self.root)
        for change in [dict(seed=1), dict(uuid="0" * 32), dict(order="AB"),
                       dict(status="failed", error="HIP 失败"), dict(warmups=0),
                       dict(hot={}), dict(model=["qwen"]), dict(text=None)]:
            with self.subTest(change=change):
                (self.root / "summary.json").write_text(json.dumps(dict(header, **change)), "utf8")
                self.assertFalse(collect(self.root)[0]["timing_ok"])
        header["hot"]["rocm"]["rtf"]["median"] = 0.001
        (self.root / "summary.json").write_text(json.dumps(header), "utf8")
        self.assertFalse(collect(self.root)[0]["timing_ok"])

    def test_partial_audio_corruption_and_single_side(self):
        (self.root / "summary.json").write_text("{", "utf8")
        (self.root / "rocm.3.wav").write_bytes(b"broken")
        (self.root / "vulkan.3.wav").write_bytes(wav([0, 0.75]))
        (self.root / "rocm.4.wav").write_bytes(wav([float("inf")]))
        (self.root / "reference.wav").write_bytes(wav([0.125]))
        run = collect(self.root)[0]
        self.assertEqual(list(run["clips"]), ["vulkan"])
        self.assertEqual(run["clips"]["vulkan"]["peak"], 0.75)
        self.assertTrue(any("非有限" in s for s in run["issues"]))
        (self.root / "rocm.4.wav").write_bytes(wav([0.25]))
        (self.root / "vulkan.4.wav").write_bytes(wav([0.5]))
        self.assertEqual([c["iteration"] for c in collect(self.root)[0]["clips"].values()], [4, 4])

    def test_pcm_stereo_and_extensible_float(self):
        stereo = waveform(wav([0, -32768, 8192, 16384], False, channels=2))
        self.assertEqual(stereo["seconds"], 2 / 24000)
        self.assertEqual(stereo["waveform"], [1000, 500])
        floating = waveform(wav([1.25, 0, -0.25], extended=True))
        self.assertEqual(floating["peak"], 1.25)
        self.assertEqual(floating["waveform"], [1000, 0, 250])
        with self.assertRaises(ValueError):
            waveform(wav([0.0])[:-1])

    def test_empty_and_error_only(self):
        self.assertEqual(payload(render_report(self.root))["runs"], [])
        (self.root / "rocm.err").touch()
        run = payload(render_report(self.root))["runs"][0]
        self.assertFalse(run["timing_ok"])
        for side in SIDES:
            for key in ("generate_ms", "first_pcm_ms", "rtf", "speed_x", "audio_seconds"):
                self.assertEqual(run["sides"][side]["stats"][key], {})

    def test_offline_cli_embeds_exact_wav_and_escapes_environment(self):
        fixture(self.root / "results", "omnivoice", "long")
        env, output = self.root / "环境说明.txt", self.root / "out/report.html"
        description = "驱动和 SDK\n</script><script>alert(1)</script>"
        env.write_text(description, "utf-8-sig")
        subprocess.run([sys.executable, "-B", Path(__file__).with_name("radeon_report.py"),
                        "--root", self.root, "--out", output, "--env", env], check=True)
        html = output.read_text("utf8")
        self.assertNotIn("</script><script>alert", html)
        self.assertNotIn("https://", html)
        self.assertNotIn(str(self.root), html)
        self.assertIn("待人工试听", html)
        data = payload(html)
        self.assertEqual(data["environment"], description)
        src = data["runs"][0]["clips"]["vulkan"]["src"]
        self.assertTrue(src.startswith("data:audio/wav;base64,"))
        self.assertEqual(base64.b64decode(src.split(",")[1]),
                         (self.root / "results/vulkan.3.wav").read_bytes())


if __name__ == "__main__":
    unittest.main()
