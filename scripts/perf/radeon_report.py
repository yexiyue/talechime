"""生成单文件离线报告。仅使用 Python 标准库与同目录 radeon_pair.py。

python scripts/perf/radeon_report.py --root results --env environment.txt --out report.html

推荐目录为 results/阶段/模型-句长/summary.json。也支持直接指定单组目录。
额外的功能诊断组须在 summary.json 声明 diagnostic 为 true，禁用性能对比。
可选 samples.jsonl 每行记录整组 cpu、gpu 百分比，mb 为本地显存驻留 MiB，temp、hot 为摄氏度。
环境说明按 UTF-8 纯文本嵌入，请先脱敏。报告包含原始样音，请勿提交。
"""
import argparse
import base64
import json
import math
import os
import re
import statistics
import struct
import sys
from pathlib import Path

from radeon_pair import MODELS, TEXT, summarize

SIDES = ("vulkan", "rocm")
LABELS = dict(vulkan="Vulkan", rocm="ROCm")
NAMES = dict(qwen="Qwen3-TTS", voxcpm="VoxCPM2", omnivoice="OmniVoice")
METRICS = ("first_pcm_ms", "generate_ms", "audio_seconds", "rtf", "speed_x")
COUNTERS = {
    "vulkan": ("vk_dispatch", "vk_submit", "vk_host_wait"),
    "rocm": ("hip_dispatch", "rocblas", "explicit_sync", "upload_bytes", "download_bytes"),
}
SAMPLE = re.compile(r"(vulkan|rocm)(?:\.([1-9]\d{0,5}))?\.wav$")
MARKERS = {"summary.json", "vulkan.jsonl", "rocm.jsonl", "vulkan.err", "rocm.err"}


def number(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def mapping(value):
    return value if isinstance(value, dict) else {}


def read_json(path, issues):
    if path.is_symlink() or not path.is_file():
        issues.append("缺少 summary.json，运行可能中断，无法确认同卡配对。")
        return {}
    try:
        obj = json.loads(path.read_text("utf-8-sig"))
        if not isinstance(obj, dict):
            raise ValueError
        return obj
    except (OSError, ValueError):
        issues.append("summary.json 读取失败，仅展示可用记录。")
        return {}


def read_log(path, issues):
    header, rows = {}, []
    try:
        if path.is_symlink() or not path.is_file():
            raise OSError
        with path.open("rb") as log:
            for line, raw in enumerate(log, 1):
                if not raw.strip():
                    continue
                try:
                    row = json.loads(raw)
                    if not isinstance(row, dict):
                        raise ValueError
                except ValueError:
                    issues.append(f"{path.name} 第 {line} 行损坏。")
                    continue
                if "loaded_backend" in row:
                    header = row
                if "generate_ms" in row:
                    rows.append(row)
    except OSError:
        issues.append(f"{path.name} 缺失或不可读。")
    return header, rows


def sample_error(row, side, model, seen):
    i = row.get("iteration")
    if type(i) is not int or i < 0 or i in seen:
        return "轮次无效或重复"
    seen.add(i)
    if str(row.get("device")).lower() != side or row.get("backend") != model:
        return "设备或模型不符"
    if row.get("stream_end") is not True:
        return "流未结束"
    if not all(number(row.get(k)) for k in METRICS[:-1]) or not all(
        row[k] > 0 for k in ("audio_seconds", "generate_ms", "rtf")
    ):
        return "计时数据无效"
    if (not number(row.get("load_ms")) or row["first_pcm_ms"] > row["generate_ms"]
            or not math.isclose(row["rtf"], row["generate_ms"] / 1000 / row["audio_seconds"])):
        return "计时数据不一致"
    counters = mapping(row.get("rocm"))
    activity = [row.get("vk_dispatch")] if side == "vulkan" else [
        counters.get("hip_dispatch"), counters.get("rocblas")
    ]
    counts = row if side == "vulkan" else counters
    if any(type(counts.get(k)) is not int or counts[k] < 0 for k in COUNTERS[side]):
        return "计数器无效或缺失"
    if not any(n > 0 for n in activity):
        return "无 GPU 活动证据"
    return ""


def hot_metrics(source, side):
    return {
        k: {stat: n for stat, n in mapping(source.get(k)).items()
            if stat in ("median", "p95", "stdev", "min", "max") and number(n)
            and (n > 0 or stat == "stdev" or k not in METRICS[1:])}
        for k in METRICS + COUNTERS[side]
    }


def measurements(side, model, header, rows, summary, issues):
    diagnostic = summary.get("diagnostic") is True
    name = LABELS[side]
    expected = MODELS.get(model)
    loaded = (expected and header.get("loaded_backend") == model
              and header.get("loaded_model") == expected[0])
    if not loaded:
        issues.append(f"{name} 加载记录缺失或与模型不符。")
    seen, rounds, hot = set(), [], []
    for row in rows:
        error = sample_error(row, side, model, seen)
        i = row.get("iteration")
        if not error and i >= 3:
            hot.append(row)
        fields = ("load_ms", *METRICS[:-1], "vk_dispatch", "vk_submit", "vk_host_wait")
        values = {k: row[k] for k in fields if number(row.get(k))}
        counters = mapping(row.get("rocm"))
        for k in COUNTERS["rocm"]:
            if number(counters.get(k)):
                values[k] = counters[k]
        details = mapping(row.get(side))
        for k in ("upload_calls", "download_calls", "upload_bytes", "download_bytes",
                  "live_buffer_bytes", "peak_buffer_bytes", "free_failures", "host_fallbacks",
                  "context_peak_allocated_bytes"):
            if number(details.get(k)):
                values[k] = details[k]
        for k in ("frames_generated", "patches", "frames_per_second", "patches_per_second",
                  "output_tokens_per_second"):
            if number(row.get(k)):
                values[k] = row[k]
        usage = mapping(row.get("usage"))
        if number(usage.get("output_tokens")):
            values["output_tokens"] = usage["output_tokens"]
        eos = row.get("completion_reason") or row.get("model_eos")
        rounds.append(dict(values, iteration=i if type(i) is int else None,
                           error=error, eos=eos if isinstance(eos, str) else None))
    raw = mapping(mapping(summary.get("hot")).get(side))
    stats = hot_metrics(raw, side)
    computed = summarize({side: hot})[side] if hot else {}
    complete = bool(loaded and [r["iteration"] for r in rounds] == list(range(9))
                    and not any(r["error"] for r in rounds))
    if not complete and not diagnostic:
        issues.append(f"{name} 逐轮证据不完整，有效热运行 {len(hot)}/6 轮。")
    if not any(stats[k] for k in METRICS):
        stats.update(computed)
        source = "日志试算" if hot else "无统计"
        if not diagnostic:
            issues.append(f"{name} 缺少正式汇总。")
    else:
        source = "汇总"
        if any(not {"median", "p95"} <= stats[k].keys() for k in METRICS):
            issues.append(f"{name} 汇总指标不全。")
        if complete and any(
            not math.isclose(stats[k].get(stat, -1), value, rel_tol=1e-6)
            for k, metric in computed.items() for stat, value in metric.items()
        ):
            issues.append(f"{name} 汇总与逐轮数据不符。")
    cold = next((r for r in rounds if r["iteration"] == 0 and not r["error"]), None)
    recorded = mapping(mapping(summary.get("cold")).get(side))
    if recorded:
        if recorded.get("iteration") != 0 or sample_error(recorded, side, model, set()):
            issues.append(f"{name} 冷启动汇总无效。")
        else:
            values = {k: recorded[k] for k in ("load_ms", *METRICS[:-1])}
            if cold and any(cold.get(k) != v for k, v in values.items()):
                issues.append(f"{name} 冷启动汇总与日志不符。")
            cold = cold or values
    return dict(rounds=rounds, cold=cold, stats=stats, source=source, count=len(hot))


def waveform(wav):
    """Read uncompressed native_probe float32 (including WAVE_FORMAT_EXTENSIBLE) or PCM."""
    if wav[:4] != b"RIFF" or wav[8:12] != b"WAVE" or len(wav) < 12:
        raise ValueError("缺少 WAV 文件头")
    end = struct.unpack_from("<I", wav, 4)[0] + 8
    if end > len(wav):
        raise ValueError("WAV 文件截断")
    pos, fmt, data = 12, b"", b""
    while pos + 8 <= end:
        tag, size = struct.unpack_from("<4sI", wav, pos)
        pos += 8
        if pos + size > end:
            raise ValueError("WAV 数据块截断")
        if tag == b"fmt ":
            fmt = wav[pos:pos + size]
        if tag == b"data":
            data = memoryview(wav)[pos:pos + size]
        pos += size + size % 2
    if len(fmt) < 16 or not data:
        raise ValueError("缺少格式或音频数据")
    codec, channels, rate, _, align, bits = struct.unpack_from("<HHIIHH", fmt)
    if codec == 0xFFFE and len(fmt) >= 40:
        if fmt[28:40] != bytes.fromhex("00001000800000aa00389b71"):
            raise ValueError("不支持的 WAV 子格式")
        codec = struct.unpack_from("<I", fmt, 24)[0]
    code = {(3, 32): "f", (1, 16): "h", (1, 32): "i", (1, 8): "B"}.get((codec, bits))
    if not code or not channels or not rate or align != channels * bits // 8 or len(data) % align:
        raise ValueError("不支持的 WAV 格式或帧不完整")
    frames = len(data) // align
    buckets = min(480, frames)
    peaks = [0.0] * buckets
    scale = 1 if codec == 3 else 1 << (bits - 1)
    offset = 128 if bits == 8 else 0
    for index, (sample,) in enumerate(struct.iter_unpack("<" + code, data)):
        if not math.isfinite(sample):
            raise ValueError("含非有限采样")
        bucket = index * buckets // (frames * channels)
        peaks[bucket] = max(peaks[bucket], abs(sample - offset) / scale)
    return dict(seconds=frames / rate, rate=rate, peak=max(peaks),
                waveform=[round(min(1, p) * 1000) for p in peaks])


def audio_pair(folder, files, sides, issues, iteration):
    """Prefer a common hot round, never present different iterations as a blind pair."""
    paths = {side: {} for side in SIDES}
    for path in files:
        match = SAMPLE.fullmatch(path.name)
        if match:
            i = int(match[2] or 0)
            if iteration is None or i == iteration:
                paths[match[1]][i] = path

    def read(side, index):
        path = paths[side][index]
        try:
            raw = path.read_bytes()
            info = waveform(raw)
        except (ValueError, OSError) as exc:
            reason = str(exc) if isinstance(exc, ValueError) else "读取失败"
            issues.append(f"{path.name} {reason}。")
            return None
        row = next((r for r in sides[side]["rounds"] if r["iteration"] == index), {})
        if not row or row["error"]:
            issues.append(f"{path.name} 缺少对应的有效日志，仅供排查。")
        elif abs(info["seconds"] - row["audio_seconds"]) > 1 / info["rate"]:
            issues.append(f"{path.name} 时长与日志不符。")
        if info["peak"] == 0 or info["peak"] >= 1:
            issues.append(f"{path.name} 全静音或峰值达到满幅，请复核。")
        return dict(info, iteration=index, src="data:audio/wav;base64," +
                    base64.b64encode(raw).decode("ascii"))

    def priority(i):
        return (i < 3, i)

    fallback = {}
    common = paths["vulkan"].keys() & paths["rocm"].keys()
    for i in sorted(common, key=priority):
        pair = {s: read(s, i) for s in SIDES}
        if all(pair.values()):
            return pair
        for side, clip in pair.items():
            if clip:
                fallback.setdefault(side, clip)
    for side in SIDES:
        if side in fallback:
            continue
        for i in sorted(paths[side].keys() - common, key=priority):
            clip = read(side, i)
            if clip:
                fallback[side] = clip
                break
        if side not in fallback:
            issues.append(f"{LABELS[side]} 无可用样音。")
    return fallback


def monitoring(path, issues):
    """Optional whole-adapter samples, never attributed to one of the two processes."""
    if path.is_symlink() or not path.is_file():
        return {}
    limits = dict(gpu=100, cpu=100, mb=1048576, temp=150, hot=150)
    values = {k: [] for k in limits}
    try:
        with path.open("rb") as f:
            for line in f:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError
                for key, upper in limits.items():
                    sample = row.get(key)
                    if sample is None:
                        continue
                    if not number(sample) or sample > upper:
                        raise ValueError
                    values[key].append(sample)
    except (ValueError, OSError):
        issues.append("整组采样文件损坏，已忽略利用率、显存与温度数据。")
        return {}
    return {k: dict(median=statistics.median(v), peak=max(v), samples=len(v))
            for k, v in values.items() if v}


def collect_run(root, folder, files, iteration):
    issues = []
    summary = read_json(folder / "summary.json", issues)
    logs = {s: read_log(folder / f"{s}.jsonl", issues) for s in SIDES}
    model = summary.get("model")
    if model not in tuple(MODELS):
        found = {h["loaded_backend"] for h, _ in logs.values()
                 if h.get("loaded_backend") in tuple(MODELS)}
        model = found.pop() if len(found) == 1 else "unknown"
        issues.append("汇总缺少有效模型标识。")
    text = summary.get("text")
    if text not in tuple(TEXT):
        text = "unknown"
        issues.append("句长未知，未按目录名猜测。")
    sides = {s: measurements(s, model, *logs[s], summary, issues) for s in SIDES}
    pci, uuid = str(summary.get("pci") or ""), str(summary.get("uuid") or "").replace("-", "")
    if not (re.fullmatch(r"[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]", pci, re.I)
            and re.fullmatch(r"[0-9a-f]{32}", uuid, re.I) and int(uuid, 16)):
        issues.append("PCI 地址或 UUID 缺失或无效，无法核对同卡身份。")
    seed, order = summary.get("seed"), summary.get("order")
    diagnostic = summary.get("diagnostic") is True
    if diagnostic:
        issues.append("单进程功能诊断，存在其他负载。仅展示实际观测，禁止用作性能排名或实时性验收。")
    elif (seed != 42 or order != "ABBA" * 3 or summary.get("warmups", 2) != 2
            or summary.get("hot_per_backend", 6) != 6):
        issues.append("未确认种子 42、两次预热和三组 ABBA 顺序。")
    failed = summary.get("error") or summary.get("failure")
    if (failed or summary.get("success") is False
            or str(summary.get("status")).lower() in ("error", "failed", "blocked")):
        issues.append("汇总标记失败或阻塞" + (f" · {failed}" if failed else ""))
    evidence = {}
    for key, fields in (
        ("adapter", ("method", "vendor_id", "device_id")),
        ("reference", ("runtime", "revision", "manifest_sha256", "precision", "frames",
                       "wav_sha256", "transcript_sha256", "continuation_source")),
    ):
        record = mapping(summary.get(key))
        if record:
            evidence[key] = {k: record[k] for k in fields if isinstance(record.get(k), str)
                             or number(record.get(k))}
    for key in ("gemm_mode", "vulkan_plan"):
        if isinstance(summary.get(key), str):
            evidence[key] = summary[key]
    work = mapping(summary.get("matched_work"))
    timing_ok = not issues
    telemetry = monitoring(folder / "samples.jsonl", issues)
    clips = audio_pair(folder, files, sides, issues, iteration)
    rel = folder.relative_to(root)
    stage = rel.parent.as_posix() if len(rel.parts) > 1 else folder.name
    return dict(stage=stage, path=rel.as_posix(), model=model, text=text,
                pci=pci.lower(), uuid=uuid.lower(), seed=seed if number(seed) else None,
                order=order if isinstance(order, str) else None, timing_ok=timing_ok,
                sides=sides, clips=clips, evidence=evidence, issues=issues, work=work, telemetry=telemetry, diagnostic=diagnostic)


def collect(root, iteration=None):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    runs = []
    for folder, dirs, names in os.walk(root):
        dirs.sort()
        files = [Path(folder) / n for n in names if n in MARKERS or SAMPLE.fullmatch(n)]
        files = [p for p in files if not p.is_symlink() and p.is_file()]
        if files:
            dirs[:] = [d for d in dirs if d not in ("vulkan-cache", "rocm-cache")
                       and not (d.endswith("-segments") and SAMPLE.fullmatch(d[:-9] + ".wav"))]
            runs.append(collect_run(root, Path(folder), files, iteration))
    return runs


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; media-src data:">
<title>Radeon 语音合成基准 · TaleChime</title>
<style>
:root{color-scheme:light dark;--bg:#fff;--ink:#18242c;--sub:#51616e;--line:#d1dadd;
--soft:#f2f6f7;--accent:#03675f;--warn:#914409}
@media(prefers-color-scheme:dark){
:root{--bg:#141a1e;--ink:#e0e8ec;--sub:#b3c1cb;--line:#39474e;
--soft:#202a30;--accent:#6ddaca;--warn:#ffbc7a}}
*{box-sizing:border-box}
body{max-width:1160px;margin:auto;padding:28px clamp(16px,4vw,48px) 60px;
font:15px/1.65 system-ui,sans-serif;color:var(--ink);background:var(--bg);
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
header,.bar{display:flex;align-items:center;gap:12px 20px;flex-wrap:wrap}
header{border-bottom:1px solid var(--line);padding-bottom:18px;justify-content:space-between}
h1,h2,h3,p{margin:0}h1{font-size:23px}h2{font-size:18px}h3{font-size:16px}
p{margin-top:8px}small,label,.note{font-size:14px;color:var(--sub)}
label{display:grid;gap:4px;max-width:100%}select,button{font:inherit;color:var(--ink);
border:1px solid var(--line);border-radius:6px;padding:7px 12px;background:var(--bg);
cursor:pointer;max-width:100%;min-width:0}
select:hover,button:hover:enabled{border-color:var(--accent)}
button:disabled{cursor:default;color:var(--sub);background:var(--soft)}
:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
button:enabled,strong,summary{color:var(--accent)}.warn{color:var(--warn)}
section,details,#filters{margin-top:24px}
#stageLabel{flex:1 1 220px;min-width:0}#sentence{font-size:17px;margin:16px 0}
#listen{justify-content:space-between}
#players{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px;margin-top:12px}
article{min-width:0;border-top:1px solid var(--line);padding-top:12px}
article .bar{justify-content:space-between}
audio,svg{display:block;width:100%;margin-top:10px}audio{height:42px}
svg{height:76px;background:var(--soft);stroke:var(--accent);stroke-width:1.5}
#players:empty, [hidden]{display:none!important}
.scroll{overflow:auto;margin-top:10px}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:14px}
th,td{padding:9px 12px;border-bottom:1px solid var(--line)}
th{background:var(--soft);font-weight:500;color:var(--sub)}
th:first-child,td:first-child{text-align:left}
tr:hover td{background:var(--soft)}
details{border-top:1px solid var(--line);padding-top:12px}
summary{font-weight:600;cursor:pointer}pre{white-space:pre-wrap;font:inherit;background:var(--soft);padding:14px}
ul{margin:8px 0;padding-left:1.3em}
@media(max-width:660px){#players{grid-template-columns:1fr;gap:16px}
h1{font-size:20px}body{padding-top:16px}.bar{gap:8px 14px}#stageLabel{flex-basis:100%}}
</style>
<header><h1>Radeon 语音合成基准</h1><span class="note">TaleChime · 离线报告</span></header>
<noscript>请允许本地 JavaScript 以切换样本和查看报告。</noscript>
<main>
<div id="filters" class="bar">
<label>模型<select id="model"></select></label>
<label>句长<select id="length"></select></label>
<label id="stageLabel">阶段 / 优化路径<select id="stage"></select></label>
</div>
<p id="sentence"></p>
<div class="bar" id="listen"><h2>对照试听</h2><span class="warn">待人工试听</span>
<button id="blind">A/B 盲听</button></div>
<div id="players"></div>
<p class="note" id="hint" aria-live="polite"></p>
<p class="note">请核对吐字、发音、音色、漏字、重复、断尾、杂音、爆音和朦胧感。波形按满幅绘制，试听不会自动标记质量通过。</p>
<div id="evidence">
<section id="status" aria-live="polite"></section>
<details id="index"><summary id="coverage"></summary><div id="entries"></div></details>
<div id="measures">
<section id="hotblock"><h2>热运行性能</h2>
<p class="note">各项显示中位数 / P95。RTF 为合成耗时除以实际音频时长，越低越快。倍速按每轮 RTF 的倒数统计。</p>
<div id="hot"></div></section><div id="telemetry"></div>
<section><h2 id="coldtitle">模型加载与冷启动</h2><div id="cold"></div></section>
<section><div class="bar"><h2>优化前后对比</h2>
<label>对照基线<select id="base"></select></label></div>
<div id="compare"></div></section>
<details id="details"><summary>每轮计时、提交、等待与传输</summary>
<p class="note">第 0 轮为冷启动，第 1、2 轮为预热，第 3 轮起为正式样本。显式同步不含同步复制。流结束不代表模型自然结束。ROCm 缓冲区统计不含内存池预留和库工作区。Vulkan 峰值按上下文统计，两者均不代表整卡显存。</p>
<div id="rounds"></div></details>
</div>
<section><h2>测试环境与验证边界</h2>
<p id="identity"></p><pre id="metadata" hidden></pre><pre id="environment"></pre>
<p>输入来自 radeon_pair.py 常驻自然合成流程。阶段名来自目录，仅作标签。PCI 和 UUID 取自汇总，未独立复验显卡、Release 构建、权重、采样条件和实际精度。</p>
<p>请在环境说明中核对系统、CPU、内存、GPU、显存、gfx、驱动、SDK、两仓库修订及构建选项。VoxCPM2 还需核对固定参考音频、转写摘要、采样率、续写状态和特征缓存。</p>
<p>首次调优耗时和具体 CPU 回退算子需另附记录。自然等量配对只统计同帧或同块且单段正常结束的轮次，不替代固定步数测试。缺测以“—”表示，不能按零处理。默认 Vulkan、自动调优、HIP 和 rocBLAS 的路径需另核对配置和逐轮计数。</p>
<p>模型结束原因、数值正确性、无回退、取消复用、稳定性和人工音质需分别验收。仅凭 RTF &lt; 1 不能确认实时生成或优化有效。</p>
</section>
</div></main>
<script type="application/json" id="data">__DATA__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const {runs, models, texts, labels, environment, conditions} = JSON.parse($("data").textContent);
const sides = Object.keys(labels);
const keys = ["first_pcm_ms","generate_ms","audio_seconds","rtf","speed_x"];
const columns = ["首段 PCM (ms)","合成 (ms)","音频 (s)","RTF","倍速 (×)"];
const fmt = n => Number.isFinite(n) ? String(+n.toFixed(4)) : "—";
const phase = i => i === 0 ? "冷启动" : i < 3 ? "预热 " + i : "正式 " + i;
const node = (tag, text, style) => {
  const el = document.createElement(tag);
  el.textContent = text;
  if (style) el.className = style;
  return el;
};
function table(parent, headers, rows) {
  const box = node("div", "", "scroll"), t = document.createElement("table");
  const tr = t.createTHead().insertRow();
  headers.forEach(h => tr.append(node("th", h)));
  const body = t.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (const value of row) line.insertCell().textContent = value;
  }
  box.append(t);
  parent.append(box);
}
function options(id, pairs, value) {
  const select = $(id);
  select.replaceChildren(...pairs.map(([v, name]) => new Option(name, v)));
  select.disabled = pairs.length < 2;
  if (pairs.some(([v]) => String(v) === value)) select.value = value;
}
function indexRuns() {
  $("index").hidden = runs.length < 2;
  if (runs.length < 2) return;
  const incomplete = runs.filter(r => !r.timing_ok).length;
  const paired = runs.filter(r => isPair(r.clips)).length;
  $("coverage").textContent = "全部记录 · " + runs.length + " 组 · " + incomplete +
    " 组计时证据不完整 · " + paired + " 组可盲听";
  table($("entries"),["结果目录","模型","句长","计时核对","样音","查看"],
    runs.map(r => [r.path,models[r.model] || "未知",new Map(lengths).get(r.text),
      r.timing_ok ? "一致" : "待核查",isPair(r.clips) ? "同轮配对" : "未配对",""]));
  $("entries").querySelectorAll("tbody tr").forEach((tr,i) => {
    const button = node("button","切换");
    button.onclick = () => {
      const run = runs[i];
      $("model").value = run.model;
      $("length").value = run.text;
      $("index").open = false;
      selectGroup(run);
      $("model").focus();
    };
    tr.lastChild.append(button);
  });
}
function isPair(clips) {
  return Boolean(clips.vulkan && clips.rocm && clips.vulkan.iteration === clips.rocm.iteration);
}
function plot(peaks) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 " + peaks.length*2 + " 2000");
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(ns, "path");
  path.setAttribute("d",peaks.map((n,i) => "M"+(i*2+1)+" "+(1000-n)+"v"+(2*n)).join(""));
  svg.append(path);
  return svg;
}
let group = [], current, blindOrder;
function players(order=sides, reveal=false) {
  document.querySelectorAll("audio").forEach(a => a.pause());
  $("players").replaceChildren();
  const clips = current?.clips || {};
  const matched = isPair(clips);
  $("blind").disabled = !matched;
  $("blind").textContent = blindOrder ? "揭晓后端" : "A/B 盲听";
  $("filters").hidden = $("evidence").hidden = Boolean(blindOrder);
  $("hint").textContent = blindOrder ? "已随机分配 A 和 B。播放另一段时，当前播放会暂停。" :
    !matched ? "盲听需要两个后端同一轮的可用 WAV。" :
    "两段来自同一轮。播放另一段时，当前播放会暂停。";
  if (!current) return;
  order.forEach((side, index) => {
    const clip = clips[side], letter = index ? "B" : "A";
    const title = blindOrder ? letter : (reveal ? letter + " · " : "") + labels[side];
    const panel = node("article",""), bar = node("div","","bar");
    bar.append(node("h3",title));
    panel.append(bar);
    $("players").append(panel);
    if (!clip) {
      panel.append(node("p","本组缺少可播放的样音。","note"));
      return;
    }
    if (!blindOrder) bar.append(node("small",phase(clip.iteration)+" · "+fmt(clip.seconds)+" s · "+
      clip.rate+" Hz · 峰值 "+fmt(clip.peak)));
    const audio = document.createElement("audio");
    audio.controls = true;
    audio.preload = "metadata";
    audio.setAttribute("aria-label","播放 "+title);
    audio.onplay = () => document.querySelectorAll("audio").forEach(a => {
      if (a !== audio) a.pause();
    });
    audio.onerror = () => panel.append(node("p","当前浏览器无法解码此 WAV。","warn"));
    audio.src = clip.src;
    if (!blindOrder) panel.append(plot(clip.waveform));
    panel.append(audio);
  });
}
$("blind").onclick = () => {
  if (blindOrder) {
    const order = blindOrder;
    blindOrder = null;
    players(order, true);
  } else {
    blindOrder = crypto.getRandomValues(new Uint8Array(1))[0] % 2 ? sides.slice().reverse() : sides;
    players(blindOrder);
  }
};
function compare() {
  const box = $("compare"), base = group[$("base").value];
  box.replaceChildren();
  if (!base || base === current) {
    box.append(node("p","缺少同模型、同句长的另一阶段。","note"));
    return;
  }
  let comparable = true;
  if (!base.timing_ok || !current.timing_ok || base.uuid !== current.uuid || base.pci !== current.pci) {
    box.append(node("p","设备身份不同或计时证据不完整，未计算变化率。","warn"));
    comparable = false;
  } else if (current.model === "voxcpm" && (!base.evidence.reference || !current.evidence.reference ||
      JSON.stringify(base.evidence.reference) !== JSON.stringify(current.evidence.reference))) {
    box.append(node("p","固定参考条件缺失或不同，未计算变化率。","warn"));
    comparable = false;
  }
  const rows = [];
  for (const side of sides) {
    const before = base.sides[side].stats, after = current.sides[side].stats;
    for (const k of [0,1,2,3]) {
      const a = before[keys[k]].median, b = after[keys[k]].median;
      const diff = comparable && a > 0 ? ((b/a - 1)*100).toFixed(2)+"%" : "—";
      rows.push([labels[side],columns[k],fmt(a),fmt(b),diff]);
    }
  }
  table(box,["后端","指标","基线","当前","相对变化"],rows);
  if (comparable) box.append(node("p","按中位数计算（当前 − 基线）/ 基线。注意音频长度变化，需排除提前截断及配置差异。","note"));
}
function timing() {
  const hot = [], cold = [], rounds = $("rounds");
  rounds.replaceChildren();
  for (const side of sides) {
    const {stats, source, count, rounds:rows} = current.sides[side];
    hot.push([labels[side],source,rows.length ? count : "—",...keys.map(k =>
      fmt(stats[k].median)+" / "+fmt(stats[k].p95))]);
    const first = current.sides[side].cold;
    cold.push([labels[side],fmt(first?.load_ms),...keys.slice(0,4).map(k => fmt(first?.[k]))]);
    rounds.append(node("p",labels[side]));
    const work = current.model === "qwen" ? {frames_generated:"帧",frames_per_second:"帧/s"} :
      current.model === "voxcpm" ? {patches:"声学块",patches_per_second:"块/s"} :
      {output_tokens:"目标 token",output_tokens_per_second:"目标 token/s"};
    const transfer = {upload_bytes:"上传 (B)",download_bytes:"下载 (B)"};
    const counters = side === "vulkan"
      ? {...work,vk_dispatch:"调度",vk_submit:"提交",vk_host_wait:"主机等待",...transfer,
         host_fallbacks:"已记录 CPU 回退",context_peak_allocated_bytes:"上下文分配峰值 (B)"}
      : {...work,hip_dispatch:"HIP 调度",rocblas:"rocBLAS",explicit_sync:"显式同步",...transfer,
         upload_calls:"上传调用",download_calls:"下载调用",live_buffer_bytes:"存活缓冲区 (B)",
         peak_buffer_bytes:"缓冲区峰值 (B)",free_failures:"释放失败"};
    const metrics = {...Object.fromEntries(keys.map((k,i) => [k,columns[i]])), ...counters};
    const extra = Object.keys(metrics).filter(k => stats[k]?.stdev != null || (k in counters && stats[k]?.median != null));
    if (extra.length) table(rounds,["热运行指标","中位数","P95","最小值","最大值","标准差"],
      extra.map(k => [metrics[k],...["median","p95","min","max","stdev"].map(stat => fmt(stats[k][stat]))]));
    if (!rows.length) {
      rounds.append(node("small","无逐轮记录"));
      continue;
    }
    table(rounds,["轮次","状态","加载 (ms)",...columns,"结束原因",...Object.values(counters)],
      rows.map(r => [r.iteration == null ? "—" : phase(r.iteration), r.error || "流结束",
        fmt(r.load_ms),...keys.slice(0,4).map(k => fmt(r[k])),fmt(r.rtf > 0 ? 1/r.rtf : null),
        !r.eos || r.eos === "not_exposed" ? "未暴露" : r.eos,...Object.keys(counters).map(k => fmt(r[k]))]));
  }
  $("hot").replaceChildren();
  $("cold").replaceChildren();
  const telemetry = $("telemetry");
  telemetry.replaceChildren();
  const observed = Object.entries(current.telemetry);
  if (observed.length) {
    const names = {cpu:"CPU (%)",gpu:"GPU (%)",mb:"本地显存驻留 (MiB)",temp:"GPU 温度 (°C)",hot:"热点 (°C)"};
    telemetry.append(node("h3","整组硬件采样"),node("p","包括加载、预热和两端交替运行。整机与整卡的采样值不能归给某个进程，瞬时峰值可能漏采。","note"));
    table(telemetry,["指标","中位数","采样峰值","样本数"],observed.map(([k,v]) =>
      [names[k],fmt(v.median),fmt(v.peak),v.samples]));
  }
  table($("hot"),["后端","来源","有效热轮",...columns],hot);
  table($("cold"),["后端","加载 (ms)",...columns.slice(0,4)],cold);
}
function render() {
  current = group[$("stage").value];
  blindOrder = null;
  players();
  $("sentence").textContent = texts[$("length").value] || "未记录测试文本";
  $("measures").hidden = !current;
  $("identity").textContent = "";
  $("metadata").hidden = true;
  const status = $("status");
  status.replaceChildren();
  if (!current) {
    status.append(node("p",runs.length ? "该模型和句长暂无结果，待验证。" :
      "未发现基准结果。请检查输入目录或查看下方环境说明。","warn"));
    return;
  }
  const {issues, path, pci, uuid, seed, order, timing_ok} = current;
  $("hotblock").hidden=current.diagnostic;
  $("details").open=current.diagnostic;
  $("coldtitle").textContent=current.diagnostic ? "首次合成 · 仅供诊断" : "模型加载与冷启动";
  status.append(node("strong", (current.diagnostic ? "功能样音" : timing_ok ? "汇总与逐轮计时一致" : "计时证据不完整") +
    " · " + path, timing_ok ? "" : "warn"));
  const work = current.work;
  const n = work.iterations?.length || 0;
  if (timing_ok && work.status === "matched" && n >= 5 && work.hot) {
    status.append(node("p","自然结束且工作量相同的配对共 "+n+" 轮，RTF 中位数为 Vulkan "+
      fmt(work.hot.vulkan?.rtf?.median)+"，ROCm "+fmt(work.hot.rocm?.rtf?.median)+"。"));
  } else if (!current.diagnostic) {
    status.append(node("p",work.status === "unavailable" ?
      "目标 token 数不能证明解码工作量相同，等工作量待验证。" :
      "等工作量配对证据不足，未单独计分。","note"));
  }
  const list = node("ul","","warn");
  for (const item of issues) list.append(node("li",item));
  if (issues.length) status.append(list);
  $("identity").textContent = (conditions[current.model] || "模型配置未知") + " · PCI "+(pci||"—")+" · UUID "+(uuid||"—")+
    " · 种子 "+fmt(seed)+" · 顺序 "+(order||"—");
  if (Object.keys(current.evidence).length) {
    $("metadata").hidden = false;
    $("metadata").textContent = "设备匹配与参考条件（汇总原始字段）\n" +
      JSON.stringify(current.evidence,null,2);
  }
  timing();
  options("base",choices().filter(([i]) => group[i] !== current),$("base").value);
  compare();
}
function choices() {
  return group.map((r,i) => [i,group.some(other => other !== r && other.stage === r.stage)
    ? r.path : r.stage]);
}
function selectGroup(target) {
  const model = $("model").value, length = $("length").value;
  group = runs.filter(r => r.model === model && r.text === length);
  const index = target ? group.indexOf(target) : group.findIndex(r => r.stage === current?.stage);
  options("stage",choices(),String(index));
  render();
}
$("environment").textContent = environment || "未提供环境说明。";
const start = runs.find(r => r.timing_ok) || runs[0];
const names = Object.entries(models), lengths = [["short","短句"],["long","长句"]];
if (runs.some(r => r.model === "unknown")) names.push(["unknown","未知模型"]);
if (runs.some(r => r.text === "unknown")) lengths.push(["unknown","未知句长"]);
options("model",names,start?.model);
options("length",lengths,start?.text);
$("model").onchange = $("length").onchange = () => selectGroup();
$("stage").onchange = render;
$("base").onchange = compare;
indexRuns();
selectGroup(start);
</script>
</html>
"""


def render_report(root, environment="", iteration=None):
    conditions = {key: f"脚本配置 {model} · {voice}" for key, (model, voice) in MODELS.items()}
    data = dict(runs=collect(root, iteration), models=NAMES, texts=TEXT, conditions=conditions,
                labels=LABELS, environment=environment)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__DATA__", payload.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--root", required=True, type=Path, help="递归检索的结果根目录")
    parser.add_argument("--out", required=True, type=Path, help="单文件 HTML 输出路径")
    parser.add_argument("--env", "--environment", type=Path, help="UTF-8 环境与验证说明")
    parser.add_argument("--iteration", type=int, help="仅试听指定轮次，默认优先选择共同的正式轮次")
    args = parser.parse_args()
    if args.iteration is not None and args.iteration < 0:
        parser.error("轮次必须为非负数")
    if args.out.suffix.lower() not in (".html", ".htm") or (
        args.env and args.env.resolve() == args.out.resolve()
    ):
        parser.error("请指定独立的 HTML 输出文件")
    try:
        env = args.env.read_text("utf-8-sig") if args.env else ""
        html = render_report(args.root, env, args.iteration)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(html, "utf-8")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
