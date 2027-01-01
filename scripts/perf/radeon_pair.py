"""Windows natural-EOS comparison. Separate probe/data roots, no downloads."""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import threading
import subprocess
from contextlib import ExitStack
from pathlib import Path

MODELS = {
    "qwen": ("0.6b-customvoice", "vivian"),
    "voxcpm": ("2b-q8_0", "custom:fixed"),
    "omnivoice": ("0.6b", "narrator"),
}
TEXT = {
    "short": "你好，欢迎使用织声。",
    "long": "雨停了，孩子们跑出教室，去操场上看彩虹。远处的山坡上，几只白鸟正迎着晚霞慢慢飞过。",
}
WAV = "1db1fec3f637df23bb60b1eae6ef4a07a43a6f63a566fd8b17c8881a03d267d4"
TRANSCRIPT = "976ae512b964ea5df5953eeae01d219d81adb16ef63d63cb4419fa20736c1d24"


def check_reference(root):
    paths = list((root / "voxcpm" / "models" / "2b-q8_0").glob(
        "*/voices/voxcpm/2b-q8_0/*/voice_fixed/reference.wav"))
    if len(paths) != 1 or hashlib.sha256(paths[0].read_bytes()).hexdigest() != WAV:
        raise ValueError("missing, ambiguous or incorrect custom:fixed WAV")
    record = json.loads(paths[0].with_name("voice.json").read_text("utf8"))
    if (record["id"] != "custom:fixed" or record["model"] != "2b-q8_0"
            or hashlib.sha256(record["transcript"].encode()).hexdigest() != TRANSCRIPT):
        raise ValueError("incorrect custom:fixed record or continuation transcript")


def match_adapter(hip, vulkan, ordinal):
    """Fail closed without a unique discrete PCI match and a Vulkan UUID."""
    match = re.search(rf"^{ordinal} pci=([\da-fA-F:.]+) .* integrated=false ", hip, re.M)
    if not match:
        raise ValueError("no discrete HIP adapter at selected ordinal")
    pci = match[1].lower()
    matches = []
    for block in re.split(r"^GPU\d+:\s*$", vulkan, flags=re.M)[1:]:
        fields = dict(re.findall(r"^\s*(\w+)\s*=\s*(\S+)", block, re.M))
        if fields.get("deviceType") != "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU":
            continue
        if int(fields.get("vendorID", "0"), 0) != 0x1002:
            continue
        keys = ("pciDomain", "pciBus", "pciDevice", "pciFunction")
        if not all(k in fields for k in keys):
            continue
        if pci == "%04x:%02x:%02x.%x" % tuple(int(fields[k], 0) for k in keys):
            matches.append(fields.get("deviceUUID", "").replace("-", ""))
    if len(matches) != 1 or not re.fullmatch("[0-9a-fA-F]{32}", matches[0]) or not int(matches[0], 16):
        raise ValueError("no unique Vulkan UUID with matching AMD discrete PCI address")
    return pci, matches[0]


def check_model(process, log, backend, model):
    header = process.stdout.readline()
    log.write(header)
    log.flush()
    if not header:
        raise RuntimeError(f"{backend} failed to load, see stderr log")
    row = json.loads(header)
    if row.get("loaded_backend") != backend or row.get("loaded_model") != model:
        raise ValueError("loaded model differs from requested model")


def step(process, backend, index, log):
    if index:
        process.stdin.write("go\n")
        process.stdin.flush()
    for line in process.stdout:
        log.write(line)
        log.flush()
        row = json.loads(line)
        if "generate_ms" not in row:
            continue
        if (row["device"].lower() != backend or row["iteration"] != index
                or not row["stream_end"] or not math.isfinite(row["rtf"]) or row["rtf"] <= 0):
            raise ValueError("invalid sample")
        if backend == "vulkan" and not row["vk_dispatch"]:
            raise ValueError("no Vulkan activity")
        if backend == "rocm" and not (row["rocm"]["hip_dispatch"] or row["rocm"]["rocblas"]):
            raise ValueError("no ROCm activity")
        return row
    raise RuntimeError(f"{backend} stopped before iteration {index}, see stderr log")


def run(args, output, uuid):
    model, voice = MODELS[args.model]
    sessions = []
    rows = {"vulkan": [], "rocm": []}
    with ExitStack() as stack:
        for name in rows:
            exe, data = getattr(args, name)
            env = os.environ.copy()
            for k in list(env):
                if k.startswith(("NOVEL_TTS_PROBE_", "TALECHIME_PROBE_")):
                    del env[k]
            env.pop("TALECHIME_TEXT_DIAGNOSTICS", None)
            if getattr(args, name + "_home"):
                env["HOME"] = str(getattr(args, name + "_home").resolve())
            env.update(TALECHIME_PROBE_GATE="1", TALECHIME_PROBE_REPEATS="8",
                       CANDLE_VULKAN_DEVICE="uuid:" + uuid, TALECHIME_PROBE_MODEL=model,
                       TALECHIME_ROCM_DEVICE=str(args.ordinal),
                       CANDLE_CACHE_DIR=str(output / (name + "-cache")),
                       TALECHIME_PROBE_PARAMS='{"language":"zh"}' if args.model == "omnivoice" else "{}")
            err = stack.enter_context((output / f"{name}.err").open("wb"))
            log = stack.enter_context((output / f"{name}.jsonl").open("w", encoding="utf8"))
            cmd = [exe, args.model, data, output / f"{name}.wav", name, TEXT[args.text], voice]
            p = stack.enter_context(subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf8"))
            stack.callback(lambda proc=p: proc.kill() if proc.poll() is None else None)
            watchdog = threading.Timer(3600, p.kill)
            stack.callback(watchdog.cancel)
            watchdog.start()
            check_model(p, log, args.model, model)
            for i in range(3):  # cold request, then two warmups
                step(p, name, i, log)
            sessions.append((name, p, log))
        for side in [0, 1, 1, 0] * 3:
            name, p, log = sessions[side]
            rows[name].append(step(p, name, len(rows[name]) + 3, log))
        for name, p, _ in sessions:
            if p.wait(timeout=60):
                raise RuntimeError(f"{name} failed during teardown")
    return rows


def summarize(rows):
    result = {}
    for name, samples in rows.items():
        metrics = {}
        for key in ("first_pcm_ms", "generate_ms", "audio_seconds", "rtf", "speed_x"):
            values = sorted(1 / x["rtf"] if key == "speed_x" else x[key] for x in samples)
            metrics[key] = dict(median=statistics.median(values),
                                p95=values[math.ceil(len(values) * .95) - 1])
        result[name] = metrics
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for backend in ("vulkan", "rocm"):
        parser.add_argument("--" + backend + "-home", type=Path,
                            help="Isolated HOME with a prepared Hugging Face cache")
        parser.add_argument("--" + backend, type=Path, nargs=2, required=True,
                            metavar=("NATIVE_PROBE", "DATA_ROOT"))
    parser.add_argument("--ordinal", type=int, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--text", choices=TEXT, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if any(os.environ.get(key) for key in ("CANDLE_ROCM_CHECK_ONLY", "CANDLE_ROCM_TRACE")):
        parser.error("unset check-only and tracing flags before measurement")
    if bool(args.vulkan_home) != bool(args.rocm_home):
        parser.error("provide both isolated homes or neither")
    if args.vulkan_home and args.vulkan_home.resolve() == args.rocm_home.resolve():
        parser.error("use distinct homes")
    if args.vulkan[1].resolve() == args.rocm[1].resolve():
        parser.error("use isolated data roots")
    if args.model == "voxcpm":
        for root in (args.vulkan[1], args.rocm[1]):
            check_reference(root)
    probe = args.rocm[0].with_name("candle-rocm-probe.exe")
    hip = subprocess.check_output([probe, "list"], timeout=45).decode("utf8")
    vk = subprocess.check_output(["vulkaninfo"], timeout=45).decode("utf8", errors="replace")
    pci, uuid = match_adapter(hip, vk, args.ordinal)
    subprocess.run([probe, str(args.ordinal), "hip"], check=True, timeout=45)
    # The normal model process qualifies its own optional rocBLAS path.
    # Per-round rocBLAS counters distinguish same-card HIP-only results.
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(pci=pci, uuid=uuid, model=args.model, text=args.text, seed=42,
                  order="ABBA" * 3, hot=summarize(run(args, out, uuid)))
    (out / "summary.json").write_text(json.dumps(result, indent=2), "utf8")


if __name__ == "__main__":
    main()
