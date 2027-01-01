"""Windows resident synthesis comparison. No downloads. Preserve model-specific completion reasons."""
import argparse
import hashlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import tempfile
import threading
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


ORDER = "ABBA" * 3
WARMUPS = 2
VK_COUNTERS = ("vk_dispatch", "vk_submit", "vk_host_wait")
ROCM_COUNTERS = ("hip_dispatch", "rocblas", "explicit_sync", "upload_bytes", "download_bytes")


def check_wav(data):
    # Python 3.10 wave does not handle IEEE float or WAVE_FORMAT_EXTENSIBLE.
    if (data[:4] != b"RIFF" or data[8:12] != b"WAVE"
            or int.from_bytes(data[4:8], "little") + 8 != len(data)):
        raise ValueError("invalid reference WAV")
    offset = 12
    fmt = size = None
    while offset + 8 <= len(data):
        tag, length = struct.unpack_from("<4sI", data, offset)
        offset += 8
        if offset + length > len(data):
            raise ValueError("truncated reference WAV")
        if tag == b"fmt " and length >= 16:
            fmt = struct.unpack_from("<HHIIHH", data, offset)
        if tag == b"data":
            size = length
        offset += length + (length & 1)
    if fmt is None or size is None:
        raise ValueError("missing reference WAV format or audio")
    _, channels, rate, _, align, bits = fmt
    if (channels != 1 or rate != 24000 or not align or align * 8 != bits
            or size != 228480 * align):
        raise ValueError("expected mono 24 kHz, 9.52 s reference WAV")


def check_reference(root, destination=None):
    paths = list((root / "voxcpm" / "models" / "2b-q8_0").glob(
        "*/voices/voxcpm/2b-q8_0/*/voice_fixed/reference.wav"))
    if len(paths) != 1 or not paths[0].with_name("voice.json").is_file():
        raise ValueError("missing or ambiguous custom:fixed WAV")
    path = paths[0]
    audio = path.read_bytes()
    if hashlib.sha256(audio).hexdigest() != WAV:
        raise ValueError("incorrect custom:fixed WAV")
    check_wav(audio)
    metadata = path.with_name("voice.json").read_bytes()
    record = json.loads(metadata)
    revision = path.parents[1].name
    model_root = root / "voxcpm" / "models" / "2b-q8_0" / revision
    if (not isinstance(record, dict) or record.get("id") != "custom:fixed"
            or record.get("model") != "2b-q8_0"
            or record.get("backend") != "voxcpm" or record.get("revision") != revision
            or not path.is_relative_to(model_root) or not isinstance(record.get("transcript"), str)
            or hashlib.sha256(record["transcript"].encode()).hexdigest() != TRANSCRIPT):
        raise ValueError("incorrect custom:fixed record or continuation transcript")
    if destination is not None:
        # Cache::reference stores derived features beside the WAV, outside CANDLE_CACHE_DIR.
        directory = destination / path.parent.relative_to(root)
        directory.mkdir(parents=True)
        (directory / "reference.wav").write_bytes(audio)
        (directory / "voice.json").write_bytes(metadata)
        return directory


def check_cache(directory, backend):
    path = directory / "candle-reference-v1.json"
    if not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError("missing or oversized fresh VoxCPM reference cache")
    saved = json.loads(path.read_bytes())
    identity = saved.get("identity", {})
    transcript = identity.get("transcript")
    runtime, sep, _ = identity.get("implementation", "").partition(f"-{backend.capitalize()} {{")
    if (not sep or not runtime.startswith("voxcpm-candle-")
            or identity.get("model") != "2b-q8_0" or identity.get("precision") != "f16"
            or identity.get("revision") != directory.parent.name
            or not re.fullmatch("[0-9a-f]{64}", identity.get("weights", ""))
            or identity.get("wav") != WAV or not isinstance(transcript, str)
            or hashlib.sha256(transcript.encode()).hexdigest() != TRANSCRIPT):
        raise ValueError("wrong VoxCPM cache identity or missing continuation")
    # 9.52 s resampled at 16 kHz, left-padded to 60 patches of 2560 samples.
    features = saved.get("features")
    if (saved.get("frames") != 60 or not isinstance(features, list) or len(features) != 60 * 4 * 64
            or not all(type(v) in (int, float) and math.isfinite(v) for v in features)):
        raise ValueError("invalid VoxCPM reference features")
    return dict(runtime=runtime, revision=identity["revision"], manifest_sha256=identity["weights"],
                precision=identity["precision"], frames=60, wav_sha256=WAV,
                transcript_sha256=TRANSCRIPT, continuation_source="fresh_cache_transcript")


def windows_displays():
    """Query only connected PCI Display instances, without WMI or localized labels."""
    if os.name != "nt":
        raise ValueError("missing Vulkan PCI data requires Windows PnP Display evidence")
    import winreg

    raw = subprocess.check_output(
        ["pnputil.exe", "/enum-devices", "/connected", "/class", "Display", "/bus", "PCI"],
        timeout=45)
    # Instance IDs are ASCII, including in localized or UTF-16LE output.
    text = raw.replace(b"\0", b"").decode("ascii", errors="replace")
    records = []
    for instance in re.findall(r"PCI\\VEN_1002&[A-Z0-9_&]+\\[A-Z0-9_&]+", text, re.I):
        path = "SYSTEM\\CurrentControlSet\\Enum\\" + instance
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            row = dict(InstanceId=instance, Class="Display")
            for field in ("BusNumber", "Address", "LocationInformation"):
                try:
                    row[field] = winreg.QueryValueEx(key, field)[0]
                except FileNotFoundError:
                    pass
            records.append(row)
    return records


def pnp_location(row):
    bus, address = row.get("BusNumber"), row.get("Address")
    # pci.sys stores locale-independent decimal substitutions after its template.
    location = row.get("LocationInformation") or ""
    match = re.search(r";\s*\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*$", location)
    if not match:
        match = re.fullmatch(r"PCI bus (\d+), device (\d+), function (\d+)", location, re.I)
    if match:
        number, device, function = map(int, match.groups())
        if bus in (None, ""):
            bus = number
        if address in (None, ""):
            address = (device << 16) | function
        if (bus, address) != (number, (device << 16) | function) or device > 31 or function > 7:
            raise ValueError("conflicting PnP PCI location")
    if (type(bus) is not int or not 0 <= bus <= 255 or type(address) is not int
            or not 0 <= (address >> 16) <= 31 or (address & 0xffff) > 7):
        raise ValueError("incomplete or invalid PnP PCI location")
    return bus, address >> 16, address & 0xffff


def check_pnp(records, bdf, device_id):
    displays = []
    for row in records:
        if row.get("Class", "").lower() != "display":
            continue
        match = re.match(r"PCI\\VEN_1002&DEV_([0-9a-f]{4})(?:&|\\|$)", row["InstanceId"], re.I)
        if match:
            displays.append((pnp_location(row), int(match[1], 16)))
    # An identical second card (even at a different address) would make the
    # Vulkan UUID ambiguous when a driver hides one of the adapters.
    candidates = [(location, did) for location, did in displays
                  if location == bdf or did == device_id]
    if candidates != [(bdf, device_id)]:
        raise ValueError("no unique PnP Display matching HIP PCI and Vulkan AMD device ID")


def match_adapter(hip, vulkan, ordinal, pnp=None, *, evidence=None):
    """Prefer Vulkan PCI. Never override contradictory or partial PCI evidence."""
    lines = re.findall(rf"^{ordinal} pci=(.*)$", hip, re.M)
    if len(lines) != 1 or re.findall(r" integrated=(\S+)", lines[0]) != ["false"]:
        raise ValueError("no unique discrete HIP adapter at selected ordinal")
    match = re.match(r"([0-9a-f]{4}):([0-9a-f]{2}):([01][0-9a-f])\.([0-7]) ", lines[0], re.I)
    if not match:
        raise ValueError("invalid HIP PCI address")
    address = tuple(int(part, 16) for part in match.groups())
    pci = match[0].strip().lower()
    if re.findall(r"^\d+ pci=(\S+)", hip.lower(), re.M).count(pci) != 1:
        raise ValueError("ambiguous HIP PCI address")
    keys = ("pciDomain", "pciBus", "pciDevice", "pciFunction")
    adapters, uuids = [], []
    for block in re.split(r"^GPU\d+:[ \t]*\r?$", vulkan, flags=re.M)[1:]:
        fields = {}
        for key, value in re.findall(r"^[ \t]*(\w+)[ \t]*=[ \t]*(\S*)", block, re.M):
            if key not in (*keys, "vendorID", "deviceID", "deviceType", "deviceUUID"):
                continue
            if key == "deviceUUID":
                if not re.fullmatch(r"[\da-f]{32}|[\da-f]{8}(?:-[\da-f]{4}){3}-[\da-f]{12}", value, re.I):
                    raise ValueError("malformed Vulkan UUID")
                value = value.replace("-", "").lower()
            if key in fields and fields[key] != value:
                raise ValueError(f"conflicting Vulkan {key}")
            fields[key] = value
        uuids.append(fields.get("deviceUUID"))
        if (fields.get("deviceType") == "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU"
                and int(fields.get("vendorID", "0"), 0) == 0x1002):
            adapters.append(fields)

    has_pci = any(key in gpu for gpu in adapters for key in keys)
    if has_pci:
        matches = [gpu for gpu in adapters if all(k in gpu for k in keys)
                   and tuple(int(gpu[k], 0) for k in keys) == address]
    else:
        matches = adapters
    if len(matches) != 1:
        raise ValueError("no unique AMD discrete Vulkan adapter matching HIP")
    gpu = matches[0]
    uuid = gpu.get("deviceUUID", "")
    if not uuid or not int(uuid, 16) or uuids.count(uuid) != 1:
        raise ValueError("invalid or ambiguous Vulkan UUID")
    device_id = int(gpu.get("deviceID", "0"), 0)
    if not has_pci:
        if address[0] != 0 or not 0 < device_id <= 0xffff:
            raise ValueError("PnP requires PCI domain zero and a Vulkan device ID")
        check_pnp(windows_displays() if pnp is None else pnp, address[1:], device_id)
    if evidence is not None:
        evidence.update(method="vulkan_pci" if has_pci else "windows_pnp",
                        vendor_id="1002", device_id=f"{device_id:04x}" if device_id else None)
    return pci, uuid


def check_model(process, log, backend, model):
    header = process.stdout.readline()
    log.write(header)
    log.flush()
    if not header:
        raise RuntimeError(f"{backend} failed to load, see stderr log")
    row = json.loads(header)
    if row.get("loaded_backend") != backend or row.get("loaded_model") != model:
        raise ValueError("loaded model differs from requested model")
    return row


def validate_sample(row, backend, index, model=None):
    if (str(row.get("device")).lower() != backend
            or type(row.get("iteration")) is not int or row["iteration"] != index
            or row.get("stream_end") is not True
            or (model is not None and row.get("backend") != model)):
        raise ValueError("unexpected device, model, iteration or stream end")
    for key in ("load_ms", "first_pcm_ms", "generate_ms", "audio_seconds", "rtf"):
        value = row.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
    duration = row["audio_seconds"]
    elapsed = row["generate_ms"]
    if (not duration or not elapsed or row["first_pcm_ms"] > elapsed or not row["rtf"]
            or not math.isclose(row["rtf"], elapsed / 1000 / duration)):
        raise ValueError("inconsistent probe timings")
    # Metal and CUDA expose timing, device and completion, but no HIP counters.
    if backend in ("metal", "cuda"):
        return
    counters, keys = ((row, VK_COUNTERS) if backend == "vulkan"
                      else (row.get("rocm"), ROCM_COUNTERS))
    if not isinstance(counters, dict) or any(
            type(counters.get(k)) is not int or counters[k] < 0 for k in keys):
        raise ValueError(f"invalid {backend} counters")
    if backend == "rocm" and "free_failures" in counters:
        failures = counters["free_failures"]
        if type(failures) is not int or failures != 0:
            raise ValueError("invalid ROCm buffer release result")
    if backend == "vulkan" and not counters["vk_dispatch"]:
        raise ValueError("no Vulkan activity")
    if backend == "rocm" and not (counters["hip_dispatch"] or counters["rocblas"]):
        raise ValueError("no ROCm activity")


def step(process, backend, index, log, model=None):
    if index:
        process.stdin.write("go\n")
        process.stdin.flush()
    for line in process.stdout:
        log.write(line)
        log.flush()
        row = json.loads(line)
        if "generate_ms" not in row:
            continue
        validate_sample(row, backend, index, model)
        return row
    raise RuntimeError(f"{backend} stopped before iteration {index}, see stderr log")


def run(args, output, uuid, details=None, *, native="rocm"):
    """Run resident ABBA after the caller has verified physical adapter identity."""
    if native not in ("metal", "cuda", "rocm"):
        raise ValueError("unsupported native backend")
    if details is None:
        details = {}
    cold = details["cold"] = {}
    references = {}
    model, voice = MODELS[args.model]
    sessions = []
    rows = {"vulkan": [], native: []}
    with ExitStack() as stack:
        if args.model == "voxcpm":
            for name in rows:
                root = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output)))
                references[name] = (root, check_reference(getattr(args, name)[1], root))
        for name in rows:
            exe, data = getattr(args, name)
            if references:
                data, directory = references[name]
            env = os.environ.copy()
            for k in list(env):
                if k.startswith(("NOVEL_TTS_PROBE_", "TALECHIME_PROBE_")):
                    del env[k]
            env.pop("TALECHIME_TEXT_DIAGNOSTICS", None)
            if getattr(args, name + "_home"):
                env["HOME"] = str(getattr(args, name + "_home").resolve())
            # native_probe runs iteration zero immediately, then gates each repeat.
            repeats = WARMUPS + ORDER.count("A" if name == "vulkan" else "B")
            env.update(TALECHIME_PROBE_GATE="1", TALECHIME_PROBE_REPEATS=str(repeats),
                       TALECHIME_PROBE_MODEL=model,
                       CANDLE_CACHE_DIR=str(output / (name + "-cache")),
                       TALECHIME_PROBE_PARAMS='{"language":"zh"}' if args.model == "omnivoice" else "{}")
            if uuid:
                env["CANDLE_VULKAN_DEVICE"] = "uuid:" + uuid
            if native == "rocm":
                env["TALECHIME_ROCM_DEVICE"] = str(args.ordinal)
            err = stack.enter_context((output / f"{name}.err").open("wb"))
            log = stack.enter_context((output / f"{name}.jsonl").open("w", encoding="utf8"))
            # The engine rejects relative storage paths. Keep CLI paths relative to
            # the caller until staged references have been selected.
            cmd = [exe, args.model, data.resolve(), output / f"{name}.wav",
                   name, TEXT[args.text], voice]
            p = stack.enter_context(subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=err, text=True, encoding="utf8"))
            stack.callback(lambda proc=p: proc.kill() if proc.poll() is None else None)
            watchdog = threading.Timer(3600, p.kill)
            stack.callback(watchdog.cancel)
            watchdog.start()
            header = check_model(p, log, args.model, model)
            if name == "vulkan":
                details["vulkan_plan"] = header.get("accepted_vulkan_plan")
                if getattr(args, "require_plan", None) and (
                        not isinstance(details["vulkan_plan"], str)
                        or f" plan {args.require_plan} generation " not in details["vulkan_plan"]):
                    raise ValueError("expected Vulkan plan was not loaded")
            cold[name] = step(p, name, 0, log, args.model)
            cold[name]["speed_x"] = 1 / cold[name]["rtf"]
            if references:
                reference = check_cache(directory, name)
                if details.setdefault("reference", reference) != reference:
                    raise ValueError("VoxCPM runtime or reference conditions differ")
            for i in range(1, WARMUPS + 1):
                step(p, name, i, log, args.model)
            sessions.append((name, p, log))
        for side in ORDER:
            name, p, log = sessions["AB".index(side)]
            rows[name].append(step(p, name, len(rows[name]) + WARMUPS + 1, log, args.model))
        for name, p, _ in sessions:
            if p.wait(timeout=60):
                raise RuntimeError(f"{name} failed during teardown")
    return rows


def summarize(rows, *, detailed=False):
    result = {}
    for name, samples in rows.items():
        metrics = {}
        keys = ("first_pcm_ms", "generate_ms", "audio_seconds", "rtf", "speed_x")
        if detailed:
            keys += {"vulkan": VK_COUNTERS, "rocm": ROCM_COUNTERS}.get(name, ())
        for key in keys:
            if key == "speed_x":
                values = sorted(1 / x["rtf"] for x in samples)
            elif key in ROCM_COUNTERS:
                values = sorted(x["rocm"][key] for x in samples)
            else:
                values = sorted(x[key] for x in samples)
            metrics[key] = dict(median=statistics.median(values),
                                p95=values[math.ceil(len(values) * .95) - 1])
            if detailed:
                metrics[key].update(min=values[0], max=values[-1], stdev=statistics.stdev(values))
        result[name] = metrics
    return result


def matched_work(rows, model):
    """Report naturally matched pairs separately. Never truncate or pad speech."""
    key = {"qwen": "frames_generated", "voxcpm": "patches"}.get(model)
    if not key:
        return {"status": "unavailable", "reason": "target tokens do not prove decoder work"}
    pairs = []
    for a, b in zip(rows["vulkan"], rows["rocm"], strict=True):
        if (type(a.get(key)) is int and a[key] > 0 and a[key] == b.get(key)
                and a.get("model_eos") == b.get("model_eos") == "eos"
                and a.get("segments") == b.get("segments") == 1):
            pairs.append((a, b))
    result = {"status": "matched" if len(pairs) >= 5 else "insufficient", "unit": key,
              "iterations": [a["iteration"] for a, _ in pairs]}
    if len(pairs) >= 5:
        result["hot"] = summarize({name: [p[i] for p in pairs]
                                  for i, name in enumerate(("vulkan", "rocm"))})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for backend in ("vulkan", "rocm"):
        parser.add_argument("--" + backend + "-home", type=Path,
                            help="Isolated HOME with a prepared Hugging Face cache")
        parser.add_argument("--" + backend, type=Path, nargs=2, required=True,
                            metavar=("NATIVE_PROBE", "DATA_ROOT"))
    parser.add_argument("--require-plan", help="Fail unless this accepted Vulkan plan ID was loaded")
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
    # Fail before starting any GPU process or consuming the output directory.
    # Staging rechecks the exact bytes that will be passed to the model.
    if args.model == "voxcpm":
        for root in (args.vulkan[1], args.rocm[1]):
            check_reference(root)
    probe = args.rocm[0].with_name("candle-rocm-probe.exe")
    hip = subprocess.check_output([probe, "list"], timeout=45).decode("utf8")
    vk = subprocess.check_output(["vulkaninfo"], timeout=45).decode("utf8", errors="replace")
    adapter = {}
    pci, uuid = match_adapter(hip, vk, args.ordinal, evidence=adapter)
    subprocess.run([probe, str(args.ordinal), "hip"], check=True, timeout=45)
    # The normal model process qualifies its own optional rocBLAS path.
    # Per-round rocBLAS counters distinguish same-card HIP-only results.
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(pci=pci, uuid=uuid, adapter=adapter, model=args.model, text=args.text, seed=42,
                  order=ORDER, warmups=WARMUPS, hot_per_backend=ORDER.count("A"))
    rows = run(args, out, uuid, result)
    mode = os.environ.get("CANDLE_ROCM_GEMM", "auto")
    result["gemm_mode"] = mode
    if mode in ("hip", "rocblas") and any(
            bool(r["rocm"]["rocblas"]) != (mode == "rocblas") for r in rows["rocm"]):
        raise ValueError("rocBLAS activity does not match requested GEMM mode")
    result["hot"] = summarize(rows, detailed=True)
    result["matched_work"] = matched_work(rows, args.model)
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False), "utf8")


if __name__ == "__main__":
    main()
