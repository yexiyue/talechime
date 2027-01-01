"""Compare paired natural synthesis. Never compare timings from different adapters."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from radeon_pair import MODELS, ORDER, TEXT, WARMUPS, TRANSCRIPT, WAV, validate_sample


def read_side(directory, name, report):
    model = report["model"]
    with (directory / f"{name}.jsonl").open(encoding="utf8") as stream:
        header = json.loads(stream.readline())
        rows = [json.loads(line) for line in stream]
    if header["loaded_backend"] != model or header["loaded_model"] != MODELS[model][0]:
        raise ValueError("wrong model")
    if len(rows) != 1 + WARMUPS + ORDER.count("A"):
        raise ValueError("incomplete ABBA run")
    if name == "vulkan" and header.get("accepted_vulkan_plan") != report.get("vulkan_plan"):
        raise ValueError("Vulkan plan differs from pair summary")
    cold = report.get("cold", {}).get(name)
    if cold and any(cold.get(key) != rows[0].get(key) for key in
                    ("generate_ms", "first_pcm_ms", "audio_seconds", "load_ms")):
        raise ValueError("cold sample differs from pair summary")
    reason = "pipeline_completed" if model == "omnivoice" else "eos"
    for i, row in enumerate(rows):
        validate_sample(row, name, i, model)
        if row.get("completion_reason") != reason or row.get("segments") != 1:
            raise ValueError("expected natural completion in a single segment")
    hot = rows[1 + WARMUPS:]
    if name == "rocm" and report.get("gemm_mode") in ("hip", "rocblas"):
        if any(bool(row["rocm"]["rocblas"]) != (report["gemm_mode"] == "rocblas") for row in hot):
            raise ValueError("GEMM counters differ from pair summary")
    return dict(load_ms=rows[0]["load_ms"], cold_ms=rows[0]["generate_ms"],
                first_ms=median(r["first_pcm_ms"] for r in hot),
                total_ms=median(r["generate_ms"] for r in hot),
                audio_s=median(r["audio_seconds"] for r in hot),
                rtf=median(r["rtf"] for r in hot),
                p95_rtf=sorted(r["rtf"] for r in hot)[math.ceil(len(hot) * .95) - 1],
                speed=median(1 / r["rtf"] for r in hot))


def compare_pair(directory, chip, native):
    """The caller verifies adapter selection. The two logs must belong to one ABBA job."""
    report = json.loads((directory / "summary.json").read_text(encoding="utf8"))
    model, text = report["model"], report["text"]
    if (not chip or native not in ("rocm", "metal", "cuda") or model not in MODELS
            or text not in TEXT or report["order"] != ORDER
            or report["warmups"] != WARMUPS or report["seed"] != 42
            or report.get("native", native) != native or report.get("chip", chip) != chip):
        raise ValueError("unexpected pair metadata")
    if model == "voxcpm":
        ref = report["reference"]
        if (ref["wav_sha256"] != WAV or ref["transcript_sha256"] != TRANSCRIPT
                or ref["frames"] != 60 or ref["precision"] != "f16"
                or ref["continuation_source"] != "fresh_cache_transcript"):
            raise ValueError("missing fixed continuation evidence")
    a = read_side(directory, native, report)
    b = read_side(directory, "vulkan", report)
    ratio = b["speed"] / a["speed"]
    return dict(chip=chip, model=model, text=text, native=native,
                **{"native_" + k: v for k, v in a.items()},
                **{"vulkan_" + k: v for k, v in b.items()},
                speed_ratio=ratio, target_met=ratio >= .90)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", nargs=3, action="append", required=True,
                        metavar=("CHIP", "NATIVE", "PAIR_DIR"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [compare_pair(Path(folder), chip, name) for chip, name, folder in args.pair]
    with args.out.open("w", encoding="utf8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
