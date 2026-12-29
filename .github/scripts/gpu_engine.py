"""Build a single architecture of the standalone engine, without a desktop checkout."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
ISOLATED = ROOT / "crates/talechime/src/isolated"


def command(*args, capture=False, env=None):
    return subprocess.run(args, cwd=ROOT, check=True, capture_output=capture, text=True, env=env).stdout


def cuda_targets():
    targets = json.loads((ISOLATED / "targets.json").read_text())
    return sorted(set(targets.values()), key=int)


def cuda_libraries():
    cuda = Path(os.environ["CUDA_PATH"])
    # Match the NVRTC loader name and skip the alternate DLL shipped by CUDA 13.
    patterns = ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll",
                "curand64_*.dll", "nvrtc64_*_0.dll", "nvrtc-builtins64_*.dll")
    libraries = []
    root = cuda / "bin"
    # CUDA 13 Windows installations may place these runtime libraries in bin/x64.
    for pattern in patterns:
        matches = sorted(root.rglob(pattern))
        if len(matches) != 1 or not matches[0].is_file():
            raise SystemExit(f"Expected exactly one CUDA redistributable matching {pattern}: {matches}")
        libraries.append(matches[0])
    return libraries


def check_ptx(worker, target):
    if not re.search(rb"\.target\s+sm_" + target.encode() + rb"[af]?\b", worker.read_bytes()):
        raise SystemExit(f"Missing embedded PTX for sm_{target}")


def validate_windows_imports(path, provided=(), *, cudnn=False):
    imports = command("dumpbin", "/DEPENDENTS", str(path), capture=True)
    dependencies = {name.lower() for name in re.findall(r"^\s+([\w.-]+\.dll)\s*$", imports, re.M | re.I)}
    if cudnn and "cudnn64_9.dll" not in dependencies:
        raise SystemExit(f"Missing cuDNN import in {path.name}")
    for library in sorted(dependencies):
        if library.startswith("cudnn"):
            if cudnn and library == "cudnn64_9.dll":
                continue
            raise SystemExit(f"Unexpected cuDNN import {library} in {path.name}")
        if library.startswith(("cuda", "nvcuda", "cublas", "curand", "nvrtc", "nvjitlink")):
            if library not in provided:
                raise SystemExit(f"Unexpected CUDA import {library} in {path.name}")


def build(target, arch, output):
    windows = target == "windows-x86_64"
    if target not in ("linux-x86_64", "windows-x86_64") or arch not in cuda_targets():
        raise ValueError("Unknown GPU build target")
    if windows != (sys.platform == "win32"):
        raise ValueError("GPU builds require a native runner")
    suffix = ".exe" if windows else ""
    if windows:
        libraries = cuda_libraries()
        provided = {path.name.lower() for path in libraries} | {"nvcuda.dll"}
        for library in libraries:
            validate_windows_imports(library, provided)
    command(sys.executable, ".github/scripts/prepare-notices.py", "--gpu")
    licenses = ROOT / "target/gpu-licenses.zip"
    version = re.search(r"pub const VERSION: u16 = (\d+);", (ISOLATED / "protocol.rs").read_text())
    metadata = {
        "target": target, "arch": arch, "protocol": int(version[1]),
        "commit": command("git", "rev-parse", "HEAD", capture=True).strip(),
        "run": os.environ["GITHUB_RUN_ID"],
        "nvcc": command("nvcc", "--version", capture=True).strip(),
        "sha256": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    binary = ROOT / "target/release" / ("talechime-gpu" + suffix)
    with zipfile.ZipFile(output / f"talechime-{target}-sm{arch}.zip", "x", zipfile.ZIP_DEFLATED, compresslevel=3) as package:
        package.write(licenses, "licenses.zip", compress_type=zipfile.ZIP_STORED)
        for kind in ("cuda", "cudnn"):
            command("cargo", "build", "--locked", "--release", "-p", "talechime-gpu",
                    "--no-default-features", "--features", kind,
                    env=os.environ | {"CUDA_COMPUTE_CAP": arch})
            check_ptx(binary, arch)
            if windows:
                validate_windows_imports(binary, provided, cudnn=kind == "cudnn")
            else:
                deps = command("readelf", "-d", str(binary), capture=True)
                if not re.search(r"NEEDED.*(libcuda|libcublas|libcurand)", deps):
                    raise ValueError("GPU backend not linked")
                if ("libcudnn.so.9" in deps) != (kind == "cudnn"):
                    raise ValueError("Unexpected cuDNN linkage")
            name = f"talechime-{kind}-{arch}{suffix}"
            with binary.open("rb") as stream:
                metadata["sha256"][name] = hashlib.file_digest(stream, "sha256").hexdigest()
            package.write(binary, name)
        package.writestr("component.json", json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], ROOT / "gpu")
