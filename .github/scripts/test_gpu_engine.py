import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zipfile

import gpu_engine
import setup_cuda


class GpuBuild(unittest.TestCase):
    def test_cli_has_no_gpu_executable(self):
        metadata = json.loads(subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            cwd=gpu_engine.ROOT))
        packages = {p["name"]: p for p in metadata["packages"]}
        cli = packages["talechime"]["targets"]
        self.assertEqual([t["name"] for t in cli if "bin" in t["kind"]], ["talechime"])
        engine = packages["talechime-gpu"]
        self.assertEqual(engine["publish"], [])
        self.assertFalse(engine["metadata"]["dist"]["dist"])

    def test_cuda_toolchain_selects_matching_cudnn_archive(self):
        target = "windows-x86_64"
        pins = Path(__file__).resolve().parents[1] / "gpu-build.json"
        versions = json.loads(pins.read_text())
        def download(url, destination, checksum):
            if destination.name == "manifest.json":
                manifest = {"cuda_nvcc": {target: {"relative_path": "cuda.zip", "sha256": "cuda"}}}
                destination.write_text(json.dumps(manifest))
            elif destination.name == "cudnn.json":
                self.assertEqual(url, setup_cuda.CUDNN_BASE + f"redistrib_{versions['cudnn']}.json")
                self.assertEqual(checksum, versions["cudnn_manifest_sha256"])
                packages = {"cuda13": {"relative_path": "cuda13.zip", "sha256": "cudnn13"},
                            "cuda12": {"relative_path": "cuda12.zip", "sha256": "cudnn12"}}
                destination.write_text(json.dumps({"cudnn": {target: packages}}))
            else:
                with zipfile.ZipFile(destination, "w") as archive:
                    if destination.name == "cudnn":
                        self.assertEqual((url, checksum), (setup_cuda.CUDNN_BASE + "cuda13.zip", "cudnn13"))
                        archive.writestr("archive/lib/x64/cudnn.lib", b"cudnn")
                    else:
                        archive.writestr("archive/bin/nvcc.exe", b"")
                        archive.writestr("archive/include/cuda.h", b"")
                        for name in ("cuda", "cudart", "cublas", "cublasLt", "curand", "nvrtc"):
                            archive.writestr(f"archive/lib/x64/{name}.lib", b"")
            return destination

        with TemporaryDirectory() as temp:
            env = {"RUNNER_TEMP": temp, "GITHUB_ENV": str(Path(temp)/"env"),
                   "GITHUB_PATH": str(Path(temp)/"path")}
            with (patch.dict(os.environ, env), patch.object(setup_cuda.sys, "platform", "win32"),
                  patch.object(setup_cuda, "COMPONENTS", ("cuda_nvcc",)),
                  patch.object(setup_cuda, "download", download), patch.object(subprocess, "run"),
                  patch.object(subprocess, "check_output", return_value="RuntimeLibrary=MD_DynamicRelease")):
                setup_cuda.setup(pins)
            root = Path(temp) / f"talechime-cuda-{versions['cuda']}"
            self.assertEqual((root / "lib/x64/cudnn.lib").read_bytes(), b"cudnn")

    def test_windows_cuda_imports_are_confined_to_workers(self):
        host = Path("host.exe")
        worker = Path("talechime-cuda-worker-86.exe")
        libs = {"nvcuda.dll", "cudart64_13.dll"}
        with patch.object(gpu_engine, "command", return_value="  nvcuda.dll\n  cudart64_13.dll\n"):
            gpu_engine.validate_windows_imports(worker, libs)
            with self.assertRaisesRegex(SystemExit, "Unexpected CUDA import"):
                gpu_engine.validate_windows_imports(host)
        with patch.object(gpu_engine, "command", return_value="  cudnn64_9.dll\n"):
            with self.assertRaisesRegex(SystemExit, "Unexpected cuDNN"):
                gpu_engine.validate_windows_imports(worker, libs)
            gpu_engine.validate_windows_imports(worker, libs, cudnn=True)
        with patch.object(gpu_engine, "command", return_value="  cublas64_12.dll\n"):
            with self.assertRaisesRegex(SystemExit, "Missing cuDNN"):
                gpu_engine.validate_windows_imports(worker, libs, cudnn=True)
            with self.assertRaisesRegex(SystemExit, "cublas64_12.dll"):
                gpu_engine.validate_windows_imports(worker, libs)
