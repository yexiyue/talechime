"""Publish changed libraries while preserving verified, unchanged versions."""
import io
import json
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.error
import urllib.request


ROOT = Path(os.environ.get("TALECHIME_RELEASE_SOURCE", Path(__file__).resolve().parents[2])).resolve()
PACKAGES = (
    "talechime-text",
    "talechime-ort",
    "talechime-protocol",
    # Cargo resolves dev-dependencies when packaging too (VoxCPM uses core).
    "talechime-core",
    "moss-tts",
    "qwen3-tts",
    "qwen3-asr",
    "voxcpm",
    "omnivoice",
    "cosyvoice3",
    "indextts",
    "kokoro",
    "talechime-backends",
    "talechime",
)


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "talechime-library-release"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def verify_published_source(directory, commit, archive, name, version, root=ROOT, *, prefix="crates/"):
    """Accept the same commit or an unchanged package from a verified ancestor."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        info = package.extractfile(f"{name}-{version}/.cargo_vcs_info.json")
        if info is None:
            raise RuntimeError(f"{name}@{version} has no source identity")
        identity = json.load(info)
    published_commit = identity.get("git", {}).get("sha1", "")
    package_path = f"{prefix}{directory}"
    if (
        not re.fullmatch(r"[0-9a-f]{40}", published_commit)
        or identity.get("git", {}).get("dirty", False)
        or identity.get("path_in_vcs") != package_path
    ):
        raise RuntimeError(f"{name}@{version} has an invalid source identity")
    if published_commit == commit:
        return "this commit"
    # Full checkout history must prove the source belongs to this release lineage.
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", published_commit, commit],
        cwd=root, capture_output=True,
    )
    if ancestor.returncode != 0:
        raise RuntimeError(f"{name}@{version} source commit is not a verified ancestor")
    changed = subprocess.run(
        ["git", "diff", "--quiet", published_commit, commit, "--", package_path, "Cargo.toml"],
        cwd=root, capture_output=True,
    )
    if changed.returncode != 0:
        raise RuntimeError(f"{name}@{version} source changed; increment the package version")
    return f"unchanged ancestor {published_commit}"


def publish(root, directories, prefix="crates/"):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    for directory in directories:
        manifest = tomllib.loads((root / prefix / directory / "Cargo.toml").read_text())
        name, version = manifest["package"]["name"], manifest["package"]["version"]
        try:
            published = json.loads(get(f"https://crates.io/api/v1/crates/{name}/{version}"))
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        else:
            if published["version"]["yanked"]:
                raise RuntimeError(f"{name}@{version} is yanked")
            archive = get(f"https://static.crates.io/crates/{name}/{name}-{version}.crate")
            source = verify_published_source(directory, commit, archive, name, version, root, prefix=prefix)
            print(f"Already published from {source}: {name}@{version}", flush=True)
            continue
        print(f"Publishing {name}@{version}", flush=True)
        # Cargo verifies the packaged source and waits for registry availability.
        # An uncertain upload stops this run; rerun verifies the original version.
        subprocess.run(["cargo", "publish", "--locked", "-p", name], cwd=root, check=True)


def main():
    hub = tomllib.loads((ROOT / "Cargo.toml").read_text())["workspace"].get("dependencies", {}).get("hf-hub", {})
    if hub.get("package") == "talechime-hf-hub":
        # Cargo drops git sources on publication. Verify the exact fork before
        # uploading any consumers, including when resuming a partial release.
        url = "https://github.com/yexiyue/hf-hub"
        if hub["git"] != url or not re.fullmatch(r"[0-9a-f]{40}", hub["rev"]):
            raise ValueError("Expected pinned TaleChime Hub fork")
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "fetch", "--depth=1", url, hub["rev"]], cwd=root, check=True)
            subprocess.run(["git", "checkout", "--detach", hub["rev"]], cwd=root, check=True)
            package = tomllib.loads((root / "hf-hub/Cargo.toml").read_text())["package"]
            if package["name"] != hub["package"] or "=" + package["version"] != hub["version"]:
                raise ValueError("Hub fork identity mismatch")
            publish(root, ["hf-hub"], prefix="")
    publish(ROOT, PACKAGES)


if __name__ == "__main__":
    main()
