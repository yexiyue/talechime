"""Collect source license/provenance notices for CLI and GPU archives."""
from pathlib import Path
import json
import shutil
import subprocess
import tomllib
import argparse
import zipfile

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--gpu', action='store_true')
gpu = parser.parse_args().gpu
output = root / 'target' / ('gpu-licenses' if gpu else 'third-party-licenses')
# Rebuild this generated directory so removed dependencies are not shipped.
shutil.rmtree(output, ignore_errors=True)


def collect(directory, destination):
    for path in directory.rglob('*'):
        if path.is_file() and (path.name.upper().startswith(('LICENSE', 'COPYING', 'NOTICE'))
                              or path.name.upper().endswith('-LICENSE') or path.name == 'SOURCE.md'):
            target = destination / path.relative_to(directory)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)


collect(root / 'crates', output / 'crates')
collect(root / 'docs' / 'legal' / 'candle', output / 'dependencies' / 'candle-fork')
collect(root / 'third-party', output / 'third-party')
if gpu:
    features = ['--no-default-features', '--features', 'talechime-gpu/cuda,talechime-gpu/cudnn']
else:
    cli = tomllib.loads((root / 'dist-workspace.toml').read_text())['dist']['features']
    features = ['--features', ','.join('talechime/' + feature for feature in cli)]
host = next(line.removeprefix('host: ') for line in subprocess.check_output(
    ['rustc', '-vV'], text=True).splitlines() if line.startswith('host: '))
metadata = json.loads(subprocess.check_output([
    'cargo', 'metadata', '--locked', '--format-version', '1', '--filter-platform', host,
    *features], cwd=root))
records = []
for package in metadata['packages']:
    if package['source'] is None:
        continue
    collect(Path(package['manifest_path']).parent,
            output / 'dependencies' / (package['name'] + '-' + package['version']))
    records.append({key: package[key] for key in ['name', 'version', 'license', 'repository', 'source']})
output.mkdir(parents=True, exist_ok=True)
(output / 'dependencies.json').write_text(json.dumps(records, indent=2), encoding='utf-8')

if gpu:
    shutil.copy2(root / 'LICENSE', output / 'LICENSE')
    shutil.copy2(root / 'SOURCE.md', output / 'SOURCE.md')
    # Cargo sources can predate ZIP's 1980 epoch. Use stable member timestamps.
    with zipfile.ZipFile(output.with_suffix('.zip'), 'w') as archive:
        for path in sorted(output.rglob('*')):
            if path.is_file():
                name = path.relative_to(output).as_posix()
                archive.writestr(zipfile.ZipInfo(name), path.read_bytes(), zipfile.ZIP_DEFLATED)
