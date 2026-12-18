"""Assemble a source-only Linux tarball from an explicit list of runtime files."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'mi1602-viewer'
FILES = [
    'scripts/run_dashboard.py', 'scripts/mi1602.service',
    *[f'src/thermal_kit/{name}.py' for name in (
        '__init__', 'server', 'protocol', 'recorder', 'oss_client', 'oss_stream', 'radar_client', 'stream_client',
        'analytics/__init__', 'analytics/bed_calibrator', 'analytics/behavior', 'analytics/compliance', 'analytics/config',
        'analytics/detector', 'analytics/evaluation', 'analytics/fusion', 'analytics/install_check',
        'analytics/ml_action', 'analytics/ml_detector', 'analytics/ml_features', 'analytics/ml_runtime',
        'analytics/person_matte', 'analytics/pipeline', 'analytics/simulator', 'analytics/tracker',
    )],
    'src/thermal_kit/analytics/models/thermal_scene_v1.onnx',
    'src/thermal_kit/analytics/models/thermal_action_v1.onnx',
    'src/thermal_kit/analytics/models/model_manifest.json',
    *[f'src/thermal_kit/web/{name}' for name in (
        'index.html', 'app.js', 'styles.css', 'person_only.html', 'watch.html', 'watch.js',
    )],
]


def build(out_dir: Path | None = None):
    dist = Path(out_dir) if out_dir is not None else (ROOT / 'dist')
    dist.mkdir(parents=True, exist_ok=True)
    archive = dist / f'{NAME}-linux.tar.gz'
    files = {name: (ROOT / name).read_bytes() for name in FILES}
    # The running dashboard and viewer need these four project runtime dependencies.
    lines = (ROOT / 'requirements.txt').read_text(encoding='utf-8').splitlines()
    deps = [line for line in lines if line.startswith(('aiohttp>=', 'numpy>=', 'pillow>=', 'onnxruntime>='))]
    if len(deps) != 4:
        raise ValueError('Check dashboard runtime dependencies')
    files['requirements.txt'] = ('\n'.join(deps) + '\n').encode()
    with tarfile.open(archive, 'w:gz') as bundle:
        for name, data in files.items():
            if not name.endswith('.onnx'):
                data = data.replace(b'\r\n', b'\n')
            entry = tarfile.TarInfo(f'{NAME}/{name}')
            entry.size = len(data)
            bundle.addfile(entry, BytesIO(data))
    checksum = sha256(archive.read_bytes()).hexdigest()
    (dist / (archive.name + '.sha256')).write_text(f'{checksum}  {archive.name}\n', encoding='ascii', newline='\n')
    print(archive, len(files), 'files', checksum)
    return archive


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Assemble Linux deployment tarball.')
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()
    build(out_dir=args.out_dir)
