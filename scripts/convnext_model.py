"""Package/install the exact S002 ConvNeXt weights. Standard library only."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from zipfile import BadZipFile, ZipFile, ZIP_STORED


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_SHA256 = 'ca262189a9e4af966bc24420ad4168b468913e93f1926963cb3d1fa5805eced7'
CHECKPOINT_BYTES = 350658165
DESTINATION = ROOT / 'outputs/E013-convnext-frozen-v1/best.pt'
BUNDLE = ROOT / 'outputs/team-share/convnext_S002.zip'
MEMBERS = {'best.pt', 'manifest.json', 'START_HERE.txt'}


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def verify(path):
    path = Path(path)
    if path.stat().st_size != CHECKPOINT_BYTES or digest(path) != CHECKPOINT_SHA256:
        raise ValueError('This is not the exact S002 checkpoint: size/checksum mismatch. Get Jason\'s original file.')


def manifest():
    return {'format_version': 1, 'model': 'ConvNeXt-Base', 'classes': 67,
            'source_run': 'E013-convnext-frozen-v1', 'submission': 'S002',
            'checkpoint': {'file': 'best.pt', 'bytes': CHECKPOINT_BYTES, 'sha256': CHECKPOINT_SHA256},
            'destination': 'outputs/E013-convnext-frozen-v1/best.pt',
            'python': '3.11', 'timm': '1.0.22', 'distribution': 'Private course team/instructor use'}


def pack(checkpoint, output):
    checkpoint, output = Path(checkpoint), Path(output)
    verify(checkpoint)
    if output.exists():
        raise FileExistsError(f'Bundle already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', compression=ZIP_STORED) as archive:
        archive.write(checkpoint, 'best.pt')
        archive.writestr('manifest.json', json.dumps(manifest(), indent=2) + '\n')
        archive.writestr('START_HERE.txt',
            'Exact trained ConvNeXt model used for S002. Share only within the course team/instructors.\n'
            'No competition images or credentials are included.\n\n'
            'Download this ZIP into Downloads. From the project folder, run:\n'
            '  python scripts/convnext_model.py install\n\n'
            'Or give the path explicitly (Windows/macOS/Linux):\n'
            '  python scripts/convnext_model.py install "PATH/TO/convnext_S002.zip"\n\n'
            'See docs/GET_CONVNEXT.md and docs/GPU_HANDOFF.md for next steps.\n')
    return {'bundle': str(output), 'bundle_bytes': output.stat().st_size,
            'bundle_sha256': digest(output), 'checkpoint_sha256': CHECKPOINT_SHA256}


@contextmanager
def checkpoint_stream(source):
    source = Path(source)
    if source.suffix.lower() != '.zip':
        verify(source)
        with source.open('rb') as stream:
            yield stream
        return
    with ZipFile(source) as archive:
        names = archive.namelist()
        if len(names) != len(MEMBERS) or set(names) != MEMBERS:
            raise ValueError('Unexpected bundle contents; use the original team ZIP')
        if (archive.getinfo('best.pt').file_size != CHECKPOINT_BYTES or
                archive.getinfo('manifest.json').file_size > 16384 or
                archive.getinfo('START_HERE.txt').file_size > 16384):
            raise ValueError('Unexpected bundle file sizes')
        saved = json.loads(archive.read('manifest.json'))
        if saved != manifest():
            raise ValueError('Bundle manifest differs from the pinned S002 model')
        # Stream only this known entry. Never extract arbitrary ZIP member paths.
        with archive.open('best.pt') as stream:
            yield stream


def discover_download():
    downloads = Path.home() / 'Downloads'
    for candidate in (downloads / 'convnext_S002.zip',
                      downloads / 'convnext_S002/best.pt', downloads / 'best.pt'):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError('Download convnext_S002.zip from Jason into Downloads, or supply its path after install.')


def install(source=None, destination=DESTINATION):
    destination = Path(destination)
    if destination.exists():
        try:
            verify(destination)
        except ValueError as error:
            raise ValueError(f'A different file already exists at {destination}; it was left unchanged.') from error
        return {'installed': str(destination), 'already_present': True, 'checkpoint_sha256': CHECKPOINT_SHA256}
    source = Path(source) if source is not None else discover_download()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with checkpoint_stream(source) as incoming:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix='.convnext-', suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
                shutil.copyfileobj(incoming, stream, length=1024 * 1024)
        verify(temporary)
        if destination.exists():
            raise FileExistsError('Destination appeared during installation; it was not overwritten')
        temporary.replace(destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return {'installed': str(destination), 'already_present': False, 'checkpoint_sha256': CHECKPOINT_SHA256}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    packing = commands.add_parser('pack', help='Jason: create the private team bundle')
    packing.add_argument('--checkpoint', type=Path, default=DESTINATION)
    packing.add_argument('--output', type=Path, default=BUNDLE)
    installing = commands.add_parser('install', help='Teammate: install exact weights from Downloads or an explicit path')
    installing.add_argument('file', type=Path, nargs='?')
    installing.add_argument('--destination', type=Path, default=DESTINATION)
    args = parser.parse_args()
    try:
        result = pack(args.checkpoint, args.output) if args.command == 'pack' else install(args.file, args.destination)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f'{error}\n')
    print(json.dumps(result, indent=2))
    if args.command == 'pack':
        print('Send this ZIP privately to your teammates. It has not been uploaded or added to Git.')
    else:
        print('Exact ConvNeXt S002 model verified. No training or ImageNet-weight download required.')
        print('Next: follow docs/GPU_HANDOFF.md to run the GPU smoke test or fine-tuning.')


if __name__ == '__main__':
    main()
