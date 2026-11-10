"""Restore and verify Sovereign GGUF files downloaded from a GitHub release."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_name(value):
    if not isinstance(value, str) or not value or '/' in value or '\\' in value or ':' in value or value in ('.', '..'):
        raise ValueError('Invalid manifest filename')
    return value


def restore(assets, output):
    manifest = json.loads((assets / 'sovereign-manifest.json').read_text(encoding='utf-8'))
    output.mkdir(parents=True, exist_ok=True)
    for entry in manifest['files']:
        target = output / safe_name(entry['name'])
        if target.exists():
            if target.stat().st_size == entry['size'] and digest(target) == entry['sha256']:
                print(f'Already verified: {target.name}', flush=True)
                continue
            raise RuntimeError(f'Refusing to overwrite a different file: {target}')
        temporary = target.with_name(target.name + '.assembling')
        if temporary.exists():
            raise RuntimeError(f'Remove or rename the previous partial file first: {temporary}')
        whole = hashlib.sha256()
        written = 0
        try:
            with temporary.open('xb') as dest:
                for part in entry['parts']:
                    source = assets / safe_name(part['name'])
                    current = hashlib.sha256()
                    count = 0
                    with source.open('rb') as stream:
                        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                            dest.write(block)
                            whole.update(block)
                            current.update(block)
                            count += len(block)
                    if count != part['size'] or current.hexdigest() != part['sha256']:
                        raise RuntimeError(f'Corrupt or incomplete download: {source.name}')
                    written += count
                    print(f'Checked {source.name}', flush=True)
            if written != entry['size'] or whole.hexdigest() != entry['sha256']:
                raise RuntimeError(f'Reconstructed checksum mismatch: {target.name}')
            # Exclusive creation avoids replacing a file created during assembly.
            os.link(temporary, target)
            temporary.unlink()
            print(f'Restored and verified: {target}', flush=True)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, default=Path('model-download'))
    parser.add_argument('--output', type=Path, default=Path('.'))
    args = parser.parse_args()
    restore(args.assets.resolve(), args.output.resolve())
