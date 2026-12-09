"""Checksummed public archive acquisition and bounded, traversal-safe extraction."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import tempfile
import urllib.request
import zipfile


def digest(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
        return h.hexdigest()


def extract_zip(archive, destination, max_bytes=5_000_000_000, max_files=100_000):
    """Validate the complete archive before writing; never extract links or traversals."""
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f'Extraction destination already exists: {destination}')
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        if len(members) > max_files or sum(m.file_size for m in members) > max_bytes:
            raise ValueError('Archive exceeds extraction budget')
        names = set()
        for m in members:
            p = PurePosixPath(m.filename)
            if (p.is_absolute() or '..' in p.parts or '\\' in m.filename or ':' in m.filename
                    or stat.S_ISLNK(m.external_attr >> 16)):
                raise ValueError(f'Unsafe archive member: {m.filename}')
            if m.filename in names:
                raise ValueError('Duplicate archive member path')
            names.add(m.filename)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            staging = Path(temp) / 'images'
            staging.mkdir()
            z.extractall(staging)
            staging.rename(destination)


def acquire(source, archive_dir, raw_dir, offline=False):
    archive_dir, raw_dir = Path(archive_dir), Path(raw_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / (source['id'] + '.zip')
    expected = source['archive_sha256']
    if not target.exists():
        if offline:
            raise ValueError(f'Missing cached archive in offline mode: {target}')
        url = source['download_url']
        if not url.startswith('https://'):
            raise ValueError('Public download requires HTTPS')
        with tempfile.NamedTemporaryFile(dir=archive_dir, delete=False) as temp:
            partial = Path(temp.name)
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    total = 0
                    while chunk := response.read(1024 * 1024):
                        total += len(chunk)
                        if total > source.get('max_download_bytes', 1_000_000_000):
                            raise ValueError('Download exceeds configured byte budget')
                        temp.write(chunk)
                temp.close()
                if digest(partial) != expected:
                    raise ValueError('Archive checksum mismatch; review a source update explicitly')
                if not zipfile.is_zipfile(partial):
                    raise ValueError('Download is not a ZIP archive')
                partial.rename(target)
            finally:
                partial.unlink(missing_ok=True)
    if digest(target) != expected:
        raise ValueError(f'Cached archive checksum mismatch: {target}')
    output = raw_dir / source['id']
    receipt = output / '.archive_receipt.json'
    if output.exists():
        if not receipt.is_file() or json.loads(receipt.read_text()).get('archive_sha256') != expected:
            raise ValueError('Untracked or mismatched extraction; use a new raw directory')
        # Raw files are verified against the archive by the orchestrator receipt below.
        recorded = json.loads(receipt.read_text())['files']
        actual = {p.relative_to(output).as_posix(): digest(p) for p in output.rglob('*')
                  if p.is_file() and p != receipt}
        if actual != recorded:
            raise ValueError('Extracted raw files changed since acquisition')
    else:
        extract_zip(target, output)
        files = {p.relative_to(output).as_posix(): digest(p) for p in output.rglob('*') if p.is_file()}
        receipt.write_text(json.dumps({'archive_sha256': expected, 'files': files}, sort_keys=True))
    return output
