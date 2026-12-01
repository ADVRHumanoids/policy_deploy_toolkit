"""Resolve local policy files/directories and cached HTTP(S) policy archives.

This module uses only the standard library and also runs as a standalone helper
for the native runtime, so ROS deployments do not require the Python bindings.
"""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from urllib.parse import urlsplit
from urllib.request import urlopen
import zipfile


def _policy_files(directory):
    candidates = []
    for metadata in directory.rglob('deploy_metadata.yaml'):
        if not metadata.is_file():
            continue
        model = metadata.with_name('policy.onnx')
        if not model.is_file():
            models = list(metadata.parent.glob('*.onnx'))
            if len(models) != 1:
                continue
            model = models[0]
        candidates.append((model, metadata))
    if len(candidates) != 1:
        raise ValueError(f'Expected one policy bundle (ONNX + deploy_metadata.yaml) in '
                         f'{directory}; found {len(candidates)}')
    return candidates[0]


def _member_path(directory, name):
    path = PurePosixPath(name)
    if path.is_absolute() or '..' in path.parts or '\\' in name:
        raise ValueError(f'Unsafe archive member path: {name!r}')
    return directory.joinpath(*path.parts)


def _extract(archive, directory):
    # Write regular files ourselves: never restore links, devices, permissions,
    # or executable metadata supplied by the archive.
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as source:
            for member in source.infolist():
                destination = _member_path(directory, member.filename)
                kind = (member.external_attr >> 16) & 0o170000
                if kind not in (0, 0o100000, 0o040000):
                    raise ValueError(f'Unsupported archive member: {member.filename!r}')
                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                else:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with source.open(member) as reader, destination.open('xb') as writer:
                        shutil.copyfileobj(reader, writer)
    else:
        with tarfile.open(archive, 'r:*') as source:
            for member in source:
                destination = _member_path(directory, member.name)
                if member.isdir():
                    destination.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with source.extractfile(member) as reader, destination.open('xb') as writer:
                        shutil.copyfileobj(reader, writer)
                else:
                    raise ValueError(f'Unsupported archive member: {member.name!r}')


@contextmanager
def _cache_lock(path):
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _cache_root(cache_dir):
    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    if override := os.environ.get('POLICY_DEPLOY_CACHE_DIR'):
        return Path(override).expanduser()
    base = Path(os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
    return base / 'policy_deploy_toolkit' / 'policies'


def _cached_archive(source, cache_dir, *, identity=None):
    root = _cache_root(cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((identity or source).encode()).hexdigest()
    target = root / key
    with _cache_lock(root / f'{key}.lock'):
        manifest = target / 'bundle.json'
        if manifest.is_file():
            try:
                record = json.loads(manifest.read_text())
                paths = tuple(_member_path(target, record[name]) for name in ('model', 'metadata'))
                if all(path.is_file() for path in paths):
                    return paths
            except (ValueError, KeyError, TypeError):
                pass
        # A partial/invalid cache entry must never be treated as a policy.
        if target.exists():
            shutil.rmtree(target)
        with tempfile.TemporaryDirectory(prefix=f'.{key}-', dir=root) as temporary:
            staging = Path(temporary)
            archive = staging / 'archive'
            if urlsplit(source).scheme in ('http', 'https'):
                with urlopen(source, timeout=60) as response, archive.open('wb') as writer:
                    shutil.copyfileobj(response, writer)
            else:
                shutil.copyfile(source, archive)
            content = staging / 'content'
            content.mkdir()
            _extract(archive, content)
            model, metadata = _policy_files(content)
            record = {'model': str(model.relative_to(content)),
                      'metadata': str(metadata.relative_to(content))}
            (content / 'bundle.json').write_text(json.dumps(record))
            content.rename(target)
        return target / record['model'], target / record['metadata']


def resolve_policy_source(source, metadata=None, *, cache_dir=None):
    """Return absolute (ONNX, metadata) Paths for a file, directory, or archive.

    Remote archives are cached by complete URL, without contacting the server on
    a cache hit. Set POLICY_DEPLOY_CACHE_DIR or pass cache_dir to change storage.
    Local archives are cached by absolute path, size, and modification time.
    Explicit metadata always overrides the bundle's metadata.
    """
    source = os.fspath(source)
    if urlsplit(source).scheme in ('http', 'https'):
        model, default_metadata = _cached_archive(source, cache_dir)
    else:
        path = Path(source).expanduser().resolve()
        if path.is_dir():
            model, default_metadata = _policy_files(path)
        elif path.is_file() and (tarfile.is_tarfile(path) or zipfile.is_zipfile(path)):
            # Include local file identity in the key without changing the source path.
            stat = path.stat()
            identity = f'{path}:{stat.st_size}:{stat.st_mtime_ns}'
            model, default_metadata = _cached_archive(str(path), cache_dir, identity=identity)
        else:
            model, default_metadata = path, path.with_name('deploy_metadata.yaml')
    metadata = Path(metadata).expanduser().resolve() if metadata else default_metadata
    for path in (model, metadata):
        if not path.is_file():
            raise FileNotFoundError(f'Policy file not found: {path}')
    return model, metadata


if __name__ == '__main__':
    import sys
    try:
        print(json.dumps([str(path) for path in resolve_policy_source(
            sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)]))
    except Exception as error:
        print(f'Policy source: {error}', file=sys.stderr)
        sys.exit(1)
