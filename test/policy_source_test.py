"""Test downloads/cache/extraction and the native resolver without internet access."""

from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(sys.argv.pop(1))
PROBE = sys.argv.pop(1)
spec = importlib.util.spec_from_file_location('policy_source', ROOT / 'python/policy_deploy_toolkit/policy_source.py')
source = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source)


def archive(files=None, *, link=None):
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as output:
        for name, value in (files or {'release/policy.onnx': b'model',
                                    'release/deploy_metadata.yaml': b'metadata'}).items():
            info = tarfile.TarInfo(name)
            info.size = len(value)
            output.addfile(info, io.BytesIO(value))
        if link:
            info = tarfile.TarInfo('release/link')
            info.type, info.linkname = link, '../../outside'
            output.addfile(info)
    return data.getvalue()


class PolicySourceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / 'cache with spaces'
        self.payload = archive()
        self.requests = 0

        owner = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                owner.requests += 1
                if self.path == '/missing':
                    self.send_error(404)
                    return
                if self.path == '/redirect':
                    self.send_response(302)
                    self.send_header('Location', '/bundle.tar.gz')
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header('Content-Length', str(len(owner.payload)))
                self.end_headers()
                self.wfile.write(owner.payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.stop_server)
        self.url = f'http://127.0.0.1:{self.server.server_port}/bundle.tar.gz'

    def stop_server(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def resolve(self, url=None, **kwargs):
        return source.resolve_policy_source(url or self.url, cache_dir=self.cache, **kwargs)

    def test_remote_nested_bundle_and_offline_cache(self):
        paths = self.resolve()
        self.assertEqual(paths[0].read_bytes(), b'model')
        self.assertEqual(paths[1].read_bytes(), b'metadata')
        self.assertEqual(self.requests, 1)
        with patch.object(source, 'urlopen', side_effect=AssertionError('unexpected network request')):
            self.assertEqual(self.resolve(), paths)
        environment = dict(os.environ, POLICY_DEPLOY_CACHE_DIR=str(self.cache))
        # Also prove the native runtime uses the same cache, offline.
        result = subprocess.check_output([PROBE, self.url], env=environment, text=True)
        self.assertEqual(result.splitlines(), list(map(str, paths)))
        self.assertEqual(self.requests, 1)

    def test_native_download_and_metadata_override(self):
        metadata = self.root / 'custom metadata.yaml'
        metadata.write_text('custom')
        result = subprocess.check_output([PROBE, self.url, str(metadata)], text=True,
                                        env=dict(os.environ, POLICY_DEPLOY_CACHE_DIR=str(self.cache)))
        self.assertEqual(Path(result.splitlines()[0]).read_bytes(), b'model')
        self.assertEqual(result.splitlines()[1], str(metadata))
        self.assertEqual(self.requests, 1)

    def test_concurrent_downloads_publish_once(self):
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(lambda _: self.resolve(), range(4)))
        self.assertTrue(all(paths == results[0] for paths in results))
        self.assertEqual(self.requests, 1)

    def test_redirect_and_distinct_urls(self):
        paths = self.resolve(self.url.replace('/bundle.tar.gz', '/redirect'))
        self.assertEqual(self.requests, 2)
        other = self.resolve(self.url + '?version=2')
        self.assertNotEqual(paths, other)
        self.assertEqual(self.requests, 3)

    def test_failed_download_and_corrupt_archive_retry(self):
        with self.assertRaises(Exception):
            self.resolve(self.url.replace('/bundle.tar.gz', '/missing'))
        self.payload = b'not an archive'
        with self.assertRaises(tarfile.ReadError):
            self.resolve()
        self.assertFalse(list(self.cache.rglob('bundle.json')))
        self.payload = archive()
        self.assertEqual(self.resolve()[0].read_bytes(), b'model')

    def test_incomplete_cache_is_repaired(self):
        model, _ = self.resolve()
        model.unlink()
        self.assertEqual(self.resolve()[0].read_bytes(), b'model')
        self.assertEqual(self.requests, 2)

    def test_unsafe_archives_are_rejected(self):
        for payload in (archive({'../outside': b'bad'}), archive({'/absolute': b'bad'}),
                        archive(link=tarfile.SYMTYPE), archive(link=tarfile.LNKTYPE)):
            with self.subTest(payload=payload[:10]):
                self.payload = payload
                with self.assertRaisesRegex(ValueError, 'archive member'):
                    self.resolve()
                self.assertFalse(list(self.cache.rglob('bundle.json')))
        self.assertFalse((self.root / 'outside').exists())

    def test_zip_bundle_and_symlink_rejection(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as output:
            output.writestr('nested/model.onnx', b'model')
            output.writestr('nested/deploy_metadata.yaml', b'metadata')
        self.payload = data.getvalue()
        self.assertEqual(self.resolve()[0].name, 'model.onnx')
        data = io.BytesIO()
        with zipfile.ZipFile(data, 'w') as output:
            member = zipfile.ZipInfo('link')
            member.external_attr = 0o120777 << 16
            output.writestr(member, '../outside')
        self.payload = data.getvalue()
        with self.assertRaisesRegex(ValueError, 'Unsupported archive member'):
            self.resolve(self.url + '?symlink')

    def test_missing_and_ambiguous_bundles(self):
        for files in ({'policy.onnx': b'model'},
                      {'a/policy.onnx': b'a', 'a/deploy_metadata.yaml': b'metadata',
                       'b/policy.onnx': b'b', 'b/deploy_metadata.yaml': b'metadata'}):
            self.payload = archive(files)
            with self.assertRaisesRegex(ValueError, 'Expected one policy bundle'):
                self.resolve()

    def test_local_sources_and_override(self):
        bundle = self.root / 'bundle'
        bundle.mkdir()
        model, metadata = bundle / 'policy.onnx', bundle / 'deploy_metadata.yaml'
        model.write_bytes(b'model')
        metadata.write_bytes(b'metadata')
        self.assertEqual(self.resolve(str(bundle)), (model, metadata))
        self.assertEqual(self.resolve(str(model)), (model, metadata))
        custom = self.root / 'override.yaml'
        custom.write_text('custom')
        self.assertEqual(self.resolve(str(model), metadata=custom), (model, custom))
        local = self.root / 'policy archive.tar.gz'
        local.write_bytes(archive())
        paths = self.resolve(str(local))
        self.assertEqual(paths, self.resolve(str(local)))
        local.write_bytes(archive({'policy.onnx': b'changed', 'deploy_metadata.yaml': b'changed'}))
        self.assertNotEqual(paths, self.resolve(str(local)))
        with self.assertRaises(FileNotFoundError):
            self.resolve(str(bundle / 'missing.onnx'))

    def test_cache_environment(self):
        with patch.dict(os.environ, POLICY_DEPLOY_CACHE_DIR=str(self.cache)):
            model, _ = source.resolve_policy_source(self.url)
            self.assertTrue(model.is_relative_to(self.cache))
        with patch.dict(os.environ, XDG_CACHE_HOME=str(self.root / 'xdg')):
            with patch.dict(os.environ):
                os.environ.pop('POLICY_DEPLOY_CACHE_DIR', None)
                self.assertEqual(source._cache_root(None), self.root / 'xdg/policy_deploy_toolkit/policies')


if __name__ == '__main__':
    unittest.main()
