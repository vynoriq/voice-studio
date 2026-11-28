"""Local screen and API on http://127.0.0.1:3220 (this computer only).

POSTs need the header X-VoiceStudio: 1 so other web sites cannot use the API through your browser.
Uploads are sent as the raw request body (no size-hungry base64) and saved under work/uploads.
"""
from __future__ import annotations

import json
import mimetypes
import re
import urllib.parse
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__, jobs, store, voices
from .text import LANGS

WEB = Path(__file__).resolve().parent / 'web'
MAX_UPLOAD = 2 * 1024 ** 3          # 2 GB video
MAX_SAMPLE = 30 * 1024 * 1024


def status() -> dict:
    import importlib.util as u
    ready = {k: u.find_spec(m) is not None for k, m in (('voxcpm', 'voxcpm'), ('whisper', 'transformers'), ('demucs', 'demucs'))}
    try:
        store.ffmpeg()
        ready['ffmpeg'] = True
    except RuntimeError:
        ready['ffmpeg'] = False
    return {'version': __version__, 'home': str(store.home()), 'voices': voices.list_voices(),
            'languages': [{'code': c, 'name': n} for c, n, _ in LANGS], 'outputs': store.outputs()[:60],
            'job': jobs.status(), 'ready': ready, 'settings': store.public_settings()}


class Handler(BaseHTTPRequestHandler):
    server_version = 'VoiceStudio'

    def log_message(self, *a):
        pass

    def send(self, code, body, ctype='application/json; charset=utf-8', extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-store')
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _local(self):
        return (self.headers.get('Host') or '').split(':')[0] in ('127.0.0.1', 'localhost')

    def do_GET(self):
        if not self._local():
            return self.send(403, {'error': 'local only'})
        path = urllib.parse.urlsplit(self.path).path
        if path in ('/', '/index.html'):
            return self.send(200, (WEB / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if path.startswith('/web/'):
            f = (WEB / path[5:]).resolve()
            if WEB in f.parents and f.is_file():
                return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or 'application/octet-stream')
        if path == '/api/status':
            return self.send(200, status())
        if path == '/api/job':
            return self.send(200, jobs.status())
        m = re.match(r'^/out/([\w.-]+)$', path)
        if m:
            f = store.home() / 'outputs' / m.group(1)
            if f.is_file() and f.name != 'index.json':
                return self.send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or 'application/octet-stream')
        m = re.match(r'^/voice/([a-f0-9]{12})\.wav$', path)
        if m:
            f = store.home() / 'voices' / m.group(1) / 'ref.wav'
            if f.is_file():
                return self.send(200, f.read_bytes(), 'audio/wav')
        self.send(404, {'error': 'not found'})

    def do_POST(self):
        if not self._local() or self.headers.get('X-VoiceStudio') != '1':
            return self.send(403, {'error': 'forbidden'})
        path = urllib.parse.urlsplit(self.path).path
        try:
            n = int(self.headers.get('Content-Length') or 0)
            if path in ('/api/upload', '/api/voices/clone'):
                return self.send(200, self.upload(path, n))
            if n > 1_000_000:
                return self.send(413, {'error': 'too large'})
            body = json.loads(self.rfile.read(n) or b'{}')
            return self.send(200, self.route(path, body))
        except ValueError as e:
            self.send(400, {'error': str(e)[:400]})
        except Exception as e:
            self.send(500, {'error': str(e)[:400]})

    def _save_body(self, n: int, limit: int, name: str) -> Path:
        if not 1000 < n <= limit:
            raise ValueError(f'The file must be smaller than {limit // 1024 ** 2} MB.')
        ext = (Path(name).suffix.lower() or '.bin')[:6]
        if not re.fullmatch(r'\.\w{2,5}', ext):
            raise ValueError('Unknown file type.')
        d = store.home() / 'work' / 'uploads'
        d.mkdir(parents=True, exist_ok=True)
        f = d / (uuid.uuid4().hex[:16] + ext)
        left = n
        with open(f, 'wb') as out:
            while left:
                chunk = self.rfile.read(min(left, 1 << 20))
                if not chunk:
                    break
                out.write(chunk)
                left -= len(chunk)
        return f

    def upload(self, path: str, n: int):
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        g = lambda k: (q.get(k) or [''])[0]
        if path == '/api/upload':
            f = self._save_body(n, MAX_UPLOAD, g('name'))
            return {'upload': f.name, 'name': g('name')[:80]}
        f = self._save_body(n, MAX_SAMPLE, g('name'))
        try:
            return voices.add_clone(g('voice_name'), f, g('consent') == '1', g('control'), g('words'))
        finally:
            f.unlink(missing_ok=True)

    def route(self, path: str, b: dict):
        if path == '/api/speak':
            return jobs.speak(b)
        if path == '/api/dub':
            return jobs.dub(b)
        if path == '/api/cancel':
            jobs.cancel()
            return {'ok': True}
        if path == '/api/voices/design':
            return voices.add_design(b.get('name'), b.get('description'))
        if path == '/api/voices/update':
            voices.update(str(b.get('id')), b.get('name'), b.get('control'))
            return {'ok': True}
        if path == '/api/voices/delete':
            voices.delete(str(b.get('id')))
            return {'ok': True}
        if path == '/api/outputs/delete':
            store.delete_output(str(b.get('id')))
            return {'ok': True}
        if path == '/api/settings':
            return store.save_settings(b) and store.public_settings()
        raise ValueError('unknown action')


def serve(port: int = 3220, open_browser: bool = True) -> None:
    httpd = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    url = f'http://127.0.0.1:{port}'
    print(f'Voice Studio {__version__} is running: {url}  (files in {store.home()})', flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
