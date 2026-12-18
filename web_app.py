#!/usr/bin/env python3
"""Local web interface for isolated, persistent digitization jobs."""
import argparse
import io
import errno
import http.client
import webbrowser
from email import policy
from email.parser import BytesParser
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse
from autogeoref.classifier_registry import BUILTINS, plugins

ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT
JOBS = DATA_ROOT / 'outputs' / 'web_jobs'
MAX_UPLOAD = 250 * 1024 * 1024
WORKER = threading.Semaphore(1)
WORKSHOP = 'AutoGeoref-v3'


def write_status(folder, status, **values):
    target = folder / 'status.json'
    temp = folder / 'status.tmp'
    temp.write_text(json.dumps({'status': status, **values}, ensure_ascii=False), encoding='utf-8')
    temp.replace(target)


def run_job(folder, args, env, version=1):
    # Serialize raster work even when two local ports are serving the app.
    try:
        with WORKER, (folder.parent / '.worker.lock').open('a') as lock:
            if os.name == 'posix':
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            write_status(folder, 'running')
            if version == 3:
                env = dict(env, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                           VECLIB_MAXIMUM_THREADS='2', OPENCV_FOR_THREADS_NUM='2')
            with (folder / 'log.txt').open('w', encoding='utf-8') as log:
                process = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        run = DATA_ROOT / 'outputs' / (f'v{version}' if version >= 2 else 'map') / folder.name
        if process.returncode == 0:
            write_status(folder, 'completed', prepared=(run / 'preparation.json').is_file(),
                         archive=(run / ('map.zip' if version >= 2 else 'map_review.zip')).is_file())
        else:
            write_status(folder, 'failed', prepared=(run / 'preparation.json').is_file(), archive=False)
    except Exception as exc:
        (folder / 'log.txt').write_text(str(exc), encoding='utf-8')
        write_status(folder, 'failed', archive=False)


class Handler(BaseHTTPRequestHandler):
    def local_host(self):
        host = self.headers.get('Host', '')
        return bool(re.fullmatch(r'(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?', host, re.I))

    def send_data(self, code, data, kind='application/json; charset=utf-8', disposition=None):
        self.send_response(code)
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-AutoGeoref', WORKSHOP)
        if disposition:
            self.send_header('Content-Disposition', f'attachment; filename="{disposition}"')
        self.end_headers()
        self.wfile.write(data)

    def json(self, code, value):
        self.send_data(code, json.dumps(value, ensure_ascii=False).encode())

    def do_GET(self):
        if not self.local_host():
            return self.json(403, {'error': 'Local host required'})
        path = urlparse(self.path).path
        if path == '/':
            return self.send_data(200, (ROOT / 'web' / 'index.html').read_bytes(), 'text/html; charset=utf-8')
        if path in ('/v3/index.html', '/v3.html', '/api/v3', '/api/v3/', '/api/v3/jobs'):
            self.send_response(303)
            self.send_header('Location', '/v3')
            self.end_headers()
            return
        if path in ('/v2', '/v2/', '/v3', '/v3/'):
            page = (ROOT / 'web' / 'v2.html').read_text(encoding='utf-8')
            if path.rstrip('/') == '/v3':
                page = page.replace('نسخهٔ ۲</title>', 'نسخهٔ ۳</title>')
            return self.send_data(200, page.encode(), 'text/html; charset=utf-8')
        if path == '/v3/sample.jpg':
            sample = DATA_ROOT / 'data/maps/minab.jpg'
            if not sample.is_file():
                return self.json(404, {'error': 'Sample unavailable'})
            return self.send_data(200, sample.read_bytes(), 'image/jpeg')
        if path in ('/v2/app.js', '/v2/app.css'):
            kind = 'text/javascript' if path.endswith('.js') else 'text/css'
            return self.send_data(200, (ROOT / 'web' / path.lstrip('/')).read_bytes(), kind + '; charset=utf-8')
        if path == '/api/classifiers':
            return self.json(200, {'plugins': list(plugins())})
        match = re.fullmatch(r'/api/(v[23]/)?jobs/([a-f0-9]{32})(?:/(archive|profile|georef|frame|log|source|formations|contacts|quality|review|swatches|legend))?', path)
        if not match:
            if not path.startswith('/api/'):
                page = '<!doctype html><html lang="fa" dir="rtl"><meta charset="utf-8"><title>AutoGeoref</title><p>صفحه پیدا نشد.</p><a href="/v3">ورود به کارگاه دیجیت نسخهٔ ۳</a></html>'
                return self.send_data(404, page.encode(), 'text/html; charset=utf-8')
            return self.json(404, {'error': 'Not found'})
        route, job, action = match.groups()
        folder = JOBS / job
        expected = 'v3/' if (folder / 'v3').exists() else 'v2/' if (folder / 'options.json').is_file() else None
        if not (folder / 'status.json').is_file() or route != expected:
            return self.json(404, {'error': 'Job not found'})
        run = DATA_ROOT / 'outputs' / 'map' / job
        files = {'archive': (run / 'map_review.zip', 'application/zip', 'gis-output.zip'),
                 'profile': (run / 'profile.json', 'application/json', 'profile.json'),
                 'georef': (run / 'geocontext.json', 'application/json', 'geocontext.json'),
                 'frame': (run / 'frame_preview.jpg', 'image/jpeg', None),
                 'log': (folder / 'log.txt', 'text/plain; charset=utf-8', None)}
        if route:
            run = DATA_ROOT / 'outputs' / route / job
            files = {'archive': (run / 'map.zip', 'application/zip', f'geology-{route[:-1]}.zip'),
                     'source': (run / 'source.jpg', 'image/jpeg', None),
                     'formations': (run / 'formations.png', 'image/png', None),
                     'contacts': (run / 'contacts.jpg', 'image/jpeg', None),
                     'quality': (run / 'quality.json', 'application/json', None),
                     'review': (run / 'review.json', 'application/json', None),
                     'log': files['log']}
            if route == 'v3/':
                files['swatches'] = (run / 'swatches.png', 'image/png', None)
                files['legend'] = (run / 'legend.json', 'application/json', 'legend.json')
        if action:
            if action not in files:
                return self.json(404, {'error': 'File not available'})
            file, kind, name = files[action]
            if not file.is_file():
                return self.json(404, {'error': 'File not available'})
            return self.send_data(200, file.read_bytes(), kind, name)
        status = json.loads((folder / 'status.json').read_text(encoding='utf-8'))
        if (folder / 'log.txt').is_file():
            status['log'] = (folder / 'log.txt').read_text(encoding='utf-8', errors='replace')[-6000:]
        return self.json(200, status)

    def do_POST(self):
        if not self.local_host():
            return self.json(403, {'error': 'Local host required'})
        if self.path not in ('/api/jobs', '/api/v2/jobs', '/api/v2/preview', '/api/v3/jobs', '/api/v3/preview'):
            return self.json(404, {'error': 'Not found'})
        # The service is intentionally local-only; reject cross-origin form submissions.
        origin = self.headers.get('Origin')
        if origin and urlparse(origin).netloc != self.headers.get('Host'):
            return self.json(403, {'error': 'Invalid origin'})
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > MAX_UPLOAD:
                raise ValueError('Upload must be smaller than 250 MB')
            content_type = self.headers.get('Content-Type', '')
            if not content_type.startswith('multipart/form-data;'):
                raise ValueError('Expected multipart form data')
            message = BytesParser(policy=policy.default).parsebytes(
                b'Content-Type: ' + content_type.encode() + b'\r\nMIME-Version: 1.0\r\n\r\n' + self.rfile.read(length))
            if not message.is_multipart():
                raise ValueError('Invalid form data')
            fields = {}
            for part in message.iter_parts():
                name = part.get_param('name', header='content-disposition')
                if name in fields:
                    raise ValueError('Duplicate form field')
                fields[name] = (part.get_filename(), part.get_payload(decode=True))
            def value(name, default=''):
                return fields.get(name, (None, default.encode()))[1].decode('utf-8').strip()
            filename, image = fields.get('image', (None, None))
            suffix = Path(filename or '').suffix.lower()
            if not image or suffix not in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'):
                raise ValueError('Select a PNG, JPEG or TIFF map')
            if self.path.endswith('/preview'):
                from PIL import Image
                with Image.open(io.BytesIO(image)) as source:
                    source.thumbnail((1600, 1600))
                    preview = io.BytesIO()
                    source.convert('RGB').save(preview, format='JPEG', quality=92)
                return self.send_data(200, preview.getvalue(), 'image/jpeg')
            if self.path in ('/api/v2/jobs', '/api/v3/jobs'):
                version = 3 if self.path == '/api/v3/jobs' else 2
                options = json.loads(value('options', '{}'))
                if not isinstance(options, dict):
                    raise ValueError('Invalid map controls')
                work = int(value('work_side', '3400'))
                if not 128 <= work <= 4096:
                    raise ValueError('اندازهٔ تحلیل باید بین ۱۲۸ و ۴۰۹۶ پیکسل باشد.')
                folder = JOBS / uuid.uuid4().hex
                folder.mkdir(parents=True)
                image_path = folder / ('map' + suffix)
                image_path.write_bytes(image)
                controls = folder / 'options.json'
                controls.write_text(json.dumps(options, ensure_ascii=False), encoding='utf-8')
                if version == 3:
                    (folder / 'v3').touch()
                args = [sys.executable, str(ROOT / f'run_v{version}.py'), '--map', str(image_path), '--root', str(DATA_ROOT),
                        '--output', str(DATA_ROOT / 'outputs' / f'v{version}' / folder.name), '--options', str(controls), '--work-side', str(work)]
                for field in ('profile', 'georef'):
                    if fields.get(field, (None, b''))[1]:
                        file = folder / (field + '.json')
                        file.write_bytes(fields[field][1])
                        args += ['--' + field, str(file)]
                write_status(folder, 'queued')
                threading.Thread(target=run_job, args=(folder, args, os.environ.copy(), version), daemon=True).start()
                return self.json(202, {'job_id': folder.name})
            classifier = value('classifier', 'legend-learning')
            if classifier not in (*BUILTINS, *plugins()):
                raise ValueError('Invalid classifier')
            work = int(value('work_side', '2400'))
            area = int(value('min_area', '64'))
            contrast = float(value('contrast', '8'))
            simplify = float(value('simplify', '1'))
            if not 128 <= work <= 10000 or not 0 <= area <= 1000000 or not 0 <= contrast <= 100 or not 0 <= simplify <= 10:
                raise ValueError('Settings are outside the allowed range')
            datum = value('datum', 'WGS84')
            if datum not in ('WGS84', 'ED50'):
                raise ValueError('Invalid datum')
            folder = JOBS / uuid.uuid4().hex
            folder.mkdir(parents=True)
            image_path = folder / ('map' + suffix)
            image_path.write_bytes(image)
            args = [sys.executable, str(ROOT / 'run_map.py'), '--root', str(DATA_ROOT), '--map', str(image_path), '--run-id', folder.name,
                    '--work-side', str(work), '--classifier', classifier, '--datum', datum, '--min-region-area', str(area),
                    '--region-contrast', str(contrast), '--simplify-pixels', str(simplify)]
            for field, flag in [('profile', '--profile'), ('georef', '--georef'), ('evidence', '--code-evidence')]:
                if fields.get(field, (None, b''))[1]:
                    file = folder / (field + '.json')
                    file.write_bytes(fields[field][1])
                    args += [flag, str(file)]
            for field, flag in [('offline', '--offline'), ('draft', '--allow-incomplete-legend'),
                                ('prepare', '--prepare-only'), ('symbols', '--extract-symbols')]:
                if value(field) == 'on':
                    args.append(flag)
            zone = value('zone')
            if zone:
                if not zone.isdigit() or not 1 <= int(zone) <= 60:
                    raise ValueError('UTM zone must be 1 to 60')
                args += ['--utm-zone', zone]
            env = os.environ.copy()
            for field, key in [('model', 'VISION_MODEL'), ('base_url', 'VISION_BASE_URL'), ('api_key', 'VISION_API_KEY')]:
                setting = value(field)
                if setting:
                    env[key] = setting
            write_status(folder, 'queued')
            threading.Thread(target=run_job, args=(folder, args, env), daemon=True).start()
            self.json(202, {'job_id': folder.name})
        except (ValueError, UnicodeError, OSError) as exc:
            self.json(400, {'error': str(exc)})


def main():
    parser = argparse.ArgumentParser(description='Local AutoGeoref web interface')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true', help='Open the v3 workshop in the default browser')
    args = parser.parse_args()
    JOBS.mkdir(parents=True, exist_ok=True)
    host = '127.0.0.1'
    try:
        server = ThreadingHTTPServer((host, args.port), Handler)
    except OSError as exc:
        if exc.errno != errno.EADDRINUSE or not args.open:
            raise
        # A stale v2 process can answer /v3 with a JSON 404. Only reuse
        # a server which actually serves the current HTML workshop.
        client = http.client.HTTPConnection(host, args.port, timeout=2)
        try:
            client.request('GET', '/v3')
            response = client.getresponse()
            if (response.status == 200 and response.getheader('X-AutoGeoref') == WORKSHOP
                    and response.headers.get_content_type() == 'text/html'):
                webbrowser.open(f'http://{host}:{args.port}/v3')
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            client.close()
        server = ThreadingHTTPServer((host, 0), Handler)
    with server:
        url = f'http://{host}:{server.server_port}/v3'
        print(f'Open {url}', flush=True)
        if args.open:
            threading.Timer(.2, webbrowser.open, args=(url,)).start()
        server.serve_forever()


if __name__ == '__main__':
    main()
