import http.client
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
import zipfile

import web_app
from test_map_runner import new_map_fixture


class WebAppTests(unittest.TestCase):
    def test_upload_to_downloadable_gis_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            root, image, _ = new_map_fixture(directory)
            old_root, old_jobs = web_app.DATA_ROOT, web_app.JOBS
            web_app.DATA_ROOT, web_app.JOBS = root, root / 'outputs' / 'web_jobs'
            server = web_app.ThreadingHTTPServer(('127.0.0.1', 0), web_app.Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                boundary = 'autogeoref-test-boundary'
                body = bytearray()
                def field(name, content, filename=None):
                    body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"'.encode())
                    if filename:
                        body.extend(f'; filename="{filename}"'.encode())
                    body.extend(b'\r\n\r\n' + content + b'\r\n')
                field('image', image.read_bytes(), 'map.png')
                field('profile', (root / 'profile.json').read_bytes(), 'profile.json')
                field('georef', (root / 'geocontext.json').read_bytes(), 'geocontext.json')
                field('offline', b'on')
                field('work_side', b'400')
                body.extend(f'--{boundary}--\r\n'.encode())
                def request(method, path, body=None, headers=None):
                    connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=30)
                    connection.request(method, path, body=body, headers=headers or {})
                    response = connection.getresponse()
                    result = response.status, response.read()
                    connection.close()
                    return result
                code, data = request('POST', '/api/jobs', body,
                                     {'Content-Type': f'multipart/form-data; boundary={boundary}'})
                self.assertEqual(code, 202, data)
                job = json.loads(data)['job_id']
                deadline = time.monotonic() + 90
                while time.monotonic() < deadline:
                    code, data = request('GET', '/api/jobs/' + job)
                    status = json.loads(data)
                    if status['status'] in ('completed', 'failed'):
                        break
                    time.sleep(.2)
                self.assertEqual(status['status'], 'completed', status.get('log'))
                self.assertTrue(status['archive'])
                code, data = request('GET', '/api/jobs/' + job + '/archive')
                self.assertEqual(code, 200)
                path = Path(directory) / 'download.zip'
                path.write_bytes(data)
                with zipfile.ZipFile(path) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertIn('digital/digital_map.gpkg', archive.namelist())
            finally:
                server.shutdown()
                server.server_close()
                web_app.DATA_ROOT, web_app.JOBS = old_root, old_jobs


if __name__ == '__main__':
    unittest.main()
