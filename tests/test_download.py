import threading, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import pytest
from common import download

# download() against a local server whose first response breaks off halfway (review finding 8): it must retry, resume
# with a Range request when the server supports it, and only ever give the file its real name when it is complete.

DATA = bytes(range(256)) * 400  # 100KB

def flaky_server(supports_range):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start = int(self.headers["Range"][6:-1]) if supports_range and self.headers.get("Range") else 0
            calls.append(start)
            body = DATA[start:]
            self.send_response(206 if start else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if len(calls) == 1:  # first attempt: send half, then drop the connection
                self.wfile.write(body[:len(body) // 2])
                self.close_connection = True
                return
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls

@pytest.mark.parametrize("supports_range", [True, False])
def test_download_retries_and_resumes(tmp_path, monkeypatch, supports_range):
    monkeypatch.setattr("time.sleep", lambda s: None)  # no backoff waits in tests
    srv, calls = flaky_server(supports_range)
    out = tmp_path / "file.bin"
    try:
        download(f"http://127.0.0.1:{srv.server_port}/f", str(out))
    finally:
        srv.shutdown()
    assert out.read_bytes() == DATA and not (tmp_path / "file.bin.part").exists()
    assert calls == ([0, len(DATA) // 2] if supports_range else [0, 0])  # resumed mid-file, or started over

def test_download_gives_up_without_leaving_a_bad_file(tmp_path, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    with pytest.raises(OSError):
        download("http://127.0.0.1:9/nothing-listens-here", str(tmp_path / "f.bin"), attempts=2, timeout=2)
    assert not (tmp_path / "f.bin").exists()

def serve_once(handler_get):  # a local server whose GET is handler_get(handler); returns it and the requests' Range headers
    ranges = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            ranges.append(self.headers.get("Range"))
            handler_get(self, len(ranges))

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, ranges

def test_download_finishes_a_complete_part_file_the_server_has_nothing_more_for(tmp_path):
    # Killed between the last byte and the rename: the .part is whole, so a Range request gets 416, not an error.
    def get(h, n):
        h.send_response(416)
        h.send_header("Content-Length", "0")
        h.end_headers()
    srv, ranges = serve_once(get)
    (tmp_path / "f.bin.part").write_bytes(DATA)
    try:
        download(f"http://127.0.0.1:{srv.server_port}/f", str(tmp_path / "f.bin"))
    finally:
        srv.shutdown()
    assert (tmp_path / "f.bin").read_bytes() == DATA and ranges == [f"bytes={len(DATA)}-"]

@pytest.mark.parametrize("fails", [1, 3])
def test_download_retries_http_errors_then_gives_up(tmp_path, monkeypatch, fails):
    monkeypatch.setattr("time.sleep", lambda s: None)
    def get(h, n):
        if n <= fails:
            return h.send_error(503)
        h.send_response(200)
        h.send_header("Content-Length", str(len(DATA)))
        h.end_headers()
        h.wfile.write(DATA)
    srv, ranges = serve_once(get)
    out = tmp_path / "f.bin"
    try:
        if fails < 3:  # a passing request on the last attempt is enough
            download(f"http://127.0.0.1:{srv.server_port}/f", str(out), attempts=2)
            assert out.read_bytes() == DATA and len(ranges) == 2
        else:
            with pytest.raises(urllib.error.HTTPError, match="503"):
                download(f"http://127.0.0.1:{srv.server_port}/f", str(out), attempts=2)
            assert not out.exists() and len(ranges) == 2
    finally:
        srv.shutdown()
