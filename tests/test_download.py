import threading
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
