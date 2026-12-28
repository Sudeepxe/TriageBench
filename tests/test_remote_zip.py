"""HTTPRangeFile against a real local HTTP server that supports ranges and
can fail on demand. No external network access."""

import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from triagebench.data import remote_zip
from triagebench.data.remote_zip import HTTPRangeFile, retry_wait_seconds

MEMBER_TEXT = b"id,summary\n" + b"1,toolbar\n" * 400


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr(remote_zip, "INTER_REQUEST_DELAY_SECONDS", 0)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr("other.csv", b"x" * 5000)
        zf.writestr("wanted.csv", MEMBER_TEXT)
    body = buf.getvalue()

    class Handler(BaseHTTPRequestHandler):
        failures: list[int] = []

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

        def do_GET(self):
            if self.failures:
                self.send_response(self.failures.pop(0))
                self.send_header("Retry-After", "7")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            start, end = self.headers["Range"].removeprefix("bytes=").split("-")
            chunk = body[int(start): int(end) + 1]
            self.send_response(206)
            self.send_header("Content-Length", str(len(chunk)))
            self.end_headers()
            self.wfile.write(chunk)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    # A proxy from the environment must not see requests to this server.
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    yield f"http://127.0.0.1:{httpd.server_port}/archive.zip", body, Handler
    httpd.shutdown()
    httpd.server_close()


def test_reads_one_zip_member_without_fetching_the_whole_archive(server):
    url, body, _ = server
    remote = HTTPRangeFile(url, buffer_size=256)
    with zipfile.ZipFile(remote) as zf:
        assert zf.read("wanted.csv") == MEMBER_TEXT
    assert remote.size == len(body)
    assert remote.request_count > 1
    assert remote.bytes_fetched < len(body)


def test_seek_tell_and_reads_past_the_end(server):
    url, body, _ = server
    remote = HTTPRangeFile(url, buffer_size=64)
    assert remote.seek(-10, 2) == len(body) - 10
    assert remote.read() == body[-10:]
    assert remote.read(5) == b""
    remote.seek(4)
    remote.seek(2, 1)
    assert remote.tell() == 6
    assert remote.read(8) == body[6:14]
    with pytest.raises(ValueError):
        remote.seek(0, 3)


def test_retries_after_server_errors_and_honours_retry_after(server, monkeypatch):
    url, body, handler = server
    handler.failures = [504, 429]
    waits = []
    monkeypatch.setattr(remote_zip.time, "sleep", waits.append)
    assert HTTPRangeFile(url).read(20) == body[:20]
    assert waits == [7.0, 7.0]


def test_gives_up_after_the_retry_limit(server, monkeypatch):
    url, _, handler = server
    handler.failures = [503] * remote_zip.MAX_RETRIES
    monkeypatch.setattr(remote_zip.time, "sleep", lambda _: None)
    with pytest.raises(requests.exceptions.HTTPError):
        HTTPRangeFile(url).read(20)


def _error_with_header(value):
    response = requests.Response()
    response.status_code = 503
    if value is not None:
        response.headers["Retry-After"] = value
    return requests.exceptions.HTTPError(response=response)


def test_wait_uses_retry_after_only_when_it_is_a_number_of_seconds():
    assert retry_wait_seconds(_error_with_header("12"), 0) == 12.0
    assert retry_wait_seconds(_error_with_header("99999"), 0) == remote_zip.RETRY_AFTER_MAX_SECONDS
    assert retry_wait_seconds(_error_with_header("Wed, 21 Oct 2026 07:28:00 GMT"), 1) == 4.0
    assert retry_wait_seconds(_error_with_header(None), 0) == 2.0


def test_backoff_without_a_response_is_capped():
    exc = requests.exceptions.ConnectionError("refused")
    assert [retry_wait_seconds(exc, n) for n in range(3)] == [2.0, 4.0, 8.0]
    assert retry_wait_seconds(exc, 20) == remote_zip.RETRY_BACKOFF_MAX_SECONDS
