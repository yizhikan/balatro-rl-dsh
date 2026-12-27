"""本地小网页：把助手的建议显示出来（`http://127.0.0.1:8771`）。

只用标准库（http.server / threading / json），不引入依赖；页面每 0.4s 拉一次 `/state`。
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_HTML_PATH = Path(__file__).with_name("ui.html")


class _StateHolder:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._payload: dict[str, Any] = {"status": "connecting", "message": ""}

    def set(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._payload = payload

    def get(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._payload)


def make_handler(holder: _StateHolder):
    html = _HTML_PATH.read_text(encoding="utf-8") if _HTML_PATH.exists() else "<h1>ui.html missing</h1>"

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:  # 静默访问日志
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/state":
                body = json.dumps(holder.get(), ensure_ascii=False).encode("utf-8")
                self._send(200, body, "application/json; charset=utf-8")
                return
            self._send(404, b"not found", "text/plain; charset=utf-8")

    return Handler


class AdviceServer:
    """后台线程里跑的小 HTTP 服务；`http://127.0.0.1:<port>/` 就是助手面板。"""

    def __init__(self, host: str = "127.0.0.1", port: int = 8771) -> None:
        self.holder = _StateHolder()
        self._httpd = ThreadingHTTPServer((host, port), make_handler(self.holder))
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self.url = f"http://{host}:{port}/"

    def start(self) -> "AdviceServer":
        self._thread.start()
        return self

    def set_state(self, payload: dict[str, Any]) -> None:
        self.holder.set(payload)

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
