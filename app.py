"""Socratic-EduAgent Web 服务入口：提供 RESTful JSON API 与交互式导学前端。"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from socratic_agent.llm_client import LLMClient
from socratic_agent.orchestrator import SocraticOrchestrator
from socratic_agent.storage import MistakeStorage

ROOT_DIR = Path(__file__).resolve().parent
STATIC_INDEX = ROOT_DIR / "static" / "index.html"


class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
    """在 Windows 下禁用 SO_REUSEADDR 端口抢占，避免后台残留旧进程导致新代码不生效。"""

    allow_reuse_address = os.name != "nt"

    def server_bind(self) -> None:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def load_dotenv(env_path: Path) -> None:
    """轻量级 .env 加载器，无需额外安装第三方依赖。"""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def create_app_handler(orchestrator: SocraticOrchestrator) -> type[BaseHTTPRequestHandler]:
    """注入业务编排器并生成 HTTP 请求处理器。"""

    class SocraticRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[Socratic-EduAgent] {self.address_string()} - {fmt % args}")

        def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw else {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                content = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)
                return

            if path == "/api/config":
                self._send_json(
                    {
                        "model": orchestrator.llm.model,
                        "base_url": orchestrator.llm.base_url,
                        "has_server_key": not orchestrator.llm.is_demo,
                    }
                )
                return

            if path == "/api/dashboard":
                self._send_json(orchestrator.storage.get_dashboard_stats())
                return

            if path == "/api/sessions":
                self._send_json({"sessions": orchestrator.storage.list_sessions()})
                return

            match = re.fullmatch(r"/api/sessions/([a-f0-9]+)", path)
            if match:
                session = orchestrator.get_public_session(match.group(1))
                if not session:
                    self._send_json({"error": "会话不存在"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(session)
                return

            self._send_json({"error": "未找到请求的资源"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
                api_key = str(body.get("api_key") or "").strip() or None

                if path == "/api/sessions":
                    session = orchestrator.start_diagnosis(
                        problem_text=str(body.get("problem_text") or ""),
                        student_attempt=str(body.get("student_attempt") or ""),
                        api_key_override=api_key,
                    )
                    self._send_json(session, HTTPStatus.CREATED)
                    return

                reply_match = re.fullmatch(r"/api/sessions/([a-f0-9]+)/reply", path)
                if reply_match:
                    session = orchestrator.reply_to_student(
                        session_id=reply_match.group(1),
                        student_message=str(body.get("message") or ""),
                        api_key_override=api_key,
                    )
                    self._send_json(session)
                    return

                quiz_match = re.fullmatch(r"/api/sessions/([a-f0-9]+)/quiz", path)
                if quiz_match:
                    session = orchestrator.submit_variant_answer(
                        session_id=quiz_match.group(1),
                        selected_option=str(body.get("selected_option") or ""),
                    )
                    self._send_json(session)
                    return

                self._send_json({"error": "未知接口路径"}, HTTPStatus.NOT_FOUND)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except Exception as exc:  # noqa: BLE001
                self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_DELETE(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            match = re.fullmatch(r"/api/sessions/([a-f0-9]+)", parsed.path)
            if not match:
                self._send_json({"error": "未知接口路径"}, HTTPStatus.NOT_FOUND)
                return
            deleted = orchestrator.storage.delete_session(match.group(1))
            if not deleted:
                self._send_json({"error": "会话不存在"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json({"ok": True})

    return SocraticRequestHandler


def build_orchestrator(db_path: str | Path | None = None) -> SocraticOrchestrator:
    load_dotenv(ROOT_DIR / ".env")
    storage = MistakeStorage(db_path or (ROOT_DIR / "data" / "mistake_notebook.db"))
    llm = LLMClient()
    return SocraticOrchestrator(storage=storage, llm=llm)


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 Socratic-EduAgent 启发式导学服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="监听端口 (默认 8000)")
    parser.add_argument("--no-browser", action="store_true", help="启动时不自动打开浏览器")
    args = parser.parse_args()

    orchestrator = build_orchestrator()
    try:
        server = ExclusiveThreadingHTTPServer(
            (args.host, args.port), create_app_handler(orchestrator)
        )
    except OSError as exc:
        print(
            f"\n[启动提示] 端口 {args.port} 当前已被旧服务窗口占用 ({exc})。\n"
            f"请先关闭之前打开的终端窗口，或使用 start.bat 自动重启服务，也可指定新端口：python app.py --port 8001\n"
        )
        sys.exit(1)

    url = f"http://{args.host}:{args.port}"
    print("\n====================================================")
    print(f" Socratic-EduAgent 已启动: {url}")
    print(f" 当前默认模型: {orchestrator.llm.model} ({orchestrator.llm.base_url})")
    print(
        f" 模式状态: {'DeepSeek 实时连接已就绪' if not orchestrator.llm.is_demo else '网页端可输入 API Key 或直接体验内置演示模式'}"
    )
    print("====================================================\n")

    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在关闭服务...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
