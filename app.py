"""Lightweight standard-library web UI server for the HR Policy Assistant.

Run with:
    python app.py
Then open http://127.0.0.1:8000 in your browser.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from assistant import answer
from assistant.qa import _llm_enabled, handbook_path

ROOT = Path(__file__).resolve().parent
INDEX_FILE = ROOT / "web" / "index.html"


def build_ask_response(question: str) -> dict:
    """Run the assistant on one question and attach response latency in ms."""
    t0 = time.perf_counter()
    result = answer(question)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "answer": result["answer"],
        "section": result["section"],
        "elapsed_ms": elapsed_ms,
    }


def build_health_response() -> dict:
    """Return active handbook filename and execution mode for the UI header."""
    hb = handbook_path()
    mode = "LLM + Hybrid RAG" if _llm_enabled() else "Deterministic Hybrid RAG"
    return {
        "status": "ok",
        "handbook": hb.name if hb.exists() else "missing",
        "mode": mode,
    }


class AssistantHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the single-page UI and JSON QA API."""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            if not INDEX_FILE.exists():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "web/index.html not found"})
                return
            html = INDEX_FILE.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, build_health_response())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
            return

        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        if not isinstance(data, dict) or "question" not in data:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing 'question' field"})
            return

        try:
            payload = build_ask_response(str(data["question"]))
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.OK, payload)

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean unless debugging
        return


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the HR Policy Assistant web UI")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")
    ap.add_argument(
        "--no-llm",
        action="store_true",
        help="Force deterministic hybrid RAG mode even if local Ollama is running",
    )
    args = ap.parse_args()
    if args.no_llm:
        os.environ["LLM_DISABLE"] = "1"

    server = ThreadingHTTPServer((args.host, args.port), AssistantHandler)
    print(f"HR Policy Assistant UI running at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
