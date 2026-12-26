"""Minimal local web server for previewing, applying, and undoing folder sorts.

Uses Python standard library only. Binds to 127.0.0.1.
Defaults to sample_data/ and allows switching input/output folders safely from the UI.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from sample_data import generate_sample_dataset
from sorter import (
    PreviewRequiredError,
    SorterError,
    StalePreviewError,
    UndoError,
    apply_plan,
    build_preview,
    list_history,
    undo_run,
    validate_directories,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"
DEFAULT_SOURCE = BASE_DIR / "sample_data" / "messy_input"
DEFAULT_OUTPUT = BASE_DIR / "sample_data" / "output"
MAX_BODY_BYTES = 65_536


def _pick_folder_native(kind: str) -> str | None:
    """Open an OS-native folder picker safely in a subprocess (never on server threads)."""
    prompt = "Select Input Folder (read-only)" if kind == "input" else "Select Output Folder (copy-only)"
    try:
        if sys.platform == "darwin":
            script = f'POSIX path of (choose folder with prompt "{prompt}")'
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if result.returncode != 0:
                return None
            chosen = result.stdout.strip()
            return chosen or None

        if sys.platform == "win32":
            ps_script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                f"$d.Description = '{prompt}'; "
                "$d.ShowNewFolderButton = $true; "
                "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) "
                "{ Write-Output $d.SelectedPath }"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if result.returncode != 0:
                return None
            chosen = result.stdout.strip()
            return chosen or None

        tk_code = (
            "import tkinter as tk; from tkinter import filedialog; "
            "r = tk.Tk(); r.withdraw(); "
            f"p = filedialog.askdirectory(title='{prompt}'); "
            "print(p or ''); r.destroy()"
        )
        result = subprocess.run(
            [sys.executable, "-c", tk_code],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if result.returncode != 0:
            raise SorterError("Native folder picker is unavailable. Paste or type the folder path instead.")
        chosen = result.stdout.strip()
        return chosen or None
    except FileNotFoundError as exc:
        raise SorterError("Native folder picker is unavailable. Paste or type the folder path instead.") from exc
    except subprocess.TimeoutExpired as exc:
        raise SorterError("Folder picker timed out.") from exc


def create_handler(source_dir: Path, output_dir: Path):
    state_lock = threading.Lock()
    state = {
        "source_dir": Path(source_dir).resolve(),
        "output_dir": Path(output_dir).resolve(),
    }
    default_src = Path(source_dir).resolve()
    default_out = Path(output_dir).resolve()

    def get_dirs() -> tuple[Path, Path]:
        with state_lock:
            return state["source_dir"], state["output_dir"]

    def build_status() -> dict[str, Any]:
        src, out = get_dirs()
        runs = list_history(out)
        active_runs = sum(1 for r in runs if r.get("status") == "active")
        return {
            "source_dir": str(src),
            "output_dir": str(out),
            "default_source_dir": str(default_src),
            "default_output_dir": str(default_out),
            "using_sample_data": src == default_src and out == default_out,
            "source_exists": src.is_dir(),
            "total_runs": len(runs),
            "active_runs": active_runs,
            "copy_only": True,
            "never_delete": True,
        }

    class FolderSorterHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            sys.stdout.write(f"[http] {self.address_string()} - {format % args}\n")

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise SorterError("Invalid Content-Length header.") from exc
            if length < 0 or length > MAX_BODY_BYTES:
                raise SorterError("Request body is too large or invalid.")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise SorterError("Request body must be valid JSON.") from exc
            if not isinstance(data, dict):
                raise SorterError("Request JSON must be an object.")
            return data

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            if path in {"/", "/index.html"}:
                if not STATIC_INDEX.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "UI template missing."})
                    return
                html = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/status":
                self._send_json(HTTPStatus.OK, build_status())
                return

            if path == "/api/history":
                _, out = get_dirs()
                self._send_json(HTTPStatus.OK, {"runs": list_history(out)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0]
            try:
                body = self._read_json_body()
                if path == "/api/set-directories":
                    raw_src = body.get("source_dir")
                    raw_out = body.get("output_dir")
                    if not isinstance(raw_src, str) or not raw_src.strip():
                        raise SorterError("Input folder path is required.")
                    if not isinstance(raw_out, str) or not raw_out.strip():
                        raise SorterError("Output folder path is required.")
                    candidate_src = Path(raw_src.strip()).expanduser()
                    candidate_out = Path(raw_out.strip()).expanduser()
                    validated_src, validated_out = validate_directories(candidate_src, candidate_out)
                    with state_lock:
                        state["source_dir"] = validated_src
                        state["output_dir"] = validated_out
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": build_status(),
                            "runs": list_history(validated_out),
                        },
                    )
                    return

                if path == "/api/browse-directory":
                    kind = body.get("kind", "input")
                    if kind not in {"input", "output"}:
                        raise SorterError("kind must be 'input' or 'output'.")
                    selected = _pick_folder_native(kind)
                    self._send_json(
                        HTTPStatus.OK,
                        {"path": selected, "cancelled": selected is None},
                    )
                    return

                if path == "/api/preview":
                    src, out = get_dirs()
                    plan = build_preview(src, out)
                    self._send_json(HTTPStatus.OK, plan)
                    return

                if path == "/api/apply":
                    src, out = get_dirs()
                    token = body.get("preview_token")
                    manifest = apply_plan(src, out, token)
                    self._send_json(HTTPStatus.OK, {"manifest": manifest})
                    return

                if path == "/api/undo":
                    _, out = get_dirs()
                    run_id = body.get("run_id")
                    if not isinstance(run_id, str):
                        raise UndoError("run_id must be a string.")
                    manifest = undo_run(out, run_id)
                    self._send_json(HTTPStatus.OK, {"manifest": manifest})
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Endpoint not found."})
            except PreviewRequiredError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except StalePreviewError as exc:
                self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
            except UndoError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except SorterError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover - defensive fallback
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Unexpected error: {exc}"})

    return FolderSorterHandler


def make_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    source_dir: Path = DEFAULT_SOURCE,
    output_dir: Path = DEFAULT_OUTPUT,
) -> ThreadingHTTPServer:
    handler = create_handler(source_dir, output_dir)
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local CV Folder Sorter web UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    parser.add_argument("--open-browser", action="store_true", help="Open the UI in your default browser")
    args = parser.parse_args()

    generate_sample_dataset(DEFAULT_SOURCE)
    server = make_server(host=args.host, port=args.port)
    url = f"http://{args.host}:{args.port}"
    print(f"CV Folder Sorter running at {url}")
    print(f"Default input (read-only): {DEFAULT_SOURCE}")
    print(f"Default output (copy-only): {DEFAULT_OUTPUT}")
    print("Press Ctrl+C to stop.")
    if args.open_browser:
        timer = threading.Timer(0.6, lambda: webbrowser.open(url))
        timer.daemon = True
        timer.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
