"""Loopback-only HTTP server for browsing ManifoldDiff 3D Atlas bundles locally."""

from __future__ import annotations

import contextlib
import importlib.resources
import mimetypes
import tempfile
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final
from urllib.parse import unquote, urlsplit

from rich.console import Console

from manifolddiff.io.atlas_builder import build_atlas_bundle

if TYPE_CHECKING:
    from collections.abc import Generator

LOCAL_ATLAS_CSP: Final[str] = (
    "default-src 'self'; "
    "script-src 'self' blob: 'wasm-unsafe-eval' https://cdn.jsdelivr.net; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' https://cdn.jsdelivr.net https://extensions.duckdb.org; "
    "worker-src 'self' blob:; "
    "frame-ancestors 'none'; "
    "base-uri 'self';"
)

_EXPLICIT_MIME_TYPES: Final[dict[str, str]] = {
    ".bin": "application/octet-stream",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".ico": "image/x-icon",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".parquet": "application/vnd.apache.parquet",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".txt": "text/plain; charset=utf-8",
    ".wasm": "application/wasm",
}

_BLOCKED_UI_FILES: Final[frozenset[str]] = frozenset({"_headers", "og-card.png"})
_console = Console()


@dataclass(frozen=True, slots=True)
class LocalResponse:
    """Pure-Python HTTP response produced by :func:`resolve_local_request`."""

    status: int
    headers: tuple[tuple[str, str], ...]
    body: bytes


def _mime_type_for(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _EXPLICIT_MIME_TYPES:
        return _EXPLICIT_MIME_TYPES[suffix]
    guessed, _ = mimetypes.guess_type(path.name)
    return guessed or "application/octet-stream"


def _build_headers(
    content_type: str,
    *,
    content_length: int | None,
    extra: tuple[tuple[str, str], ...] = (),
) -> tuple[tuple[str, str], ...]:
    headers: list[tuple[str, str]] = [
        ("Content-Type", content_type),
        ("X-Content-Type-Options", "nosniff"),
        ("X-Frame-Options", "DENY"),
        ("Referrer-Policy", "strict-origin-when-cross-origin"),
        ("Content-Security-Policy", LOCAL_ATLAS_CSP),
        ("Cache-Control", "no-store"),
    ]
    headers.extend(extra)
    if content_length is not None:
        headers.append(("Content-Length", str(content_length)))
    return tuple(headers)


def _error_response(
    status: int,
    message: str,
    *,
    head_only: bool = False,
    extra_headers: tuple[tuple[str, str], ...] = (),
) -> LocalResponse:
    payload = f"{status} {message}\n".encode()
    headers = _build_headers(
        "text/plain; charset=utf-8",
        content_length=len(payload),
        extra=extra_headers,
    )
    return LocalResponse(status=status, headers=headers, body=b"" if head_only else payload)


def _file_response(path: Path, *, head_only: bool) -> LocalResponse:
    data = path.read_bytes()
    headers = _build_headers(_mime_type_for(path), content_length=len(data))
    return LocalResponse(status=200, headers=headers, body=b"" if head_only else data)


def _contains_unsafe_path(decoded: str, double_decoded: str) -> bool:
    if not decoded.startswith("/"):
        return True
    if any(ch in decoded or ch in double_decoded for ch in ("\x00", "\\", "\r", "\n")):
        return True
    if any(part in (".", "..") for part in decoded.split("/")):
        return True
    return any(part in (".", "..") for part in double_decoded.split("/"))


def _safe_resolve_child(root: Path, rel_posix: str) -> tuple[Path | None, bool]:
    """Resolve ``rel_posix`` strictly inside ``root``.

    Returns ``(resolved_path, blocked)`` where ``blocked=True`` indicates a
    traversal or symlink-escape attempt (HTTP 403), and ``(None, False)`` means
    the target is missing or not a regular file (HTTP 404).
    """
    if not rel_posix or rel_posix.startswith("/") or "\x00" in rel_posix or "\\" in rel_posix:
        return None, True

    pure = PurePosixPath(rel_posix)
    if pure.is_absolute() or ".." in pure.parts:
        return None, True

    resolved_root = root.resolve(strict=False)
    candidate = (resolved_root / rel_posix).resolve(strict=False)
    if not candidate.is_relative_to(resolved_root):
        return None, True
    if not candidate.is_file():
        return None, False
    return candidate, False


def _serve_jailed_static(root: Path, rel_posix: str, *, head_only: bool) -> LocalResponse:
    if not rel_posix:
        return _error_response(404, "Not Found", head_only=head_only)
    target, blocked = _safe_resolve_child(root, rel_posix)
    if blocked:
        return _error_response(403, "Forbidden", head_only=head_only)
    if target is None:
        return _error_response(404, "Not Found", head_only=head_only)
    return _file_response(target, head_only=head_only)


def _resolve_ui_or_spa(decoded: str, *, ui_root: Path, head_only: bool) -> LocalResponse:
    if decoded == "/":
        return _serve_jailed_static(ui_root, "index.html", head_only=head_only)

    rel_ui = decoded.lstrip("/")
    if rel_ui in _BLOCKED_UI_FILES:
        return _error_response(404, "Not Found", head_only=head_only)

    target, blocked = _safe_resolve_child(ui_root, rel_ui)
    if blocked:
        return _error_response(403, "Forbidden", head_only=head_only)
    if target is not None:
        return _file_response(target, head_only=head_only)
    if (decoded == "/atlas" or decoded.startswith("/atlas/")) and not PurePosixPath(rel_ui).suffix:
        return _serve_jailed_static(ui_root, "index.html", head_only=head_only)
    return _error_response(404, "Not Found", head_only=head_only)


def resolve_local_request(
    method: str,
    raw_path: str,
    *,
    ui_root: Path,
    data_root: Path,
) -> LocalResponse:
    """Resolve one HTTP request strictly against ``ui_root`` and ``data_root``."""
    upper_method = method.upper()
    if upper_method not in ("GET", "HEAD"):
        return _error_response(
            405,
            "Method Not Allowed",
            extra_headers=(("Allow", "GET, HEAD"),),
        )
    head_only = upper_method == "HEAD"

    url_path = urlsplit(raw_path).path
    decoded = unquote(url_path)
    double_decoded = unquote(decoded)
    if _contains_unsafe_path(decoded, double_decoded):
        return _error_response(403, "Forbidden", head_only=head_only)

    if decoded == "/cf-analytics.js":
        headers = _build_headers("text/javascript; charset=utf-8", content_length=None)
        return LocalResponse(status=204, headers=headers, body=b"")
    if decoded == "/favicon.ico":
        headers = _build_headers("image/x-icon", content_length=None)
        return LocalResponse(status=204, headers=headers, body=b"")

    for prefix, root in (("/data", data_root), ("/assets", ui_root / "assets")):
        if decoded == prefix or decoded.startswith(f"{prefix}/"):
            rel = decoded[len(prefix) + 1 :] if decoded.startswith(f"{prefix}/") else ""
            resp = _serve_jailed_static(root, rel, head_only=head_only)
            if prefix == "/data" and rel == "leaderboard.json" and resp.status == 404:  # noqa: PLR2004
                headers = _build_headers("application/json; charset=utf-8", content_length=None)
                resp = LocalResponse(status=204, headers=headers, body=b"")
            return resp

    return _resolve_ui_or_spa(decoded, ui_root=ui_root, head_only=head_only)


def resolve_ui_root(ui_root: Path | None = None) -> Path:
    """Locate the stripped 3D Atlas UI directory (packaged wheel or dev ``ui/dist``)."""
    if ui_root is not None:
        resolved = ui_root.resolve(strict=False)
        if not (resolved / "index.html").is_file():
            msg = f"UI root {ui_root} is missing index.html."
            raise FileNotFoundError(msg)
        return resolved

    pkg_candidate = importlib.resources.files("manifolddiff").joinpath("_atlas_ui")
    pkg_path = Path(str(pkg_candidate))
    if pkg_path.is_dir() and (pkg_path / "index.html").is_file():
        return pkg_path.resolve(strict=False)

    parents = Path(__file__).resolve().parents
    if len(parents) > 3:  # noqa: PLR2004
        dev_fallback = parents[3] / "ui" / "dist"
        if dev_fallback.is_dir() and (dev_fallback / "index.html").is_file():
            return dev_fallback

    msg = (
        "Bundled 3D Atlas UI assets (_atlas_ui/index.html) were not found, "
        "and dev fallback ui/dist/index.html is missing. Build the UI with "
        "`npm --prefix ui run build && python3 scripts/sync_ui_wheel.py`."
    )
    raise FileNotFoundError(msg)


@contextlib.contextmanager
def prepare_atlas_data_root(report_dir: Path) -> Generator[Path, None, None]:
    """Yield a serving data root for a prebuilt Atlas dir or raw diff report dir.

    When ``report_dir`` contains ``manifest.json``, it is yielded directly.
    When it contains ``layers.parquet``, it is compiled via
    :func:`~manifolddiff.io.atlas_builder.build_atlas_bundle` into a temporary
    directory that is removed automatically when the context exits.
    """
    if not report_dir.is_dir():
        msg = f"Report or Atlas directory not found: {report_dir}"
        raise FileNotFoundError(msg)

    if (report_dir / "manifest.json").is_file():
        yield report_dir
        return

    if (report_dir / "layers.parquet").is_file():
        with tempfile.TemporaryDirectory(prefix="manifolddiff-atlas-") as tmpdir:
            temp_out = Path(tmpdir)
            build_atlas_bundle([report_dir], temp_out)
            yield temp_out
        return

    msg = (
        f"Directory {report_dir} contains neither manifest.json (prebuilt Atlas bundle) "
        "nor layers.parquet (ManifoldDiff report directory)."
    )
    raise FileNotFoundError(msg)


class _AtlasRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    ui_root: Path
    data_root: Path

    def _dispatch(self) -> None:
        response = resolve_local_request(
            self.command,
            self.path,
            ui_root=self.ui_root,
            data_root=self.data_root,
        )
        self.send_response(response.status)
        for key, value in response.headers:
            self.send_header(key, value)
        self.end_headers()
        if response.body:
            self.wfile.write(response.body)

    def do_GET(self) -> None:
        """Handle HTTP GET requests."""
        self._dispatch()

    def do_HEAD(self) -> None:
        """Handle HTTP HEAD requests."""
        self._dispatch()

    def do_POST(self) -> None:
        """Reject HTTP POST requests with 405 Method Not Allowed."""
        self._dispatch()

    def do_PUT(self) -> None:
        """Reject HTTP PUT requests with 405 Method Not Allowed."""
        self._dispatch()

    def do_DELETE(self) -> None:
        """Reject HTTP DELETE requests with 405 Method Not Allowed."""
        self._dispatch()

    def do_PATCH(self) -> None:
        """Reject HTTP PATCH requests with 405 Method Not Allowed."""
        self._dispatch()

    def do_OPTIONS(self) -> None:
        """Reject HTTP OPTIONS requests with 405 Method Not Allowed."""
        self._dispatch()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002, ARG002
        return


def _make_handler_class(ui_root: Path, data_root: Path) -> type[BaseHTTPRequestHandler]:
    class _BoundAtlasRequestHandler(_AtlasRequestHandler):
        pass

    _BoundAtlasRequestHandler.ui_root = ui_root
    _BoundAtlasRequestHandler.data_root = data_root
    return _BoundAtlasRequestHandler


def _validate_port(port: int) -> None:
    if port < 0 or port > 65535:  # noqa: PLR2004
        msg = f"Invalid port {port}: must be in range 0..65535."
        raise ValueError(msg)


@contextlib.contextmanager
def local_atlas_server(
    report_dir: Path,
    *,
    port: int = 0,
    ui_root: Path | None = None,
) -> Generator[tuple[ThreadingHTTPServer, str], None, None]:
    """Create a loopback-only ``ThreadingHTTPServer`` serving ``report_dir``."""
    _validate_port(port)
    resolved_ui = resolve_ui_root(ui_root)

    with prepare_atlas_data_root(report_dir) as data_root:
        handler_cls = _make_handler_class(resolved_ui, data_root)
        server = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
        server.daemon_threads = True
        server.allow_reuse_address = True
        with server:
            bound_port = int(server.server_address[1])
            url = f"http://127.0.0.1:{bound_port}/"
            yield server, url


def serve_atlas_local(
    report_dir: Path,
    *,
    port: int = 0,
    open_browser: bool = True,
    ui_root: Path | None = None,
) -> None:
    """Serve a ManifoldDiff report or Atlas bundle on ``127.0.0.1`` until Ctrl+C."""
    _validate_port(port)
    resolved_ui = resolve_ui_root(ui_root)

    with prepare_atlas_data_root(report_dir) as data_root:
        handler_cls = _make_handler_class(resolved_ui, data_root)
        server = ThreadingHTTPServer(("127.0.0.1", port), handler_cls)
        server.daemon_threads = True
        server.allow_reuse_address = True
        with server:
            bound_port = int(server.server_address[1])
            url = f"http://127.0.0.1:{bound_port}/"
            _console.print(f"Serving ManifoldDiff 3D Atlas at {url} (Ctrl+C to stop)")
            if open_browser:
                webbrowser.open(url, new=2)
            with contextlib.suppress(KeyboardInterrupt):
                server.serve_forever()
