"""Tests for the local loopback 3D Atlas viewer, CLI flags, and UI wheel sync script."""

from __future__ import annotations

import errno
import importlib.util
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import pytest
from typer.testing import CliRunner

from manifolddiff.api import run_demo_study
from manifolddiff.cli import app
from manifolddiff.io import build_atlas_bundle, write_report_parquet

if TYPE_CHECKING:
    from types import ModuleType

_runner = CliRunner()
_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_sync_script() -> ModuleType:
    script_path = _REPO_ROOT / "scripts" / "sync_ui_wheel.py"
    spec = importlib.util.spec_from_file_location("sync_ui_wheel", script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_fake_ui_root(base: Path) -> Path:
    ui_root = base / "ui_root"
    assets_dir = ui_root / "assets"
    assets_dir.mkdir(parents=True)
    (ui_root / "index.html").write_text(
        "<!doctype html><html><head></head><body><div id='root'></div></body></html>\n",
        encoding="utf-8",
    )
    (ui_root / "theme-init.js").write_text(
        "document.documentElement.dataset.theme = 'dark';\n",
        encoding="utf-8",
    )
    (assets_dir / "index-abc123.js").write_text("console.log('atlas');\n", encoding="utf-8")
    (assets_dir / "index-abc123.css").write_text("body { margin: 0; }\n", encoding="utf-8")
    # Present only in unstripped dev dist/ — must never be served directly.
    (ui_root / "_headers").write_text("/*\n  X-Frame-Options: DENY\n", encoding="utf-8")
    (ui_root / "og-card.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    return ui_root


def _make_raw_report_dir(base: Path) -> tuple[Path, str]:
    report = run_demo_study("rich-vs-lazy", probes=4, samples=6, seed=42)
    report_dir = base / "raw_report"
    write_report_parquet(report, report_dir)
    return report_dir, report.study_id


def _headers_dict(headers: tuple[tuple[str, str], ...]) -> dict[str, str]:
    return {k.lower(): v for k, v in headers}


def test_resolve_local_request_prebuilt_atlas_and_security_headers(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import (  # noqa: PLC0415
        prepare_atlas_data_root,
        resolve_local_request,
    )

    ui_root = _make_fake_ui_root(tmp_path)
    raw_dir, study_id = _make_raw_report_dir(tmp_path)
    atlas_dir = tmp_path / "atlas_prebuilt"
    build_atlas_bundle([raw_dir], atlas_dir)

    with prepare_atlas_data_root(atlas_dir) as data_root:
        assert data_root == atlas_dir

        # GET / -> 200 HTML + strict CSP + nosniff
        root = resolve_local_request("GET", "/", ui_root=ui_root, data_root=data_root)
        assert root.status == 200
        hdrs = _headers_dict(root.headers)
        assert hdrs["content-type"] == "text/html; charset=utf-8"
        assert hdrs["x-content-type-options"] == "nosniff"
        assert hdrs["x-frame-options"] == "DENY"
        assert hdrs["cache-control"] == "no-store"
        csp = hdrs["content-security-policy"]
        assert "default-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "base-uri 'self'" in csp
        assert "cloudflareinsights" not in csp
        assert "r2.dev" not in csp
        assert b"<div id='root'></div>" in root.body

        # HEAD / -> 200 with Content-Length matching GET body and empty body
        head = resolve_local_request("HEAD", "/", ui_root=ui_root, data_root=data_root)
        assert head.status == 200
        assert head.body == b""
        assert int(_headers_dict(head.headers)["content-length"]) == len(root.body)

        # SPA deep link and query string (only / and /atlas/* allowed)
        spa = resolve_local_request(
            "GET", "/atlas/qwen?study=rich-vs-lazy", ui_root=ui_root, data_root=data_root
        )
        assert spa.status == 200
        assert b"<div id='root'></div>" in spa.body

        # Static UI assets with explicit MIME types
        theme_js = resolve_local_request(
            "GET", "/theme-init.js", ui_root=ui_root, data_root=data_root
        )
        assert theme_js.status == 200
        assert _headers_dict(theme_js.headers)["content-type"] == "text/javascript; charset=utf-8"

        app_js = resolve_local_request(
            "GET", "/assets/index-abc123.js", ui_root=ui_root, data_root=data_root
        )
        assert app_js.status == 200
        assert _headers_dict(app_js.headers)["content-type"] == "text/javascript; charset=utf-8"

        app_css = resolve_local_request(
            "GET", "/assets/index-abc123.css", ui_root=ui_root, data_root=data_root
        )
        assert app_css.status == 200
        assert _headers_dict(app_css.headers)["content-type"] == "text/css; charset=utf-8"

        assert study_id


def test_resolve_local_request_data_analytics_and_methods(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import (  # noqa: PLC0415
        prepare_atlas_data_root,
        resolve_local_request,
    )

    ui_root = _make_fake_ui_root(tmp_path)
    raw_dir, study_id = _make_raw_report_dir(tmp_path)
    atlas_dir = tmp_path / "atlas_data_methods"
    build_atlas_bundle([raw_dir], atlas_dir)

    with prepare_atlas_data_root(atlas_dir) as data_root:
        # GET /data/manifest.json -> 200 JSON
        manifest_resp = resolve_local_request(
            "GET", "/data/manifest.json", ui_root=ui_root, data_root=data_root
        )
        assert manifest_resp.status == 200
        assert _headers_dict(manifest_resp.headers)["content-type"] == (
            "application/json; charset=utf-8"
        )
        manifest_json = json.loads(manifest_resp.body.decode("utf-8"))
        assert manifest_json["study_count"] == 1
        assert manifest_json["studies"][0]["study_id"] == study_id

        # Parquet and mesh binary MIME types
        pq_resp = resolve_local_request(
            "GET",
            f"/data/{study_id}/layers.parquet",
            ui_root=ui_root,
            data_root=data_root,
        )
        assert pq_resp.status == 200
        assert _headers_dict(pq_resp.headers)["content-type"] == "application/vnd.apache.parquet"
        assert len(pq_resp.body) > 0

        mesh_resp = resolve_local_request(
            "GET",
            f"/data/{study_id}/mesh.bin",
            ui_root=ui_root,
            data_root=data_root,
        )
        assert mesh_resp.status == 200
        assert _headers_dict(mesh_resp.headers)["content-type"] == "application/octet-stream"
        assert mesh_resp.body.startswith(b"MDIF")

        # GET /cf-analytics.js -> 204 with text/javascript; charset=utf-8 so nosniff stays quiet
        analytics = resolve_local_request(
            "GET", "/cf-analytics.js", ui_root=ui_root, data_root=data_root
        )
        assert analytics.status == 204
        assert analytics.body == b""
        analytics_hdrs = _headers_dict(analytics.headers)
        assert analytics_hdrs["content-type"] == "text/javascript; charset=utf-8"
        assert analytics_hdrs["x-content-type-options"] == "nosniff"
        assert "content-length" not in analytics_hdrs

        # GET /favicon.ico -> 204 empty
        favicon = resolve_local_request("GET", "/favicon.ico", ui_root=ui_root, data_root=data_root)
        assert favicon.status == 204
        assert favicon.body == b""

        # GET /data/leaderboard.json -> 204 when absent (avoids browser 404 console error),
        # 200 application/json when present
        lb_absent = resolve_local_request(
            "GET", "/data/leaderboard.json", ui_root=ui_root, data_root=data_root
        )
        assert lb_absent.status == 204
        assert lb_absent.body == b""
        lb_absent_hdrs = _headers_dict(lb_absent.headers)
        assert lb_absent_hdrs["content-type"] == "application/json; charset=utf-8"
        assert lb_absent_hdrs["x-content-type-options"] == "nosniff"
        assert "content-length" not in lb_absent_hdrs

        lb_payload = json.dumps({"schema_version": "1.0.0", "entries": []})
        (data_root / "leaderboard.json").write_text(lb_payload, encoding="utf-8")
        lb_present = resolve_local_request(
            "GET", "/data/leaderboard.json", ui_root=ui_root, data_root=data_root
        )
        assert lb_present.status == 200
        assert _headers_dict(lb_present.headers)["content-type"] == (
            "application/json; charset=utf-8"
        )
        assert json.loads(lb_present.body.decode("utf-8")) == {
            "schema_version": "1.0.0",
            "entries": [],
        }
        (data_root / "leaderboard.json").unlink()

        # POST / -> 405 Method Not Allowed
        for bad_method in ("POST", "PUT", "DELETE", "PATCH"):
            disallowed = resolve_local_request(
                bad_method, "/", ui_root=ui_root, data_root=data_root
            )
            assert disallowed.status == 405
            disallowed_hdrs = _headers_dict(disallowed.headers)
            assert disallowed_hdrs["allow"] == "GET, HEAD"
            assert disallowed_hdrs["x-content-type-options"] == "nosniff"


def test_resolve_local_request_blocks_traversal_and_missing_assets(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import (  # noqa: PLC0415
        prepare_atlas_data_root,
        resolve_local_request,
    )

    ui_root = _make_fake_ui_root(tmp_path)
    raw_dir, _ = _make_raw_report_dir(tmp_path)
    atlas_dir = tmp_path / "atlas_prebuilt_guard"
    build_atlas_bundle([raw_dir], atlas_dir)

    with prepare_atlas_data_root(atlas_dir) as data_root:
        # Path traversal, dot-segment & smuggling guards -> 403/404, never 200
        for bad_path in (
            "/data/%2e%2e/%2e%2e/etc/passwd",
            "/data/..%2f..%2fetc/passwd",
            "/data/%252e%252e/%252e%252e/etc/passwd",
            "/data/foo%5cbar",
            "/data/manifest.json%00.png",
            "/assets/%2e%2e/index.html",
            "/%2e%2e/secret.txt",
            "/./_headers",
            "/%2e/_headers",
            "/%252e/_headers",
            "/./og-card.png",
            "/./data/missing",
            "/./assets/missing",
        ):
            blocked = resolve_local_request("GET", bad_path, ui_root=ui_root, data_root=data_root)
            assert blocked.status in (403, 404), f"{bad_path} returned {blocked.status}"
            assert b"root:" not in blocked.body
            assert b"X-Frame-Options" not in blocked.body

        # Missing /data/*, assets, and unknown routes -> 404 (never SPA HTML fallback)
        for missing_path in (
            "/data/missing.parquet",
            "/data/",
            "/data",
            "/assets/missing.js",
            "/atlas/missing.json",
            "/missing.json",
            "/_headers",
            "/og-card.png",
            "/nonexistent",
            "/foo/bar",
            "/admin",
        ):
            missing = resolve_local_request(
                "GET", missing_path, ui_root=ui_root, data_root=data_root
            )
            assert missing.status == 404, f"{missing_path} returned {missing.status}"
            assert b"<!doctype html>" not in missing.body.lower()


def test_resolve_local_request_blocks_symlink_escape(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import resolve_local_request  # noqa: PLC0415

    ui_root = _make_fake_ui_root(tmp_path)
    data_root = tmp_path / "data"
    data_root.mkdir()
    secret = tmp_path / "secret.json"
    secret.write_text('{"secret": true}\n', encoding="utf-8")
    escape_link = data_root / "escape.json"
    escape_link.symlink_to(secret)

    resp = resolve_local_request("GET", "/data/escape.json", ui_root=ui_root, data_root=data_root)
    assert resp.status in (403, 404)
    assert b"secret" not in resp.body


def test_prepare_atlas_data_root_auto_compiles_raw_report_and_cleans_up(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import (  # noqa: PLC0415
        prepare_atlas_data_root,
        resolve_local_request,
    )

    ui_root = _make_fake_ui_root(tmp_path)
    raw_dir, study_id = _make_raw_report_dir(tmp_path)
    assert not (raw_dir / "manifest.json").exists()

    with prepare_atlas_data_root(raw_dir) as temp_data_root:
        assert temp_data_root != raw_dir
        assert (temp_data_root / "manifest.json").is_file()
        assert (temp_data_root / study_id / "mesh.bin").is_file()

        root = resolve_local_request("GET", "/", ui_root=ui_root, data_root=temp_data_root)
        assert root.status == 200
        assert _headers_dict(root.headers)["x-content-type-options"] == "nosniff"
        assert "content-security-policy" in _headers_dict(root.headers)

        manifest_resp = resolve_local_request(
            "GET", "/data/manifest.json", ui_root=ui_root, data_root=temp_data_root
        )
        assert manifest_resp.status == 200
        payload = json.loads(manifest_resp.body.decode("utf-8"))
        assert payload["studies"][0]["study_id"] == study_id

    # TemporaryDirectory must be cleaned up when exiting context
    assert not temp_data_root.exists()


def test_prepare_atlas_data_root_errors_on_empty_dir(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import prepare_atlas_data_root  # noqa: PLC0415

    empty = tmp_path / "empty"
    empty.mkdir()
    with (
        pytest.raises(FileNotFoundError, match=r"manifest\.json"),
        prepare_atlas_data_root(empty),
    ):
        pass


def test_resolve_ui_root_explicit_and_missing(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import resolve_ui_root  # noqa: PLC0415

    ui_root = _make_fake_ui_root(tmp_path)
    assert resolve_ui_root(ui_root) == ui_root.resolve()

    bad_dir = tmp_path / "bad_ui"
    bad_dir.mkdir()
    with pytest.raises(FileNotFoundError, match=r"index\.html"):
        resolve_ui_root(bad_dir)


def test_serve_atlas_local_validates_port_and_binds_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from manifolddiff.io import local_viewer  # noqa: PLC0415

    ui_root = _make_fake_ui_root(tmp_path)
    raw_dir, _ = _make_raw_report_dir(tmp_path)

    with pytest.raises(ValueError, match="port"):
        local_viewer.serve_atlas_local(raw_dir, port=-1, open_browser=False, ui_root=ui_root)
    with pytest.raises(ValueError, match="port"):
        local_viewer.serve_atlas_local(raw_dir, port=70000, open_browser=False, ui_root=ui_root)

    bound_addrs: list[tuple[str, int]] = []
    opened_urls: list[str] = []

    class _FakeServer:
        server_address = ("127.0.0.1", 43210)
        daemon_threads = False
        allow_reuse_address = False

        def __init__(self, addr: tuple[str, int], _handler: type[Any]) -> None:
            bound_addrs.append(addr)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def serve_forever(self) -> None:
            raise KeyboardInterrupt

    def _fake_open(url: str, new: int = 2) -> bool:  # noqa: ARG001
        opened_urls.append(url)
        return True

    monkeypatch.setattr(local_viewer, "ThreadingHTTPServer", _FakeServer)
    monkeypatch.setattr(local_viewer.webbrowser, "open", _fake_open)

    local_viewer.serve_atlas_local(raw_dir, port=0, open_browser=True, ui_root=ui_root)
    assert bound_addrs == [("127.0.0.1", 0)]
    assert opened_urls == ["http://127.0.0.1:43210/"]


def test_cli_serve_and_diff_open_flags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from manifolddiff import cli  # noqa: PLC0415

    calls: list[tuple[Path, int, bool]] = []

    def _fake_serve(report_dir: Path, *, port: int = 0, open_browser: bool = True) -> None:
        calls.append((report_dir, port, open_browser))

    monkeypatch.setattr(cli, "serve_atlas_local", _fake_serve)

    report_dir = tmp_path / "serve-target"
    report_dir.mkdir()

    # 1. manifolddiff serve <dir> --port 8123 --no-browser
    serve_res = _runner.invoke(app, ["serve", str(report_dir), "--port", "8123", "--no-browser"])
    assert serve_res.exit_code == 0, serve_res.output
    assert calls == [(report_dir, 8123, False)]

    calls.clear()
    # 2. manifolddiff diff --open triggers viewer on success
    out_ok = tmp_path / "diff-open-ok"
    diff_ok = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--probes",
            "4",
            "--samples",
            "6",
            "--out",
            str(out_ok),
            "--open",
        ],
    )
    assert diff_ok.exit_code == 0, diff_ok.output
    assert calls == [(out_ok, 0, True)]

    calls.clear()
    # 3. manifolddiff diff --open skipped cleanly when --fail-on-msa-distance triggers exit code 2
    out_fail = tmp_path / "diff-open-fail"
    diff_fail = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--probes",
            "4",
            "--samples",
            "6",
            "--out",
            str(out_fail),
            "--open",
            "--fail-on-msa-distance",
            "0.01",
        ],
    )
    assert diff_fail.exit_code == 2
    assert calls == []


def test_sync_ui_wheel_strips_forbidden_checks_drift_and_enforces_cap(tmp_path: Path) -> None:
    sync_mod = _load_sync_script()
    src = tmp_path / "dist"
    (src / "assets").mkdir(parents=True)
    (src / "data").mkdir(parents=True)
    (src / "index.html").write_text("<html></html>\n", encoding="utf-8")
    (src / "theme-init.js").write_text("console.log(1);\n", encoding="utf-8")
    (src / "assets" / "app-123.js").write_text("export default 1;\n", encoding="utf-8")
    (src / "assets" / "app-123.css").write_text("body{}\n", encoding="utf-8")
    # Forbidden assets that must be excluded from the wheel bundle
    (src / "data" / "manifest.json").write_text("{}\n", encoding="utf-8")
    (src / "og-card.png").write_bytes(b"\x89PNG")
    (src / "_headers").write_text("/*\n", encoding="utf-8")
    (src / "cf-analytics.js").write_text("console.log('cf');\n", encoding="utf-8")

    dest = tmp_path / "_atlas_ui"
    count, total_bytes = sync_mod.sync_ui_wheel(src, dest, check=False)
    assert count == 4
    assert total_bytes < sync_mod.MAX_WHEEL_UI_BYTES

    rel_files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert rel_files == [
        "assets/app-123.css",
        "assets/app-123.js",
        "index.html",
        "theme-init.js",
    ]
    assert sync_mod.sync_ui_wheel(src, dest, check=True) == (4, total_bytes)

    # Drift detection: extra unexpected file fails --check
    (dest / "og-card.png").write_bytes(b"stale")
    with pytest.raises(SystemExit):
        sync_mod.sync_ui_wheel(src, dest, check=True)

    # Size cap enforcement (< 1.5 MB uncompressed)
    big_src = tmp_path / "big_dist"
    (big_src / "assets").mkdir(parents=True)
    (big_src / "index.html").write_text("<html></html>\n", encoding="utf-8")
    (big_src / "theme-init.js").write_text(";\n", encoding="utf-8")
    (big_src / "assets" / "huge.js").write_bytes(b"x" * sync_mod.MAX_WHEEL_UI_BYTES)
    with pytest.raises(SystemExit):
        sync_mod.sync_ui_wheel(big_src, tmp_path / "big_dest", check=False)


def test_live_loopback_server_smoke(tmp_path: Path) -> None:
    from manifolddiff.io.local_viewer import local_atlas_server  # noqa: PLC0415

    ui_root = _make_fake_ui_root(tmp_path)
    raw_dir, study_id = _make_raw_report_dir(tmp_path)

    try:
        cm = local_atlas_server(raw_dir, port=0, ui_root=ui_root)
        server, base_url = cm.__enter__()
    except PermissionError as exc:
        if exc.errno == errno.EPERM:
            pytest.skip("Loopback TCP bind blocked by sandbox (EPERM)")
        raise

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        try:
            with urllib.request.urlopen(f"{base_url}", timeout=5) as resp:  # noqa: S310
                assert resp.status == 200
                assert resp.headers.get("X-Content-Type-Options") == "nosniff"
                assert "Content-Security-Policy" in resp.headers
                assert b"<div id='root'></div>" in resp.read()
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, PermissionError) and exc.reason.errno == errno.EPERM:
                pytest.skip("Loopback TCP connect blocked by sandbox (EPERM)")
            raise

        with urllib.request.urlopen(f"{base_url}data/manifest.json", timeout=5) as resp:  # noqa: S310
            assert resp.status == 200
            payload = json.loads(resp.read().decode("utf-8"))
            assert payload["studies"][0]["study_id"] == study_id

        with urllib.request.urlopen(f"{base_url}cf-analytics.js", timeout=5) as resp:  # noqa: S310
            assert resp.status == 204
            assert resp.headers.get("Content-Type") == "text/javascript; charset=utf-8"

        post_req = urllib.request.Request(f"{base_url}", method="POST", data=b"{}")  # noqa: S310
        with pytest.raises(urllib.error.HTTPError) as err_info:
            urllib.request.urlopen(post_req, timeout=5)  # noqa: S310
        assert err_info.value.code == 405
        assert server.server_address[0] == "127.0.0.1"
    finally:
        server.shutdown()
        thread.join(timeout=5)
        cm.__exit__(None, None, None)
