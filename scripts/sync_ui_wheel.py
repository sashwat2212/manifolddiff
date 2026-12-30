#!/usr/bin/env python3
"""Sync stripped ui/dist/ static assets into src/manifolddiff/_atlas_ui/ for packaging."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Final

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
DEFAULT_SRC_DIR: Final[Path] = REPO_ROOT / "ui" / "dist"
DEFAULT_DEST_DIR: Final[Path] = REPO_ROOT / "src" / "manifolddiff" / "_atlas_ui"
MAX_WHEEL_UI_BYTES: Final[int] = 1_500_000  # strictly < 1.5 MB uncompressed
ALLOWED_ROOT_FILES: Final[tuple[str, ...]] = ("index.html", "theme-init.js")
EXCLUDED_NAMES: Final[frozenset[str]] = frozenset(
    {"data", "og-card.png", "_headers", "cf-analytics.js"}
)


def _sha256_bytes(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _collect_asset_files(src_dir: Path) -> dict[str, Path]:
    assets_dir = src_dir / "assets"
    if not assets_dir.is_dir() or assets_dir.is_symlink():
        msg = f"Missing required UI assets directory: {assets_dir}"
        raise SystemExit(msg)

    resolved_assets = assets_dir.resolve(strict=True)
    asset_files: dict[str, Path] = {}
    has_js = False
    for entry in sorted(assets_dir.rglob("*")):
        if entry.is_symlink():
            msg = f"Refusing symlink inside UI assets directory: {entry}"
            raise SystemExit(msg)
        if not entry.is_file():
            continue
        if not entry.resolve(strict=True).is_relative_to(resolved_assets):
            msg = f"UI asset escapes assets directory: {entry}"
            raise SystemExit(msg)
        rel_posix = entry.relative_to(src_dir).as_posix()
        if rel_posix.split("/", 1)[0] in EXCLUDED_NAMES or entry.name in EXCLUDED_NAMES:
            continue
        asset_files[rel_posix] = entry
        if entry.suffix.lower() == ".js":
            has_js = True

    if not has_js:
        msg = f"UI assets directory {assets_dir} contains no JavaScript bundle (.js)."
        raise SystemExit(msg)
    return asset_files


def _collect_stripped_files(src_dir: Path) -> dict[str, Path]:
    if not src_dir.is_dir():
        msg = f"UI build directory not found: {src_dir}. Run `npm --prefix ui run build` first."
        raise SystemExit(msg)

    collected: dict[str, Path] = {}
    for root_name in ALLOWED_ROOT_FILES:
        candidate = src_dir / root_name
        if not candidate.is_file() or candidate.is_symlink():
            msg = f"Missing required UI build file (or symlink rejected): {candidate}"
            raise SystemExit(msg)
        collected[root_name] = candidate

    collected.update(_collect_asset_files(src_dir))
    return collected


def sync_ui_wheel(
    src_dir: Path = DEFAULT_SRC_DIR,
    dest_dir: Path = DEFAULT_DEST_DIR,
    *,
    check: bool = False,
    max_bytes: int = MAX_WHEEL_UI_BYTES,
) -> tuple[int, int]:
    """Copy or verify stripped UI assets from ``src_dir`` to ``dest_dir``.

    Excludes ``data/``, ``og-card.png``, ``_headers``, and ``cf-analytics.js``,
    and fails if the uncompressed total is ``>= max_bytes`` (default 1.5 MB).
    """
    files = _collect_stripped_files(src_dir)
    total_bytes = sum(path.stat().st_size for path in files.values())
    if total_bytes >= max_bytes:
        msg = (
            f"Stripped Atlas UI bundle is {total_bytes} bytes "
            f"(>= {max_bytes} byte limit for PyPI wheel packaging)."
        )
        raise SystemExit(msg)

    if check:
        if not dest_dir.is_dir():
            msg = f"Packaged UI directory missing: {dest_dir}. Run `scripts/sync_ui_wheel.py`."
            raise SystemExit(msg)
        existing = sorted(
            p.relative_to(dest_dir).as_posix() for p in dest_dir.rglob("*") if p.is_file()
        )
        expected = sorted(files)
        if existing != expected:
            msg = (
                f"Packaged UI directory {dest_dir} is out of sync with {src_dir}.\n"
                f"  Expected: {expected}\n"
                f"  Found:    {existing}"
            )
            raise SystemExit(msg)
        for rel_posix in expected:
            src_hash = _sha256_bytes(files[rel_posix])
            dest_hash = _sha256_bytes(dest_dir / rel_posix)
            if src_hash != dest_hash:
                msg = f"Packaged UI file drifted: {rel_posix} ({dest_hash} != {src_hash})"
                raise SystemExit(msg)
        return len(expected), total_bytes

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for rel_posix, src_file in sorted(files.items()):
        target = dest_dir / rel_posix
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, target)

    return len(files), total_bytes


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync stripped ui/dist/ assets into src/manifolddiff/_atlas_ui/."
    )
    parser.add_argument("--src", type=Path, default=DEFAULT_SRC_DIR, help="Path to ui/dist/")
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DEST_DIR,
        help="Path to src/manifolddiff/_atlas_ui/",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify destination matches stripped source without writing.",
    )
    args = parser.parse_args()
    count, total_bytes = sync_ui_wheel(args.src, args.dest, check=args.check)
    action = "Verified" if args.check else "Synced"
    print(f"{action} {count} UI assets ({total_bytes} bytes) at {args.dest}")


if __name__ == "__main__":
    main()
