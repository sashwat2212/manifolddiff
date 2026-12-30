"""Build /data/leaderboard.json matching ui/src/types/atlas.ts and update SHA256SUMS.txt."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

from manifolddiff.io.schema import SCHEMA_VERSION

logger = logging.getLogger(__name__)

SAFE_STUDY_ID_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
VALID_FAMILIES: Final[frozenset[str]] = frozenset({"quantization", "lineage"})
_MIN_CORRELATION_SAMPLES: Final[int] = 2
_MAX_PCT: Final[float] = 100.0


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_study_id(study_id: str | None) -> str | None:
    if study_id is None:
        return None
    if ".." in study_id or not SAFE_STUDY_ID_RE.fullmatch(study_id):
        msg = f"Invalid study_id {study_id!r}: must match {SAFE_STUDY_ID_RE.pattern!r}."
        raise ValueError(msg)
    return study_id


def _require_finite(
    value: object,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        msg = f"Expected numeric field {name!r}, got {value!r}."
        raise TypeError(msg)
    num = float(value)
    if not math.isfinite(num):
        msg = f"Field {name!r} must be finite, got {value!r}."
        raise ValueError(msg)
    if lo is not None and num < lo:
        msg = f"Field {name!r} must be >= {lo}, got {num}."
        raise ValueError(msg)
    if hi is not None and num > hi:
        msg = f"Field {name!r} must be <= {hi}, got {num}."
        raise ValueError(msg)
    return num


def _optional_finite(
    value: object,
    name: str,
    *,
    lo: float | None = None,
    hi: float | None = None,
    strictly_positive: bool = False,
) -> float | None:
    if value is None:
        return None
    num = _require_finite(value, name, lo=lo, hi=hi)
    if strictly_positive and num <= 0.0:
        msg = f"Field {name!r} must be > 0, got {num}."
        raise ValueError(msg)
    return num


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * n
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and indexed[end][1] == indexed[idx][1]:
            end += 1
        avg_rank = 0.5 * (float(idx + 1) + float(end))
        for pos in range(idx, end):
            ranks[indexed[pos][0]] = avg_rank
        idx = end
    return ranks


def compute_pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute exact float64 Pearson correlation coefficient in ``[-1, 1]``."""
    if len(xs) != len(ys):
        msg = f"Pearson inputs must share length, got {len(xs)} and {len(ys)}."
        raise ValueError(msg)
    if len(xs) < _MIN_CORRELATION_SAMPLES:
        return None
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in zip(xs, ys, strict=True)):
        return None

    n = float(len(xs))
    mean_x = math.fsum(xs) / n
    mean_y = math.fsum(ys) / n
    dx = [x - mean_x for x in xs]
    dy = [y - mean_y for y in ys]
    var_x = math.fsum(a * a for a in dx)
    var_y = math.fsum(b * b for b in dy)
    if var_x <= 0.0 or var_y <= 0.0:
        return None
    cov = math.fsum(a * b for a, b in zip(dx, dy, strict=True))
    corr = cov / math.sqrt(var_x * var_y)
    return max(-1.0, min(1.0, corr))


def compute_spearman(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    """Compute exact float64 Spearman rank correlation with average-rank tie handling."""
    if len(xs) != len(ys):
        msg = f"Spearman inputs must share length, got {len(xs)} and {len(ys)}."
        raise ValueError(msg)
    if len(xs) < _MIN_CORRELATION_SAMPLES:
        return None
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in zip(xs, ys, strict=True)):
        return None
    return compute_pearson(_average_ranks(xs), _average_ranks(ys))


def _paired_values(
    entries: Sequence[Mapping[str, object]],
    x_key: str,
    y_key: str,
) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for entry in entries:
        xv = entry.get(x_key)
        yv = entry.get(y_key)
        if (
            isinstance(xv, (int, float))
            and not isinstance(xv, bool)
            and isinstance(yv, (int, float))
            and not isinstance(yv, bool)
        ):
            xf = float(xv)
            yf = float(yv)
            if math.isfinite(xf) and math.isfinite(yf):
                xs.append(xf)
                ys.append(yf)
    return xs, ys


def compute_correlations(
    entries: Sequence[Mapping[str, object]],
    *,
    family_filter: str | None = "quantization",
) -> dict[str, float | None]:
    """Compute Pearson & Spearman correlations for ``ppl`` and ``peak_msa_distance`` vs GSM8K."""
    scoped = (
        [entry for entry in entries if entry.get("family") == family_filter]
        if family_filter is not None
        else list(entries)
    )
    ppl_x, ppl_y = _paired_values(scoped, "wikitext2_ppl", "gsm8k_acc")
    dsr_x, dsr_y = _paired_values(scoped, "peak_msa_distance", "gsm8k_acc")
    return {
        "ppl_vs_gsm8k_pearson": compute_pearson(ppl_x, ppl_y),
        "ppl_vs_gsm8k_spearman": compute_spearman(ppl_x, ppl_y),
        "d_sr_vs_gsm8k_pearson": compute_pearson(dsr_x, dsr_y),
        "d_sr_vs_gsm8k_spearman": compute_spearman(dsr_x, dsr_y),
    }


def _compute_delta(value: float | None, anchor: float | None) -> float | None:
    if value is None or anchor is None:
        return None
    return value - anchor


def _load_json_object(path: Path) -> Mapping[str, object]:
    payload = cast("object", json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(payload, Mapping):
        msg = f"Expected JSON object in {path}."
        raise TypeError(msg)
    return cast("Mapping[str, object]", payload)


def _validate_entry_fields(entry: dict[str, object]) -> dict[str, object]:
    raw_sid = entry["study_id"]
    if raw_sid is not None and not isinstance(raw_sid, str):
        msg = f"study_id must be str or None, got {raw_sid!r}."
        raise ValueError(msg)
    _validate_study_id(raw_sid)

    variant = entry["variant"]
    if not isinstance(variant, str) or not variant.strip():
        msg = f"variant must be a non-empty string, got {variant!r}."
        raise ValueError(msg)

    family = entry["family"]
    if family not in VALID_FAMILIES:
        msg = f"Invalid family {family!r}; expected one of {sorted(VALID_FAMILIES)}."
        raise ValueError(msg)

    bits = _require_finite(entry["bits"], "bits")
    if bits <= 0.0:
        msg = f"Field 'bits' must be > 0, got {bits}."
        raise ValueError(msg)

    ad_backend = entry["ad_backend"]
    if not isinstance(ad_backend, str) or not ad_backend.strip():
        msg = f"ad_backend must be a non-empty string, got {ad_backend!r}."
        raise ValueError(msg)

    degen = entry["degenerate_layers"]
    if not isinstance(degen, int) or isinstance(degen, bool) or degen < 0:
        msg = f"degenerate_layers must be a non-negative int, got {degen!r}."
        raise ValueError(msg)

    notes = entry["notes"]
    if not isinstance(notes, str):
        msg = f"notes must be a string, got {notes!r}."
        raise TypeError(msg)

    return {
        "study_id": raw_sid,
        "variant": variant.strip(),
        "family": family,
        "bits": bits,
        "vram_gb": _require_finite(entry["vram_gb"], "vram_gb", lo=0.0),
        "wikitext2_ppl": _optional_finite(
            entry["wikitext2_ppl"], "wikitext2_ppl", strictly_positive=True
        ),
        "ppl_delta": _optional_finite(entry["ppl_delta"], "ppl_delta"),
        "gsm8k_acc": _optional_finite(entry["gsm8k_acc"], "gsm8k_acc", lo=0.0, hi=_MAX_PCT),
        "gsm8k_delta": _optional_finite(entry["gsm8k_delta"], "gsm8k_delta"),
        "humaneval_pass1": _optional_finite(
            entry["humaneval_pass1"], "humaneval_pass1", lo=0.0, hi=_MAX_PCT
        ),
        "humaneval_delta": _optional_finite(entry["humaneval_delta"], "humaneval_delta"),
        "mean_cka": _require_finite(entry["mean_cka"], "mean_cka", lo=0.0, hi=1.0),
        "mean_msa_distance": _require_finite(
            entry["mean_msa_distance"], "mean_msa_distance", lo=0.0, hi=1.0
        ),
        "peak_msa_distance": _require_finite(
            entry["peak_msa_distance"], "peak_msa_distance", lo=0.0, hi=1.0
        ),
        "max_divergence_gap": _require_finite(
            entry["max_divergence_gap"], "max_divergence_gap", lo=-1.0, hi=1.0
        ),
        "ad_backend": ad_backend.strip(),
        "degenerate_layers": degen,
        "notes": notes,
    }


def _build_anchor_entry(anchor_eval: Mapping[str, object]) -> dict[str, object]:
    ppl = _optional_finite(
        anchor_eval.get("wikitext2_ppl"), "wikitext2_ppl", strictly_positive=True
    )
    gsm = _optional_finite(anchor_eval.get("gsm8k_acc"), "gsm8k_acc", lo=0.0, hi=_MAX_PCT)
    hum = _optional_finite(
        anchor_eval.get("humaneval_pass1"), "humaneval_pass1", lo=0.0, hi=_MAX_PCT
    )
    return _validate_entry_fields(
        {
            "study_id": None,
            "variant": str(anchor_eval.get("variant", "bf16-anchor")),
            "family": str(anchor_eval.get("family", "quantization")),
            "bits": anchor_eval.get("bits", 16.0),
            "vram_gb": anchor_eval.get("vram_gb", 0.0),
            "wikitext2_ppl": ppl,
            "ppl_delta": 0.0 if ppl is not None else None,
            "gsm8k_acc": gsm,
            "gsm8k_delta": 0.0 if gsm is not None else None,
            "humaneval_pass1": hum,
            "humaneval_delta": 0.0 if hum is not None else None,
            "mean_cka": 1.0,
            "mean_msa_distance": 0.0,
            "peak_msa_distance": 0.0,
            "max_divergence_gap": 0.0,
            "ad_backend": str(anchor_eval.get("ad_backend", "exact_dual_jvp")),
            "degenerate_layers": 0,
            "notes": str(anchor_eval.get("notes", "BF16 anchor baseline.")),
        }
    )


def _extract_study_entry(
    summary: Mapping[str, object],
    eval_rec: Mapping[str, object],
    *,
    anchor_ppl: float | None,
    anchor_gsm8k: float | None,
    anchor_humaneval: float | None,
) -> dict[str, object]:
    raw_eval_sid = eval_rec.get("study_id")
    raw_sum_sid = summary.get("study_id")
    if raw_eval_sid is not None and not isinstance(raw_eval_sid, str):
        msg = f"Eval study_id must be a string, got {raw_eval_sid!r}."
        raise TypeError(msg)
    if not isinstance(raw_sum_sid, str):
        msg = f"Summary study_id must be a string, got {raw_sum_sid!r}."
        raise TypeError(msg)
    eval_sid = _validate_study_id(raw_eval_sid)
    sum_sid = _validate_study_id(raw_sum_sid)
    if eval_sid is not None and eval_sid != sum_sid:
        msg = f"Eval study_id {eval_sid!r} does not match summary study_id {sum_sid!r}."
        raise ValueError(msg)

    metrics = summary.get("metrics_summary")
    provenance = summary.get("provenance")
    layers = summary.get("layers")
    if not isinstance(metrics, Mapping) or not isinstance(provenance, Mapping):
        msg = f"Summary for {sum_sid!r} is missing metrics_summary or provenance."
        raise TypeError(msg)
    metrics_map = cast("Mapping[str, object]", metrics)
    prov_map = cast("Mapping[str, object]", provenance)
    degen_count = 0
    if isinstance(layers, list):
        for layer_obj in cast("list[object]", layers):
            if isinstance(layer_obj, Mapping) and bool(
                cast("Mapping[str, object]", layer_obj).get("degenerate_flag")
            ):
                degen_count += 1

    ppl = _optional_finite(eval_rec.get("wikitext2_ppl"), "wikitext2_ppl", strictly_positive=True)
    gsm = _optional_finite(eval_rec.get("gsm8k_acc"), "gsm8k_acc", lo=0.0, hi=_MAX_PCT)
    hum = _optional_finite(eval_rec.get("humaneval_pass1"), "humaneval_pass1", lo=0.0, hi=_MAX_PCT)

    ppl_delta = (
        _compute_delta(ppl, anchor_ppl)
        if anchor_ppl is not None
        else _optional_finite(eval_rec.get("ppl_delta"), "ppl_delta")
    )
    gsm_delta = (
        _compute_delta(gsm, anchor_gsm8k)
        if anchor_gsm8k is not None
        else _optional_finite(eval_rec.get("gsm8k_delta"), "gsm8k_delta")
    )
    hum_delta = (
        _compute_delta(hum, anchor_humaneval)
        if anchor_humaneval is not None
        else _optional_finite(eval_rec.get("humaneval_delta"), "humaneval_delta")
    )

    return _validate_entry_fields(
        {
            "study_id": sum_sid,
            "variant": str(eval_rec.get("variant") or sum_sid),
            "family": str(eval_rec.get("family", "quantization")),
            "bits": eval_rec.get("bits", 16.0),
            "vram_gb": eval_rec.get("vram_gb", 0.0),
            "wikitext2_ppl": ppl,
            "ppl_delta": ppl_delta,
            "gsm8k_acc": gsm,
            "gsm8k_delta": gsm_delta,
            "humaneval_pass1": hum,
            "humaneval_delta": hum_delta,
            "mean_cka": metrics_map.get("mean_cka_linear"),
            "mean_msa_distance": metrics_map.get("mean_msa_distance"),
            "peak_msa_distance": metrics_map.get("max_msa_distance"),
            "max_divergence_gap": metrics_map.get("max_divergence_gap"),
            "ad_backend": str(prov_map.get("ad_backend", "")),
            "degenerate_layers": degen_count,
            "notes": str(eval_rec.get("notes", "")),
        }
    )


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(path)
    return path


def update_sha256sums_with_file(sums_file: Path, target_file: Path, base_dir: Path) -> Path:
    """Idempotently upsert ``target_file``'s SHA-256 digest into ``sums_file``."""
    resolved_base = base_dir.resolve()
    resolved_target = target_file.resolve()
    rel_posix = resolved_target.relative_to(resolved_base).as_posix()
    digest = _sha256_file(resolved_target)

    entries: dict[str, str] = {}
    if sums_file.is_file():
        for raw_line in sums_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            existing_hex, existing_rel = line.split("  ", maxsplit=1)
            entries[existing_rel] = existing_hex
    entries[rel_posix] = digest

    content = "".join(f"{entries[name]}  {name}\n" for name in sorted(entries))
    return _atomic_write_text(sums_file, content)


def _resolve_anchor_eval(
    evals_dir: Path | None,
    anchor_eval_path: Path | None,
    *,
    allow_dry_run: bool = False,
) -> Mapping[str, object] | None:
    resolved = anchor_eval_path
    if resolved is None and evals_dir is not None:
        candidate = evals_dir / "anchor.json"
        if candidate.is_file():
            resolved = candidate
    if resolved is not None and resolved.is_file():
        payload = _load_json_object(resolved)
        if not allow_dry_run and payload.get("dry_run") is True:
            logger.warning("Skipping dry-run anchor eval record in live mode: %s", resolved)
            return None
        return payload
    return None


def _load_manifest_study_ids(atlas_dir: Path) -> set[str] | None:
    manifest_path = atlas_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    manifest = _load_json_object(manifest_path)
    studies = manifest.get("studies")
    if not isinstance(studies, list):
        return None
    study_ids: set[str] = set()
    for item in cast("list[object]", studies):
        if isinstance(item, Mapping):
            sid = cast("Mapping[str, object]", item).get("study_id")
            if isinstance(sid, str):
                study_ids.add(sid)
    return study_ids


def _collect_study_entries(  # noqa: PLR0913
    atlas_dir: Path,
    evals_dir: Path | None,
    *,
    anchor_ppl: float | None,
    anchor_gsm8k: float | None,
    anchor_humaneval: float | None,
    allow_dry_run: bool = False,
) -> list[dict[str, object]]:
    if evals_dir is None or not evals_dir.is_dir():
        return []
    manifest_study_ids = _load_manifest_study_ids(atlas_dir)
    collected: list[dict[str, object]] = []
    for eval_file in sorted(evals_dir.glob("*.json")):
        if eval_file.name == "anchor.json":
            continue
        eval_rec = _load_json_object(eval_file)
        if not allow_dry_run and eval_rec.get("dry_run") is True:
            logger.warning("Skipping dry-run eval record in live mode: %s", eval_file.name)
            continue
        raw_sid = eval_rec.get("study_id")
        if raw_sid is not None and not isinstance(raw_sid, str):
            msg = f"Eval file {eval_file} has non-string study_id: {raw_sid!r}."
            raise TypeError(msg)
        eval_sid = _validate_study_id(raw_sid or eval_file.stem)
        if eval_sid is None:
            continue
        if manifest_study_ids is not None and eval_sid not in manifest_study_ids:
            logger.warning(
                "Skipping stale eval record %s not present in atlas manifest.",
                eval_file.name,
            )
            continue
        summary_path = atlas_dir / eval_sid / "summary.json"
        if not summary_path.is_file():
            logger.warning(
                "Skipping stale eval record %s with missing study summary: %s",
                eval_file.name,
                summary_path,
            )
            continue
        summary = _load_json_object(summary_path)
        collected.append(
            _extract_study_entry(
                summary,
                eval_rec,
                anchor_ppl=anchor_ppl,
                anchor_gsm8k=anchor_gsm8k,
                anchor_humaneval=anchor_humaneval,
            )
        )
    return collected


def build_leaderboard(  # noqa: PLR0913
    *,
    atlas_dir: Path,
    evals_dir: Path | None,
    out_path: Path,
    anchor_model: str = "Qwen/Qwen2.5-7B-Instruct",
    gpu: str = "NVIDIA A100-SXM4-80GB",
    anchor_eval_path: Path | None = None,
    update_checksums: bool = True,
    allow_dry_run: bool = False,
) -> dict[str, object]:
    """Compile study summaries and downstream eval JSONs into schema-exact ``leaderboard.json``."""
    if not anchor_model.strip():
        msg = "anchor_model must be non-empty."
        raise ValueError(msg)
    if not gpu.strip():
        msg = "gpu must be non-empty."
        raise ValueError(msg)

    anchor_eval = _resolve_anchor_eval(
        evals_dir,
        anchor_eval_path,
        allow_dry_run=allow_dry_run,
    )
    entries: list[dict[str, object]] = []
    anchor_ppl: float | None = None
    anchor_gsm8k: float | None = None
    anchor_humaneval: float | None = None
    if anchor_eval is not None:
        anchor_entry = _build_anchor_entry(anchor_eval)
        entries.append(anchor_entry)
        anchor_ppl = cast("float | None", anchor_entry["wikitext2_ppl"])
        anchor_gsm8k = cast("float | None", anchor_entry["gsm8k_acc"])
        anchor_humaneval = cast("float | None", anchor_entry["humaneval_pass1"])

    entries.extend(
        _collect_study_entries(
            atlas_dir,
            evals_dir,
            anchor_ppl=anchor_ppl,
            anchor_gsm8k=anchor_gsm8k,
            anchor_humaneval=anchor_humaneval,
            allow_dry_run=allow_dry_run,
        )
    )
    entries.sort(
        key=lambda item: (
            0 if item["family"] == "quantization" else 1,
            -float(cast("float", item["bits"])),
            float(cast("float", item["peak_msa_distance"])),
            str(item["variant"]),
        )
    )

    dataset: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "anchor_model": anchor_model.strip(),
        "gpu": gpu.strip(),
        "correlations": compute_correlations(entries),
        "entries": entries,
    }
    _atomic_write_text(out_path, json.dumps(dataset, indent=2) + "\n")

    if update_checksums:
        sums_file = atlas_dir / "SHA256SUMS.txt"
        if sums_file.is_file() and out_path.resolve().is_relative_to(atlas_dir.resolve()):
            update_sha256sums_with_file(sums_file, out_path, atlas_dir)

    return dataset


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build /data/leaderboard.json matching ui/src/types/atlas.ts.",
    )
    parser.add_argument("--atlas-dir", type=Path, required=True, help="Compiled Atlas directory.")
    parser.add_argument(
        "--evals-dir",
        type=Path,
        default=None,
        help="Directory containing anchor.json and <study_id>.json downstream eval records.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (default: <atlas-dir>/leaderboard.json).",
    )
    parser.add_argument(
        "--anchor-model",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Anchor model ID.",
    )
    parser.add_argument(
        "--gpu",
        type=str,
        default="NVIDIA A100-SXM4-80GB",
        help="GPU label recorded in leaderboard.json.",
    )
    parser.add_argument(
        "--anchor-eval",
        type=Path,
        default=None,
        help="Explicit anchor eval JSON path (defaults to <evals-dir>/anchor.json).",
    )
    parser.add_argument(
        "--no-update-checksums",
        action="store_true",
        help="Do not append leaderboard.json to <atlas-dir>/SHA256SUMS.txt.",
    )
    parser.add_argument(
        "--allow-dry-run",
        action="store_true",
        help="Allow synthetic dry_run=true eval records (disabled by default for live safety).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    out_path = args.out if args.out is not None else args.atlas_dir / "leaderboard.json"
    dataset = build_leaderboard(
        atlas_dir=args.atlas_dir,
        evals_dir=args.evals_dir,
        out_path=out_path,
        anchor_model=str(args.anchor_model),
        gpu=str(args.gpu),
        anchor_eval_path=args.anchor_eval,
        update_checksums=not bool(args.no_update_checksums),
        allow_dry_run=bool(args.allow_dry_run),
    )
    entries = cast("list[object]", dataset["entries"])
    corrs = cast("dict[str, float | None]", dataset["correlations"])
    print(
        f"Wrote {out_path} ({len(entries)} entries) | "
        f"ppl_rho={corrs['ppl_vs_gsm8k_spearman']} d_sr_rho={corrs['d_sr_vs_gsm8k_spearman']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
