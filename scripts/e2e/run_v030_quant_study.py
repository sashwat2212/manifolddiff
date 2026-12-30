"""v0.3.0 Dual-Venv E2E 7B quantization & reasoning study orchestrator + 5-min CUDA smoke gate."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Self, cast

import torch
from torch import nn
from torch.autograd import forward_ad
from torch.nn.attention import SDPBackend, sdpa_kernel

from manifolddiff.api import DiffConfig, diff_modules
from manifolddiff.engines.dispatcher import (
    FD_REL_STEP,
    FD_ULP_MULTIPLIER,
    MIN_RMS_FLOOR,
    compute_tangents,
    ulp_fd_step,
)
from manifolddiff.hf_adapter import HFModelSpec, diff_hf_models, discover_layers, load_hf_model
from manifolddiff.io.atlas_builder import build_atlas_bundle
from manifolddiff.io.parquet_io import write_report_parquet
from manifolddiff.io.safe_loader import validate_gguf_filename
from scripts.e2e.build_leaderboard import build_leaderboard
from scripts.e2e.e2e_killswitch import (
    E2EKillSwitchConfig,
    TerminationResult,
    terminate_e2e_node,
    upload_dir_to_hf,
    upload_dir_to_r2,
    zero_resource_audit_checklist,
)
from scripts.e2e.eval_downstream import (
    DEFAULT_EVAL_BIN,
    compute_wikitext2_ppl,
    measure_cuda_vram_gb,
    model_accepts_use_cache,
    run_lm_eval,
    write_eval_record,
)
from scripts.e2e.run_atlas_batch import (
    COMPLETION_MARKER_NAME,
    PreemptionError,
    verify_sha256sums,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from types import FrameType, TracebackType

    from manifolddiff.io.schema import DiffReport
    from scripts.e2e.eval_downstream import EvalScores

logger = logging.getLogger(__name__)

QWEN7B_BASE_ID: Final[str] = "Qwen/Qwen2.5-7B"
QWEN7B_INSTRUCT_ID: Final[str] = "Qwen/Qwen2.5-7B-Instruct"
QWEN7B_MATH_ID: Final[str] = "Qwen/Qwen2.5-Math-7B"
R1_DISTILL_7B_ID: Final[str] = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
QWEN7B_ABLITERATED_ID: Final[str] = "huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2"
QWEN7B_W8A8_ID: Final[str] = "RedHatAI/Qwen2.5-7B-Instruct-quantized.w8a8"
QWEN7B_FP8_ID: Final[str] = "RedHatAI/Qwen2.5-7B-Instruct-FP8-dynamic"
QWEN7B_W4A16_ID: Final[str] = "RedHatAI/Qwen2.5-7B-Instruct-quantized.w4a16"
QWEN7B_GPTQ_INT4_ID: Final[str] = "Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4"
QWEN7B_GGUF_REPO_ID: Final[str] = "bartowski/Qwen2.5-7B-Instruct-GGUF"
QWEN7B_GGUF_Q4KM_FILE: Final[str] = "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
QWEN7B_GGUF_Q2K_FILE: Final[str] = "Qwen2.5-7B-Instruct-Q2_K.gguf"

DEFAULT_MAX_RUNTIME_S: Final[float] = 10800.0
_DEFAULT_PROBES: Final[int] = 16
_DEFAULT_SAMPLES: Final[int] = 16
_DEFAULT_MAX_LAYERS: Final[int] = 8
_DEFAULT_SEQ_LEN: Final[int] = 64
_DRY_SAMPLES: Final[int] = 6
_DRY_PROBES: Final[int] = 4
_DRY_D_MODEL: Final[int] = 16
_DRY_VOCAB: Final[int] = 64
_SMOKE_LIMIT: Final[int] = 8
_SMOKE_SUBPROC_TIMEOUT_S: Final[float] = 300.0
_FD_SWEEP_MULTIPLIERS: Final[tuple[float, ...]] = (4.0, 6.0, 8.0)
_FD_SWEEP_PREFIX_LEN: Final[int] = 15
_HF_REPO_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$"
)


@dataclass(frozen=True, slots=True)
class V030StudySpec:
    """Pinned definition for one v0.3.0 7B quantization or lineage study."""

    study_id: str
    track: Literal[1, 2]
    family: Literal["quantization", "lineage"]
    variant: str
    bits: float
    title: str
    description: str
    model_a: HFModelSpec
    model_b: HFModelSpec
    eval_target: Literal["model_b", "none"] = "model_b"
    is_quantized_b_proxy: bool = False
    dry_run_jitter: float = 0.08
    dry_run_ppl: float | None = None
    dry_run_gsm8k: float | None = None
    dry_run_humaneval: float | None = None
    dry_run_vram_gb: float = 5.4


V030_STUDY_SPECS: Final[tuple[V030StudySpec, ...]] = (
    # Track 1 — 7B Quantization Showdown (<= 16 GB peak disk order; NF4 reuses cached BF16 anchor)
    V030StudySpec(
        study_id="qwen7b-bf16-vs-nf4",
        track=1,
        family="quantization",
        variant="nf4-bnb",
        bits=4.0,
        title="Qwen2.5-7B-Instruct BF16 vs. NF4 (bitsandbytes)",
        description="Statistical Fisher-Rao pullback comparing BF16 anchor vs. 4-bit NF4.",
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, quantize_nf4=True, dtype="float32"),
        is_quantized_b_proxy=True,
        dry_run_jitter=0.14,
        dry_run_ppl=6.48,
        dry_run_gsm8k=80.5,
        dry_run_humaneval=71.2,
        dry_run_vram_gb=5.4,
    ),
    V030StudySpec(
        study_id="qwen7b-bf16-vs-w8a8",
        track=1,
        family="quantization",
        variant="w8a8-int8",
        bits=8.0,
        title="Qwen2.5-7B-Instruct BF16 vs. W8A8 INT8",
        description="Native A100 INT8 control (RedHatAI quantized.w8a8).",
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(
            repo_or_path=QWEN7B_W8A8_ID, quantize_mode="auto-prequant", dtype="auto"
        ),
        is_quantized_b_proxy=True,
        dry_run_jitter=0.03,
        dry_run_ppl=6.09,
        dry_run_gsm8k=88.1,
        dry_run_humaneval=79.0,
        dry_run_vram_gb=8.3,
    ),
    V030StudySpec(
        study_id="qwen7b-bf16-vs-fp8",
        track=1,
        family="quantization",
        variant="fp8-dynamic",
        bits=8.0,
        title="Qwen2.5-7B-Instruct BF16 vs. FP8-Dynamic",
        description=(
            "Weight-dequantized FP8 on A100 "
            "(peak eval VRAM reflects BF16 dequantized weights; optional L4 sm_89 parity check)."
        ),
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(
            repo_or_path=QWEN7B_FP8_ID, quantize_mode="auto-prequant", dtype="auto"
        ),
        is_quantized_b_proxy=True,
        dry_run_jitter=0.04,
        dry_run_ppl=6.11,
        dry_run_gsm8k=87.6,
        dry_run_humaneval=78.4,
        dry_run_vram_gb=8.1,
    ),
    V030StudySpec(
        study_id="qwen7b-bf16-vs-w4a16",
        track=1,
        family="quantization",
        variant="w4a16-ct",
        bits=4.0,
        title="Qwen2.5-7B-Instruct BF16 vs. W4A16",
        description=(
            "CompressedTensorsConfig(dequantize=True) exact-JVP W4A16 comparison "
            "(peak eval VRAM reflects BF16 dequantized weights)."
        ),
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(
            repo_or_path=QWEN7B_W4A16_ID, quantize_mode="auto-prequant", dtype="auto"
        ),
        is_quantized_b_proxy=False,
        dry_run_jitter=0.09,
        dry_run_ppl=6.28,
        dry_run_gsm8k=84.2,
        dry_run_humaneval=74.8,
        dry_run_vram_gb=5.1,
    ),
    V030StudySpec(
        study_id="qwen7b-bf16-vs-gptq-int4",
        track=1,
        family="quantization",
        variant="gptq-int4",
        bits=4.0,
        title="Qwen2.5-7B-Instruct BF16 vs. GPTQ-Int4",
        description="Official Qwen GPTQ-Int4 checkpoint loaded via gptqmodel.",
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(
            repo_or_path=QWEN7B_GPTQ_INT4_ID, quantize_mode="auto-prequant", dtype="auto"
        ),
        is_quantized_b_proxy=True,
        dry_run_jitter=0.11,
        dry_run_ppl=6.34,
        dry_run_gsm8k=82.7,
        dry_run_humaneval=72.9,
        dry_run_vram_gb=5.3,
    ),
    V030StudySpec(
        study_id="qwen7b-bf16-vs-gguf-q4km",
        track=1,
        family="quantization",
        variant="gguf-q4km",
        bits=4.5,
        title="Qwen2.5-7B-Instruct BF16 vs. GGUF Q4_K_M",
        description=(
            "Exact-JVP pullback on dequantized bfloat16 GGUF Q4_K_M weights "
            "(peak eval VRAM reflects BF16 dequantized weights)."
        ),
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(
            repo_or_path=QWEN7B_GGUF_REPO_ID,
            gguf_file=QWEN7B_GGUF_Q4KM_FILE,
            dtype="bfloat16",
        ),
        is_quantized_b_proxy=False,
        dry_run_jitter=0.07,
        dry_run_ppl=6.21,
        dry_run_gsm8k=85.6,
        dry_run_humaneval=76.1,
        dry_run_vram_gb=4.9,
    ),
    V030StudySpec(
        study_id="qwen7b-bf16-vs-gguf-q2k",
        track=1,
        family="quantization",
        variant="gguf-q2k",
        bits=2.5,
        title="Qwen2.5-7B-Instruct BF16 vs. GGUF Q2_K",
        description=(
            "Extreme 2-bit quantization stress control "
            "(GGUF Q2_K; peak eval VRAM reflects BF16 dequantized weights)."
        ),
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(
            repo_or_path=QWEN7B_GGUF_REPO_ID,
            gguf_file=QWEN7B_GGUF_Q2K_FILE,
            dtype="bfloat16",
        ),
        is_quantized_b_proxy=False,
        dry_run_jitter=0.35,
        dry_run_ppl=9.65,
        dry_run_gsm8k=36.0,
        dry_run_humaneval=24.5,
        dry_run_vram_gb=3.2,
    ),
    # Track 2 — Lineage, Reasoning & Refusal Surgery (verified true ancestors)
    V030StudySpec(
        study_id="qwen7b-math-vs-r1-distill",
        track=2,
        family="lineage",
        variant="math-vs-r1-distill",
        bits=16.0,
        title="Qwen2.5-Math-7B vs. DeepSeek-R1-Distill-Qwen-7B",
        description="True-ancestor reasoning distillation pullback geometry.",
        model_a=HFModelSpec(repo_or_path=QWEN7B_MATH_ID, dtype="bfloat16"),
        model_b=HFModelSpec(repo_or_path=R1_DISTILL_7B_ID, dtype="bfloat16"),
        eval_target="none",
        dry_run_jitter=0.16,
        dry_run_vram_gb=15.2,
    ),
    V030StudySpec(
        study_id="r1-distill-7b-bf16-vs-nf4",
        track=2,
        family="lineage",
        variant="r1-distill-nf4",
        bits=4.0,
        title="DeepSeek-R1-Distill-Qwen-7B BF16 vs. NF4",
        description="Quantization warp on reasoning-distilled 7B checkpoint.",
        model_a=HFModelSpec(repo_or_path=R1_DISTILL_7B_ID, dtype="bfloat16"),
        model_b=HFModelSpec(repo_or_path=R1_DISTILL_7B_ID, quantize_nf4=True, dtype="float32"),
        eval_target="none",
        is_quantized_b_proxy=True,
        dry_run_jitter=0.18,
        dry_run_vram_gb=5.4,
    ),
    V030StudySpec(
        study_id="qwen7b-instruct-vs-abliterated",
        track=2,
        family="lineage",
        variant="instruct-vs-abliterated",
        bits=16.0,
        title="Qwen2.5-7B-Instruct vs. Abliterated-v2",
        description="Refusal-direction surgery pullback distortion across transformer blocks.",
        model_a=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        model_b=HFModelSpec(repo_or_path=QWEN7B_ABLITERATED_ID, dtype="bfloat16"),
        eval_target="none",
        dry_run_jitter=0.06,
        dry_run_vram_gb=15.2,
    ),
    V030StudySpec(
        study_id="qwen7b-base-vs-instruct",
        track=2,
        family="lineage",
        variant="base-vs-instruct",
        bits=16.0,
        title="Qwen2.5-7B Base vs. Instruct",
        description="Post-training alignment geometry shift relative to Qwen2.5-7B Base.",
        model_a=HFModelSpec(repo_or_path=QWEN7B_BASE_ID, dtype="bfloat16"),
        model_b=HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        eval_target="none",
        dry_run_jitter=0.12,
        dry_run_vram_gb=15.2,
    ),
)

V030_STUDY_IDS: Final[tuple[str, ...]] = tuple(spec.study_id for spec in V030_STUDY_SPECS)
_STUDY_BY_ID: Final[dict[str, V030StudySpec]] = {spec.study_id: spec for spec in V030_STUDY_SPECS}


@dataclass(frozen=True, slots=True)
class V030BatchSummary:
    """Structured result returned by :func:`run_v030_batch`."""

    out_dir: Path
    dry_run: bool
    completed_studies: list[str]
    skipped_studies: list[str]
    preempted: bool
    atlas_manifest_path: Path | None
    leaderboard_path: Path | None
    verified_checksum_count: int
    pruned_bytes: int
    termination_result: TerminationResult | None
    elapsed_s: float


def _validate_hf_repo_id(repo_id: str) -> str:
    if (
        not repo_id
        or repo_id != repo_id.strip()
        or ".." in repo_id
        or not _HF_REPO_ID_RE.fullmatch(repo_id)
    ):
        msg = f"Invalid Hugging Face repo_id: {repo_id!r}"
        raise ValueError(msg)
    return repo_id


def _default_hf_home() -> Path:
    env_home = os.environ.get("HF_HOME", "").strip()
    if env_home:
        return Path(env_home)
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache) if xdg_cache else Path.home() / ".cache"
    return base / "huggingface"


def _dir_size_bytes(directory: Path) -> int:
    total = 0
    for item in directory.rglob("*"):
        if item.is_file() and not item.is_symlink():
            total += item.stat().st_size
    return total


def prune_hf_cache_for_repo(repo_id: str, *, hf_home: Path | None = None) -> int:
    """Safely delete cached HF Hub weights for ``repo_id`` and return reclaimed bytes."""
    clean_repo_id = _validate_hf_repo_id(repo_id)
    hub_dir = (_default_hf_home() if hf_home is None else hf_home) / "hub"
    if not hub_dir.is_dir():
        return 0

    hub_root = hub_dir.resolve()
    repo_dir_name = f"models--{clean_repo_id.replace('/', '--')}"
    candidate = hub_dir / repo_dir_name
    if candidate.is_symlink() or not candidate.exists():
        if candidate.is_symlink():
            logger.warning("Refusing to prune symlinked HF cache entry: %s", candidate)
        return 0

    resolved_target = candidate.resolve()
    if resolved_target == hub_root or not resolved_target.is_relative_to(hub_root):
        msg = f"Refusing to prune HF cache path outside {hub_root}: {resolved_target}"
        raise ValueError(msg)
    if not resolved_target.is_dir():
        return 0

    reclaimed = _dir_size_bytes(resolved_target)
    shutil.rmtree(resolved_target)

    lock_dir = hub_dir / ".locks" / repo_dir_name
    if (
        not lock_dir.is_symlink()
        and lock_dir.is_dir()
        and lock_dir.resolve().is_relative_to(hub_root)
    ):
        shutil.rmtree(lock_dir)

    logger.info("Pruned HF cache for %s (%d bytes reclaimed).", clean_repo_id, reclaimed)
    return reclaimed


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json_dict(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    try:
        payload = cast("object", json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return None
    return cast("dict[str, object]", payload) if isinstance(payload, dict) else None


def _is_study_completed(
    study_dir: Path,
    study_id: str,
    *,
    eval_record_path: Path | None = None,
    dry_run: bool = False,
) -> bool:
    if not (study_dir / "layers.parquet").is_file():
        return False
    marker = _load_json_dict(study_dir / COMPLETION_MARKER_NAME)
    if marker is None or marker.get("study_id") != study_id:
        return False
    if not dry_run and marker.get("dry_run") is True:
        return False
    if eval_record_path is not None:
        eval_dict = _load_json_dict(eval_record_path)
        if eval_dict is None or eval_dict.get("study_id") != study_id:
            return False
        if not dry_run and eval_dict.get("dry_run") is True:
            return False
    return True


def _has_valid_live_anchor(anchor_path: Path) -> bool:
    anchor = _load_json_dict(anchor_path)
    return anchor is not None and anchor.get("dry_run") is not True


def _has_complete_anchor_cache(anchor_cache_npz: Path) -> bool:
    return (
        anchor_cache_npz.is_file()
        and anchor_cache_npz.with_suffix(".meta.json").is_file()
        and anchor_cache_npz.with_suffix(".inputs.npz").is_file()
    )


def _prune_stale_atlas_study_dirs(atlas_dir: Path, keep_study_ids: set[str]) -> list[str]:
    removed: list[str] = []
    if not atlas_dir.is_dir():
        return removed
    resolved_root = atlas_dir.resolve()
    for child in sorted(atlas_dir.iterdir()):
        if child.is_symlink() or not child.is_dir():
            continue
        if child.name in keep_study_ids:
            continue
        resolved_child = child.resolve()
        if resolved_child == resolved_root or not resolved_child.is_relative_to(resolved_root):
            continue
        shutil.rmtree(resolved_child)
        removed.append(child.name)
    return removed


def _discover_completed_report_dirs(
    reports_root: Path,
    evals_dir: Path,
    *,
    dry_run: bool,
    require_eval_record: bool,
) -> list[Path]:
    discovered: list[Path] = []
    if not reports_root.is_dir():
        return discovered
    for study_dir in sorted(reports_root.iterdir()):
        if not study_dir.is_dir():
            continue
        sid = study_dir.name
        eval_record_path = evals_dir / f"{sid}.json" if require_eval_record else None
        if not _is_study_completed(
            study_dir,
            sid,
            eval_record_path=eval_record_path,
            dry_run=dry_run,
        ):
            continue
        if dry_run:
            marker = _load_json_dict(study_dir / COMPLETION_MARKER_NAME)
            if marker is not None and marker.get("dry_run") is False:
                continue
        discovered.append(study_dir)
    return discovered


def _write_completion_marker(study_dir: Path, study_id: str, *, dry_run: bool) -> Path:
    marker_path = study_dir / COMPLETION_MARKER_NAME
    tmp_path = study_dir / f"{COMPLETION_MARKER_NAME}.tmp.{os.getpid()}"
    payload = {
        "study_id": study_id,
        "dry_run": dry_run,
        "completed_at_utc": datetime.now(tz=UTC).isoformat(),
        "layers_sha256": _sha256_file(study_dir / "layers.parquet"),
    }
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(marker_path)
    return marker_path


class RuntimeWatchdog:
    """Real ``threading.Timer`` + ``SIGTERM`` watchdog invoking ``terminate_e2e_node()`` once."""

    def __init__(
        self,
        *,
        max_runtime_s: float,
        kill_switch_cfg: E2EKillSwitchConfig | None,
        dry_run: bool = False,
        allow_poweroff_fallback: bool = True,
    ) -> None:
        if max_runtime_s <= 0.0:
            msg = f"max_runtime_s must be > 0, got {max_runtime_s}."
            raise ValueError(msg)
        self._max_runtime_s = max_runtime_s
        self._kill_switch_cfg = kill_switch_cfg
        self._dry_run = dry_run
        self._allow_poweroff_fallback = allow_poweroff_fallback
        self._lock = threading.Lock()
        self._done = threading.Event()
        self._terminated = False
        self._expired = False
        self._preempted = False
        self._timer: threading.Timer | None = None
        self._prev_sigterm: object = None
        self._installed_sigterm = False
        self.termination_result: TerminationResult | None = None

    @property
    def expired(self) -> bool:
        return self._expired

    @property
    def preempted(self) -> bool:
        return self._preempted

    def trigger_once(self) -> TerminationResult | None:
        with self._lock:
            if self._terminated:
                is_owner = False
            else:
                self._terminated = True
                is_owner = True
        if not is_owner:
            # Wait for the owning caller (e.g. daemon timer thread) to finish HTTP DELETE.
            self._done.wait()
            return self.termination_result
        try:
            if self._kill_switch_cfg is None:
                return None
            result = terminate_e2e_node(
                self._kill_switch_cfg,
                dry_run=self._dry_run,
                allow_poweroff_fallback=self._allow_poweroff_fallback and not self._dry_run,
            )
            self.termination_result = result
            return result
        finally:
            self._done.set()

    def _on_timeout(self) -> None:
        self._expired = True
        logger.critical(
            "Max runtime watchdog expired (%.1fs); invoking E2E kill-switch.",
            self._max_runtime_s,
        )
        self.trigger_once()

    def _on_sigterm(self, signum: int, _frame: FrameType | None) -> None:
        # Keep the signal handler async-signal-safe: no logging, locks, or network I/O here.
        # Ignore repeated SIGTERMs once preemption or shutdown termination is already in flight.
        if self._preempted or self._terminated:
            return
        self._preempted = True
        msg = f"Preempted by signal {signum}"
        raise PreemptionError(msg)

    def __enter__(self) -> Self:
        timer = threading.Timer(self._max_runtime_s, self._on_timeout)
        timer.daemon = True
        self._timer = timer
        timer.start()
        if threading.current_thread() is threading.main_thread():
            self._prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, self._on_sigterm)
            self._installed_sigterm = True
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._installed_sigterm:
            prev_handler = cast(
                "Callable[[int, FrameType | None], object] | int | None",
                self._prev_sigterm,
            )
            signal.signal(signal.SIGTERM, prev_handler)
            self._installed_sigterm = False


class _DryBlock(nn.Module):
    def __init__(self, d_model: int, gen: torch.Generator) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.fc2 = nn.Linear(d_model * 2, d_model)
        with torch.no_grad():
            self.fc1.weight.normal_(0.0, 0.25, generator=gen)
            self.fc1.bias.zero_()
            self.fc2.weight.normal_(0.0, 0.25, generator=gen)
            self.fc2.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.3 * self.fc2(torch.nn.functional.gelu(self.fc1(self.norm(x))))


class _DryCausalProxy(nn.Module):
    def __init__(self, d_model: int = _DRY_D_MODEL, *, seed: int = 0) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.layer0 = _DryBlock(d_model, gen)
        self.layer1 = _DryBlock(d_model, gen)
        self.layer2 = _DryBlock(d_model, gen)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.layer1(self.layer0(x)))


class _DryPerturbedProxy(nn.Module):
    def __init__(self, base: _DryCausalProxy, jitter: float) -> None:
        super().__init__()
        self.layer0 = self._wrap(base.layer0, jitter * 0.4)
        self.layer1 = self._wrap(base.layer1, jitter * 1.1)
        self.layer2 = self._wrap(base.layer2, jitter * 0.8)

    def _wrap(self, block: _DryBlock, scale: float) -> nn.Module:
        class _PerturbedBlock(nn.Module):
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = block(x)
                max_abs = out.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
                step = (2.0 * max_abs) / 15.0
                quant = torch.round(out / step) * step
                return (1.0 - scale) * out + scale * quant

        return _PerturbedBlock()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(self.layer1(self.layer0(x)))


def _run_dry_v030_study(spec: V030StudySpec, *, seed: int) -> DiffReport:
    idx_offset = V030_STUDY_IDS.index(spec.study_id) * 17
    base = _DryCausalProxy(d_model=_DRY_D_MODEL, seed=seed + idx_offset).eval()
    perturbed = _DryPerturbedProxy(base, jitter=spec.dry_run_jitter).eval()
    gen = torch.Generator().manual_seed(seed + idx_offset + 5)
    lm_head = torch.randn((_DRY_VOCAB, _DRY_D_MODEL), generator=gen) * 0.25
    inputs = torch.randn((_DRY_SAMPLES, _DRY_D_MODEL), generator=gen)
    cfg = DiffConfig(
        engine="statistical",
        probes=_DRY_PROBES,
        seed=seed,
        chunk_size=32,
        study_id=spec.study_id,
        title=f"{spec.title} (Dry-Run Proxy)",
        description=f"{spec.description} [Dry-run CPU proxy — not live GPU measurements.]",
        model_a_id=f"{spec.model_a.repo_or_path}#dry-run-proxy",
        model_b_id=f"{spec.model_b.repo_or_path}#dry-run-proxy",
    )
    return diff_modules(
        base,
        perturbed,
        inputs,
        layer_names=["layer0", "layer1", "layer2"],
        config=cfg,
        lm_head_a=lm_head,
        lm_head_b=lm_head,
        is_quantized_b=spec.is_quantized_b_proxy,
    )


def resolve_lm_eval_backend_and_args(
    spec: HFModelSpec,
    *,
    tokenizer_repo: str | None = None,
    default_backend: str = "vllm",
) -> tuple[str, str]:
    """Select the compatible ``lm_eval`` backend and ``--model_args`` for ``spec``."""
    if spec.quantize_nf4 or spec.quantize_mode == "nf4":
        compute_dtype = "bfloat16" if spec.dtype == "auto" else spec.dtype
        return (
            "hf",
            (
                f"pretrained={spec.repo_or_path},dtype={compute_dtype},"
                "load_in_4bit=True,bnb_4bit_quant_type=nf4,"
                f"bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype={compute_dtype}"
            ),
        )
    if spec.gguf_file is not None:
        gguf_dtype = "bfloat16" if spec.dtype == "auto" else spec.dtype
        parts = [
            f"pretrained={spec.repo_or_path}",
            f"dtype={gguf_dtype}",
            f"gguf_file={spec.gguf_file}",
        ]
        if tokenizer_repo is not None:
            parts.append(f"tokenizer={tokenizer_repo}")
        return ("hf", ",".join(parts))
    return (default_backend, f"pretrained={spec.repo_or_path},dtype={spec.dtype}")


def _reset_cuda_peak_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _build_killswitch_config(
    *,
    dry_run: bool,
    allow_no_killswitch: bool = False,
) -> E2EKillSwitchConfig | None:
    try:
        return E2EKillSwitchConfig.from_env()
    except ValueError as exc:
        if dry_run:
            return E2EKillSwitchConfig(
                api_key="dry-run-key",
                auth_token="dry-run-token",  # noqa: S106
                project_id="dry-run-project",
                node_id="dry-run-node",
            )
        if allow_no_killswitch:
            logger.warning(
                "E2E kill-switch env vars missing/invalid (%s); continuing because "
                "--allow-no-killswitch was explicitly set.",
                exc,
            )
            return None
        msg = (
            f"Invalid or missing E2E kill-switch configuration in live mode ({exc}). "
            "Export E2E_API_KEY, E2E_AUTH_TOKEN, E2E_PROJECT_ID, and E2E_NODE_ID, "
            "or pass --allow-no-killswitch explicitly."
        )
        raise ValueError(msg) from None


def _run_smoke_item_quant_specs(*, dry_run: bool) -> dict[str, object]:
    for spec in V030_STUDY_SPECS:
        if spec.model_b.gguf_file is not None:
            validate_gguf_filename(spec.model_b.gguf_file)
    if dry_run:
        return {
            "name": "quant_loaders_and_gguf",
            "status": "pass",
            "detail": f"Validated {len(V030_STUDY_SPECS)} HFModelSpecs and exact GGUF filenames.",
        }
    missing: list[str] = []
    for pkg in ("transformers", "bitsandbytes", "compressed_tensors", "gguf", "gptqmodel"):
        try:
            importlib.import_module(pkg)
        except ModuleNotFoundError:
            missing.append(pkg)
    if missing:
        return {
            "name": "quant_loaders_and_gguf",
            "status": "fail",
            "detail": f"Missing quantization dependencies: {', '.join(missing)}",
        }
    return {
        "name": "quant_loaders_and_gguf",
        "status": "pass",
        "detail": "All quant loader packages & exact GGUF filenames verified.",
    }


def _run_smoke_item_rmsnorm_dual_jvp() -> dict[str, object]:
    qwen_mod = importlib.import_module("transformers.models.qwen2.modeling_qwen2")
    rms_cls = cast("type[nn.Module]", getattr(qwen_mod, "Qwen2RMSNorm"))  # noqa: B009
    norm = rms_cls(128, eps=1e-6).to(device="cuda", dtype=torch.bfloat16).eval()
    x = torch.randn((2, 128), device="cuda", dtype=torch.bfloat16)
    v = torch.randn((2, 128), device="cuda", dtype=torch.bfloat16)
    with forward_ad.dual_level():
        dual_x = cast("torch.Tensor", getattr(forward_ad, "make_dual")(x, v))  # noqa: B009
        dual_y = cast("torch.Tensor", norm(dual_x))
        _, tangent = cast(
            "tuple[torch.Tensor, torch.Tensor | None]",
            getattr(forward_ad, "unpack_dual")(dual_y),  # noqa: B009
        )
    ok = tangent is not None and bool(torch.isfinite(tangent).all().item())
    return {
        "name": "qwen2_rmsnorm_dual_jvp",
        "status": "pass" if ok else "fail",
        "detail": (
            "Qwen2RMSNorm forward_ad.dual_level tangent finite." if ok else "Non-finite tangent."
        ),
    }


def _run_smoke_item_final_norm_degeneracy(seed: int) -> dict[str, object]:
    report = diff_hf_models(
        HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
        HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, quantize_nf4=True, dtype="float32"),
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=4,
        seq_len=32,
        seed=seed,
        apply_final_norm=True,
        sequential=True,
        study_id="smoke-final-norm-check",
    )
    degen_count = sum(1 for layer in report.layers if layer.degenerate_flag)
    return {
        "name": "apply_final_norm_degeneracy",
        "status": "pass" if degen_count == 0 else "fail",
        "detail": f"degenerate_layers={degen_count} across {len(report.layers)} layers.",
    }


def _extract_module_by_name(model: nn.Module, layer_name: str) -> nn.Module:
    named = dict(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
    if layer_name not in named:
        msg = f"Discovered layer {layer_name!r} missing from model.named_modules()."
        raise KeyError(msg)
    return named[layer_name]


def _infer_fd_sweep_hidden_size(model: nn.Module) -> int:
    cfg_obj = getattr(model, "config", None)
    raw_hidden = getattr(cfg_obj, "hidden_size", None)
    if isinstance(raw_hidden, int) and not isinstance(raw_hidden, bool) and raw_hidden > 0:
        return raw_hidden
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
        except NotImplementedError:
            emb = None
        weight = getattr(emb, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.ndim == 2 and int(weight.shape[1]) > 0:  # noqa: PLR2004
            return int(weight.shape[1])
    for mod in model.modules():
        if isinstance(mod, nn.Linear) and int(mod.in_features) > 0:
            return int(mod.in_features)
    return 3584


def _build_fd_sweep_inputs(  # noqa: PLR0913
    model: nn.Module,
    *,
    d_model: int,
    device: torch.device,
    model_dtype: torch.dtype,
    gen: torch.Generator,
    prefix_len: int = _FD_SWEEP_PREFIX_LEN,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic embedding-scale prefix and target token for FD ULP calibration."""
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
        except NotImplementedError:
            emb = None
        weight = getattr(emb, "weight", None)
        if (
            isinstance(emb, nn.Module)
            and isinstance(weight, torch.Tensor)
            and weight.device.type != "meta"
            and weight.is_floating_point()
            and weight.ndim == 2  # noqa: PLR2004
            and int(weight.shape[0]) > 0
            and int(weight.shape[1]) == d_model
        ):
            vocab_size = int(weight.shape[0])
            total_len = prefix_len + 1
            stride = 131
            while vocab_size > 1 and math.gcd(stride, vocab_size) != 1:
                stride += 2
            offset = 101 % vocab_size
            token_ids = torch.tensor(
                [[(idx * stride + offset) % vocab_size for idx in range(total_len)]],
                device=weight.device,
                dtype=torch.long,
            )
            try:
                with torch.no_grad():
                    embeds: object = emb(token_ids)
            except (RuntimeError, ValueError, TypeError):
                embeds = None
            if (
                isinstance(embeds, torch.Tensor)
                and embeds.ndim == 3  # noqa: PLR2004
                and int(embeds.shape[1]) == total_len
                and int(embeds.shape[2]) == d_model
            ):
                prefix_embeds = embeds[:, :-1, :].detach().to(device=device, dtype=model_dtype)
                x_input = embeds[:, -1, :].detach().to(device=device, dtype=model_dtype)
                prefix_rms = float(prefix_embeds.to(torch.float32).pow(2).mean().sqrt().item())
                x_rms = float(x_input.to(torch.float32).pow(2).mean().sqrt().item())
                if (
                    bool(torch.isfinite(prefix_embeds).all().item())
                    and bool(torch.isfinite(x_input).all().item())
                    and math.isfinite(prefix_rms)
                    and prefix_rms > 0.0
                    and math.isfinite(x_rms)
                    and x_rms > 0.0
                ):
                    return prefix_embeds, x_input

    scale = 1.0 / math.sqrt(float(d_model))
    prefix_embeds = (
        torch.randn(
            (1, prefix_len, d_model),
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        * scale
    ).to(dtype=model_dtype)
    x_input = (
        torch.randn(
            (1, d_model),
            device=device,
            generator=gen,
            dtype=torch.float32,
        )
        * scale
    ).to(dtype=model_dtype)
    return prefix_embeds, x_input


def _sweep_layer_fd_multipliers(  # noqa: PLR0913
    model: nn.Module,
    layer_name: str,
    prefix_embeds: torch.Tensor,
    x_input: torch.Tensor,
    basis: torch.Tensor,
    *,
    model_dtype: torch.dtype,
    d_model: int,
    probes: int,
    accepts_use_cache: bool,
) -> tuple[dict[str, float], str]:
    target_mod = _extract_module_by_name(model, layer_name)
    captured: list[torch.Tensor] = []

    def _hook(_mod: nn.Module, _inp: object, out: object) -> None:
        raw: object = cast("tuple[object, ...]", out)[0] if isinstance(out, tuple) else out
        if not isinstance(raw, torch.Tensor):
            msg = f"Expected Tensor output from {layer_name!r}, got {type(raw)!r}."
            raise TypeError(msg)
        captured.append(raw[:, -1, :] if raw.ndim == 3 else raw)  # noqa: PLR2004

    def _layer_fn(inp: torch.Tensor) -> torch.Tensor:
        captured.clear()
        last_tok = inp.to(dtype=model_dtype).unsqueeze(1)
        prefix = prefix_embeds.detach().to(device=last_tok.device, dtype=model_dtype)
        prefix = prefix.expand(int(last_tok.shape[0]), -1, -1)
        embeds = torch.cat((prefix, last_tok), dim=1)
        handle = target_mod.register_forward_hook(_hook)
        try:
            if accepts_use_cache:
                model(inputs_embeds=embeds, use_cache=False)
            else:
                model(inputs_embeds=embeds)
        finally:
            handle.remove()
        if not captured:
            msg = f"Forward hook on {layer_name!r} did not capture an output tensor."
            raise RuntimeError(msg)
        return captured[0]

    exact_res = compute_tangents(
        _layer_fn,
        x_input,
        basis,
        force_backend="exact_dual_jvp",
    )
    if exact_res.backend != "exact_dual_jvp":
        return (
            {f"{int(mult)}x": float("inf") for mult in _FD_SWEEP_MULTIPLIERS},
            exact_res.backend,
        )

    exact = exact_res.tangents.to(torch.float64)
    raw_exact_norm = float(exact.pow(2).sum().sqrt().item())
    if (
        not bool(torch.isfinite(exact).all().item())
        or not math.isfinite(raw_exact_norm)
        or raw_exact_norm <= 0.0
    ):
        return (
            {f"{int(mult)}x": float("inf") for mult in _FD_SWEEP_MULTIPLIERS},
            exact_res.backend,
        )

    exact_norm = exact.pow(2).sum().sqrt()
    rms = float(x_input.to(torch.float32).pow(2).mean().sqrt().item())
    x_f32 = x_input.to(torch.float32)

    layer_errors: dict[str, float] = {}
    base_step = FD_REL_STEP * max(rms, MIN_RMS_FLOOR)
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        for mult in _FD_SWEEP_MULTIPLIERS:
            scaled_ulp = ulp_fd_step(d_model, rms, model_dtype) * (mult / FD_ULP_MULTIPLIER)
            step = max(base_step, scaled_ulp)
            fd_cols: list[torch.Tensor] = []
            for idx in range(probes):
                direction = basis[:, idx].unsqueeze(0)
                y_pos = _layer_fn(x_f32 + step * direction).to(torch.float64)
                y_neg = _layer_fn(x_f32 - step * direction).to(torch.float64)
                fd_cols.append((y_pos - y_neg) / (2.0 * step))
            approx = torch.stack(fd_cols, dim=-1)
            rel_err = float(((approx - exact).pow(2).sum().sqrt() / exact_norm).item())
            layer_errors[f"{int(mult)}x"] = rel_err if math.isfinite(rel_err) else float("inf")
    return layer_errors, exact_res.backend


def run_fd_ulp_sweep(model: nn.Module | None = None) -> dict[str, object]:
    """Run the 4x/6x/8x FD ULP sweep on discovered layers of a loaded Qwen model."""
    owns_model = model is None
    target_model = (
        load_hf_model(
            HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16"),
            task="causal-lm",
        )
        if model is None
        else model
    )
    try:
        target_model.eval()
        sample_layers = discover_layers(target_model, max_layers=2)
        first_float_param = next(
            (
                param
                for param in target_model.parameters()
                if param.is_floating_point() and param.device.type != "meta"
            ),
            None,
        )
        if first_float_param is None:
            msg = "Loaded model has no floating-point parameters for FD ULP sweep."
            raise ValueError(msg)
        device = first_float_param.device
        model_dtype = first_float_param.dtype
        d_model = _infer_fd_sweep_hidden_size(target_model)
        accepts_use_cache = model_accepts_use_cache(target_model)
        probes = 4
        gen = torch.Generator(device=device).manual_seed(0)
        prefix_embeds, x_input = _build_fd_sweep_inputs(
            target_model,
            d_model=d_model,
            device=device,
            model_dtype=model_dtype,
            gen=gen,
        )
        raw_basis = torch.randn(
            (d_model, probes), device=device, generator=gen, dtype=torch.float32
        )
        basis = raw_basis / raw_basis.pow(2).sum(dim=0, keepdim=True).sqrt().clamp_min(1e-8)

        per_layer: dict[str, dict[str, float]] = {}
        fallback_backends: dict[str, str] = {}
        worst_by_mult: dict[str, float] = {f"{int(m)}x": 0.0 for m in _FD_SWEEP_MULTIPLIERS}
        for layer_name in sample_layers:
            layer_errs, exact_backend = _sweep_layer_fd_multipliers(
                target_model,
                layer_name,
                prefix_embeds,
                x_input,
                basis,
                model_dtype=model_dtype,
                d_model=d_model,
                probes=probes,
                accepts_use_cache=accepts_use_cache,
            )
            per_layer[layer_name] = layer_errs
            if exact_backend != "exact_dual_jvp":
                fallback_backends[layer_name] = exact_backend
            for key, err in layer_errs.items():
                if not math.isfinite(err) or not math.isfinite(worst_by_mult[key]):
                    worst_by_mult[key] = float("inf")
                else:
                    worst_by_mult[key] = max(worst_by_mult[key], err)

        best = min(worst_by_mult, key=lambda key: worst_by_mult[key])
        best_err = worst_by_mult[best]
        ok = not fallback_backends and math.isfinite(best_err) and best_err < 0.05  # noqa: PLR2004
        detail = f"best={best} worst={worst_by_mult} layers={per_layer}"
        if fallback_backends:
            detail = f"{detail} fallback_backends={fallback_backends}"
        return {
            "name": "fd_ulp_sweep",
            "status": "pass" if ok else "fail",
            "detail": detail,
        }
    finally:
        if owns_model:
            del target_model
            _reset_cuda_peak_memory()


def _combined_output_tail(
    stdout: str | None,
    stderr: str | None,
    *,
    limit: int = 500,
) -> str:
    s_out = stdout.strip() if stdout else ""
    s_err = stderr.strip() if stderr else ""
    if s_out and s_err:
        half = max(1, limit // 2)
        return f"stdout={s_out[-half:]}\nstderr={s_err[-half:]}"
    return (s_out or s_err)[-limit:]


def _run_smoke_item_triton_and_bench(out_dir: Path) -> dict[str, object]:
    pytest_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "cuda", "tests/test_fisher_rao_kernel.py", "-q"],
        check=False,
        capture_output=True,
        text=True,
        timeout=_SMOKE_SUBPROC_TIMEOUT_S,
    )
    if pytest_proc.returncode != 0:
        err_tail = _combined_output_tail(pytest_proc.stdout, pytest_proc.stderr)
        return {
            "name": "cuda_triton_tests_and_bench",
            "status": "fail",
            "detail": f"CUDA pytest failed (rc={pytest_proc.returncode}): {err_tail}",
        }
    bench_configs = ((32768, 32, "bench_32k_k32"), (128000, 64, "bench_128k_k64"))
    for vocab_size, probes, stem in bench_configs:
        json_out = out_dir / f"{stem}.json"
        proc = subprocess.run(  # noqa: S603
            [
                sys.executable,
                "-m",
                "scripts.e2e.benchmark_triton",
                "--vocab-size",
                str(vocab_size),
                "--hidden-dim",
                "3584",
                "--probes",
                str(probes),
                "--chunk-size",
                "4096",
                "--json-out",
                str(json_out),
                "--md-out",
                str(out_dir / f"{stem}.md"),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=_SMOKE_SUBPROC_TIMEOUT_S,
        )
        if proc.returncode != 0:
            err_tail = _combined_output_tail(proc.stdout, proc.stderr)
            return {
                "name": "cuda_triton_tests_and_bench",
                "status": "fail",
                "detail": f"benchmark_triton {stem} failed (rc={proc.returncode}): {err_tail}",
            }
        payload = _load_json_dict(json_out)
        if payload is None:
            return {
                "name": "cuda_triton_tests_and_bench",
                "status": "fail",
                "detail": f"benchmark_triton {stem} wrote missing or invalid JSON: {json_out}",
            }
        if payload.get("triton_active") is not True or payload.get("parity_ok") is not True:
            return {
                "name": "cuda_triton_tests_and_bench",
                "status": "fail",
                "detail": (
                    f"benchmark_triton {stem} failed strict check: "
                    f"triton_active={payload.get('triton_active')!r} "
                    f"parity_ok={payload.get('parity_ok')!r}"
                ),
            }
    return {
        "name": "cuda_triton_tests_and_bench",
        "status": "pass",
        "detail": "Passed @pytest.mark.cuda Chan Triton tests + 32k/128k benchmarks.",
    }


def _run_smoke_item_lm_eval(out_dir: Path, eval_bin: str) -> dict[str, object]:
    scores = run_lm_eval(
        model_args=f"pretrained={QWEN7B_INSTRUCT_ID},dtype=bfloat16",
        output_dir=out_dir / "smoke_lm_eval",
        tasks=("gsm8k", "humaneval"),
        eval_bin=eval_bin,
        limit=_SMOKE_LIMIT,
        dry_run=False,
    )
    ok = scores.gsm8k_acc is not None and scores.humaneval_pass1 is not None
    return {
        "name": "lm_eval_limit8_sanity",
        "status": "pass" if ok else "fail",
        "detail": f"gsm8k={scores.gsm8k_acc} humaneval={scores.humaneval_pass1}",
    }


def run_smoke_check(
    *,
    out_dir: Path,
    eval_bin: str = DEFAULT_EVAL_BIN,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    """Execute the 6-item 5-minute CUDA Smoke Gate before launching paid batch runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, object]] = [_run_smoke_item_quant_specs(dry_run=dry_run)]

    smoke_names = (
        "qwen2_rmsnorm_dual_jvp",
        "apply_final_norm_degeneracy",
        "fd_ulp_sweep",
        "cuda_triton_tests_and_bench",
        "lm_eval_limit8_sanity",
    )
    if dry_run:
        checks.extend(
            {"name": name, "status": "skipped", "detail": "dry-run on non-CUDA host."}
            for name in smoke_names
        )
        overall_ok = all(item["status"] in {"pass", "skipped"} for item in checks)
    elif not torch.cuda.is_available():
        checks.extend(
            {"name": name, "status": "fail", "detail": "CUDA device unavailable."}
            for name in smoke_names
        )
        overall_ok = False
    else:
        live_runners: list[tuple[str, Callable[[], dict[str, object]]]] = [
            ("qwen2_rmsnorm_dual_jvp", _run_smoke_item_rmsnorm_dual_jvp),
            ("apply_final_norm_degeneracy", lambda: _run_smoke_item_final_norm_degeneracy(seed)),
            ("fd_ulp_sweep", run_fd_ulp_sweep),
            ("cuda_triton_tests_and_bench", lambda: _run_smoke_item_triton_and_bench(out_dir)),
            ("lm_eval_limit8_sanity", lambda: _run_smoke_item_lm_eval(out_dir, eval_bin)),
        ]
        for check_name, runner in live_runners:
            try:
                checks.append(runner())
            except Exception as exc:  # noqa: BLE001
                checks.append({"name": check_name, "status": "fail", "detail": str(exc)})
        overall_ok = all(item["status"] == "pass" for item in checks)

    report: dict[str, object] = {
        "generated_at_utc": datetime.now(tz=UTC).isoformat(),
        "dry_run": dry_run,
        "overall_ok": overall_ok,
        "checks": checks,
    }
    (out_dir / "smoke_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for item in checks:
        print(f"[SMOKE] {item['name']}: {str(item['status']).upper()} — {item['detail']}")
    return report


def _resolve_gpu_label(explicit: str | None, *, dry_run: bool) -> str:
    if explicit is not None and explicit.strip():
        return explicit.strip()
    if dry_run:
        return "CPU Dry-Run"
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def _write_dry_run_eval_records(
    evals_dir: Path,
    selected_specs: Sequence[V030StudySpec],
) -> None:
    if any(spec.track == 1 for spec in selected_specs):
        write_eval_record(
            evals_dir / "anchor.json",
            {
                "variant": "bf16-anchor",
                "family": "quantization",
                "bits": 16.0,
                "vram_gb": 15.2,
                "wikitext2_ppl": 6.02,
                "gsm8k_acc": 89.0,
                "humaneval_pass1": 80.5,
                "notes": "Dry-run synthetic proxy anchor — not live GPU output.",
                "dry_run": True,
            },
        )
    for spec in selected_specs:
        write_eval_record(
            evals_dir / f"{spec.study_id}.json",
            {
                "study_id": spec.study_id,
                "variant": spec.variant,
                "family": spec.family,
                "bits": spec.bits,
                "vram_gb": spec.dry_run_vram_gb,
                "wikitext2_ppl": spec.dry_run_ppl,
                "gsm8k_acc": spec.dry_run_gsm8k,
                "humaneval_pass1": spec.dry_run_humaneval,
                "notes": "Dry-run synthetic proxy — not live GPU output.",
                "dry_run": True,
            },
        )


def _require_requested_eval_scores(
    scores: EvalScores,
    tasks: Sequence[str],
    *,
    label: str,
) -> None:
    lowered = [task.lower() for task in tasks]
    missing: list[str] = []
    if any("gsm8k" in task for task in lowered) and scores.gsm8k_acc is None:
        missing.append("gsm8k")
    if any("humaneval" in task for task in lowered) and scores.humaneval_pass1 is None:
        missing.append("humaneval")
    if missing:
        msg = (
            f"Live lm_eval for {label!r} returned None for requested task(s): "
            f"{', '.join(missing)} (raw_files={scores.raw_files!r})."
        )
        raise RuntimeError(msg)


def _eval_and_write_live_record(
    spec: V030StudySpec,
    evals_dir: Path,
    *,
    eval_bin: str,
    model_backend: str,
) -> None:
    ppl_val: float | None = None
    gsm_val: float | None = None
    hum_val: float | None = None
    vram_gb = 0.0

    if spec.eval_target == "model_b":
        transformers_mod = importlib.import_module("transformers")
        auto_tok = cast("object", getattr(transformers_mod, "AutoTokenizer"))  # noqa: B009
        tok_loader = cast("Callable[..., object]", getattr(auto_tok, "from_pretrained"))  # noqa: B009

        _reset_cuda_peak_memory()
        model_b = load_hf_model(spec.model_b, task="causal-lm")
        try:
            tok_repo = (
                spec.model_a.repo_or_path
                if spec.model_b.gguf_file is not None
                else spec.model_b.repo_or_path
            )
            tok_rev = (
                spec.model_a.revision
                if spec.model_b.gguf_file is not None
                else spec.model_b.revision
            )
            tok = tok_loader(tok_repo, revision=tok_rev, trust_remote_code=False)
            ppl_val = compute_wikitext2_ppl(model_b, tok)
            vram_gb = measure_cuda_vram_gb()
        finally:
            del model_b
            _reset_cuda_peak_memory()

        resolved_backend, model_args = resolve_lm_eval_backend_and_args(
            spec.model_b,
            tokenizer_repo=(
                spec.model_a.repo_or_path if spec.model_b.gguf_file is not None else None
            ),
            default_backend=model_backend,
        )
        eval_tasks = ("gsm8k", "humaneval")
        scores = run_lm_eval(
            model_args=model_args,
            output_dir=evals_dir / f"raw_{spec.study_id}",
            tasks=eval_tasks,
            eval_bin=eval_bin,
            model_backend=resolved_backend,
            dry_run=False,
        )
        _require_requested_eval_scores(scores, eval_tasks, label=spec.study_id)
        gsm_val = scores.gsm8k_acc
        hum_val = scores.humaneval_pass1

    write_eval_record(
        evals_dir / f"{spec.study_id}.json",
        {
            "study_id": spec.study_id,
            "variant": spec.variant,
            "family": spec.family,
            "bits": spec.bits,
            "vram_gb": vram_gb,
            "wikitext2_ppl": ppl_val,
            "gsm8k_acc": gsm_val,
            "humaneval_pass1": hum_val,
            "notes": spec.description,
            "dry_run": False,
        },
    )


def _eval_and_write_anchor(evals_dir: Path, *, eval_bin: str, model_backend: str) -> None:
    anchor_path = evals_dir / "anchor.json"
    if _has_valid_live_anchor(anchor_path):
        return
    transformers_mod = importlib.import_module("transformers")
    auto_tok = cast("object", getattr(transformers_mod, "AutoTokenizer"))  # noqa: B009
    tok_loader = cast("Callable[..., object]", getattr(auto_tok, "from_pretrained"))  # noqa: B009

    anchor_spec = HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, dtype="bfloat16")
    _reset_cuda_peak_memory()
    model = load_hf_model(anchor_spec, task="causal-lm")
    try:
        tok = tok_loader(
            anchor_spec.repo_or_path, revision=anchor_spec.revision, trust_remote_code=False
        )
        ppl_val = compute_wikitext2_ppl(model, tok)
        vram_gb = measure_cuda_vram_gb()
    finally:
        del model
        _reset_cuda_peak_memory()

    resolved_backend, model_args = resolve_lm_eval_backend_and_args(
        anchor_spec,
        default_backend=model_backend,
    )
    eval_tasks = ("gsm8k", "humaneval")
    scores = run_lm_eval(
        model_args=model_args,
        output_dir=evals_dir / "raw_anchor",
        tasks=eval_tasks,
        eval_bin=eval_bin,
        model_backend=resolved_backend,
        dry_run=False,
    )
    _require_requested_eval_scores(scores, eval_tasks, label="bf16-anchor")
    write_eval_record(
        anchor_path,
        {
            "variant": "bf16-anchor",
            "family": "quantization",
            "bits": 16.0,
            "vram_gb": vram_gb,
            "wikitext2_ppl": ppl_val,
            "gsm8k_acc": scores.gsm8k_acc,
            "humaneval_pass1": scores.humaneval_pass1,
            "notes": "BF16 anchor baseline (Qwen/Qwen2.5-7B-Instruct).",
            "dry_run": False,
        },
    )


def _repos_needed_after(
    remaining: Sequence[V030StudySpec],
    *,
    current_track: Literal[1, 2],
    has_cached_instruct_a: bool,
) -> set[str]:
    """Return repos still needed within ``current_track`` so peak disk stays ``<= 16 GB``."""
    needed: set[str] = set()
    for spec in remaining:
        if spec.track != current_track:
            continue
        needed.add(spec.model_b.repo_or_path)
        if not (has_cached_instruct_a and spec.model_a.repo_or_path == QWEN7B_INSTRUCT_ID):
            needed.add(spec.model_a.repo_or_path)
    return needed


@dataclass(frozen=True, slots=True)
class V030RunOptions:
    """Execution parameters for :func:`run_v030_batch`."""

    seed: int = 42
    max_runtime_s: float = DEFAULT_MAX_RUNTIME_S
    hf_home: Path | None = None
    eval_bin: str = DEFAULT_EVAL_BIN
    model_backend: str = "vllm"
    skip_eval: bool = False
    skip_prune: bool = False
    r2_prefix: str | None = None
    hf_repo: str | None = None
    allow_poweroff_fallback: bool = True
    allow_no_killswitch: bool = False
    probes: int = _DEFAULT_PROBES
    samples: int = _DEFAULT_SAMPLES
    max_layers: int = _DEFAULT_MAX_LAYERS
    seq_len: int = _DEFAULT_SEQ_LEN
    gpu_label: str | None = None


def run_v030_batch(  # noqa: C901, PLR0912, PLR0913, PLR0915
    *,
    out_dir: Path,
    study_ids: Sequence[str] = V030_STUDY_IDS,
    dry_run: bool = False,
    seed: int = 42,
    max_runtime_s: float = DEFAULT_MAX_RUNTIME_S,
    hf_home: Path | None = None,
    eval_bin: str = DEFAULT_EVAL_BIN,
    skip_eval: bool = False,
    skip_prune: bool = False,
    allow_poweroff_fallback: bool = True,
    allow_no_killswitch: bool = False,
    options: V030RunOptions | None = None,
) -> V030BatchSummary:
    """Execute v0.3.0 Track 1 + Track 2 studies with atomic resume, pruning, and watchdog."""
    t0 = time.perf_counter()
    opts = (
        options
        if options is not None
        else V030RunOptions(
            seed=seed,
            max_runtime_s=max_runtime_s,
            hf_home=hf_home,
            eval_bin=eval_bin,
            skip_eval=skip_eval,
            skip_prune=skip_prune,
            allow_poweroff_fallback=allow_poweroff_fallback,
            allow_no_killswitch=allow_no_killswitch,
        )
    )
    unknown = [sid for sid in study_ids if sid not in _STUDY_BY_ID]
    if unknown:
        msg = f"Unknown v0.3.0 study ID(s): {', '.join(unknown)}"
        raise ValueError(msg)

    selected_specs = [_STUDY_BY_ID[sid] for sid in study_ids]
    reports_root = out_dir / "reports"
    atlas_dir = out_dir / "atlas"
    evals_dir = out_dir / "evals"
    cache_dir = out_dir / "cache"
    reports_root.mkdir(parents=True, exist_ok=True)
    evals_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    anchor_cache_npz = cache_dir / "qwen7b_instruct_bf16.npz"
    ks_cfg = _build_killswitch_config(
        dry_run=dry_run,
        allow_no_killswitch=opts.allow_no_killswitch,
    )
    completed_studies: list[str] = []
    skipped_studies: list[str] = []
    preempted = False
    pruned_bytes = 0
    atlas_manifest_path: Path | None = None
    leaderboard_path: Path | None = None
    verified_checksum_count = 0
    termination_result: TerminationResult | None = None

    with RuntimeWatchdog(
        max_runtime_s=opts.max_runtime_s,
        kill_switch_cfg=ks_cfg,
        dry_run=dry_run,
        allow_poweroff_fallback=opts.allow_poweroff_fallback and not dry_run,
    ) as watchdog:
        try:
            completed_dirs: list[Path] = []
            require_eval_record = not dry_run and not opts.skip_eval
            for idx, spec in enumerate(selected_specs):
                if watchdog.expired or watchdog.preempted:
                    preempted = True
                    break

                study_dir = reports_root / spec.study_id
                eval_record_path = (
                    evals_dir / f"{spec.study_id}.json" if require_eval_record else None
                )
                if _is_study_completed(
                    study_dir,
                    spec.study_id,
                    eval_record_path=eval_record_path,
                    dry_run=dry_run,
                ):
                    logger.info("Skipping completed study %s.", spec.study_id)
                    skipped_studies.append(spec.study_id)
                    completed_dirs.append(study_dir)
                    continue

                if dry_run:
                    report = _run_dry_v030_study(spec, seed=opts.seed)
                else:
                    use_cache = (
                        spec.model_a.repo_or_path == QWEN7B_INSTRUCT_ID
                        and not spec.model_a.quantize_nf4
                        and spec.model_a.gguf_file is None
                    )
                    report = diff_hf_models(
                        spec.model_a,
                        spec.model_b,
                        engine="statistical",
                        max_layers=opts.max_layers,
                        probes=opts.probes,
                        samples=opts.samples,
                        seq_len=opts.seq_len,
                        seed=opts.seed,
                        apply_final_norm=True,
                        sequential=True,
                        cache_model_a=anchor_cache_npz if use_cache else None,
                        study_id=spec.study_id,
                        title=spec.title,
                        description=spec.description,
                    )

                write_report_parquet(report, study_dir)

                if require_eval_record:
                    if spec.track == 1:
                        _eval_and_write_anchor(
                            evals_dir,
                            eval_bin=opts.eval_bin,
                            model_backend=opts.model_backend,
                        )
                    _eval_and_write_live_record(
                        spec,
                        evals_dir,
                        eval_bin=opts.eval_bin,
                        model_backend=opts.model_backend,
                    )

                _write_completion_marker(study_dir, spec.study_id, dry_run=dry_run)
                completed_studies.append(spec.study_id)
                completed_dirs.append(study_dir)

                if not dry_run and not opts.skip_prune:
                    still_needed = _repos_needed_after(
                        selected_specs[idx + 1 :],
                        current_track=spec.track,
                        has_cached_instruct_a=_has_complete_anchor_cache(anchor_cache_npz),
                    )
                    for repo_id in {spec.model_a.repo_or_path, spec.model_b.repo_or_path}:
                        if repo_id not in still_needed:
                            pruned_bytes += prune_hf_cache_for_repo(repo_id, hf_home=opts.hf_home)

            if completed_dirs and not preempted:
                if dry_run:
                    _write_dry_run_eval_records(evals_dir, selected_specs)
                elif (
                    require_eval_record
                    and any(spec.track == 1 for spec in selected_specs)
                    and not _has_valid_live_anchor(evals_dir / "anchor.json")
                ):
                    _eval_and_write_anchor(
                        evals_dir,
                        eval_bin=opts.eval_bin,
                        model_backend=opts.model_backend,
                    )
                bundle_dirs = (
                    _discover_completed_report_dirs(
                        reports_root,
                        evals_dir,
                        dry_run=dry_run,
                        require_eval_record=require_eval_record,
                    )
                    or completed_dirs
                )
                manifest = build_atlas_bundle(bundle_dirs, atlas_dir)
                _prune_stale_atlas_study_dirs(
                    atlas_dir,
                    {entry.study_id for entry in manifest.studies},
                )
                atlas_manifest_path = atlas_dir / "manifest.json"
                leaderboard_path = atlas_dir / "leaderboard.json"
                build_leaderboard(
                    atlas_dir=atlas_dir,
                    evals_dir=evals_dir,
                    out_path=leaderboard_path,
                    anchor_model=QWEN7B_INSTRUCT_ID,
                    gpu=_resolve_gpu_label(opts.gpu_label, dry_run=dry_run),
                    update_checksums=True,
                    allow_dry_run=dry_run,
                )
                verified_checksum_count = verify_sha256sums(atlas_dir / "SHA256SUMS.txt", atlas_dir)
                for entry in manifest.studies:
                    study_atlas_dir = atlas_dir / entry.study_id
                    verify_sha256sums(study_atlas_dir / "SHA256SUMS.txt", study_atlas_dir)

                if opts.r2_prefix:
                    upload_dir_to_r2(atlas_dir, opts.r2_prefix.rstrip("/"), dry_run=dry_run)
                if opts.hf_repo:
                    upload_dir_to_hf(
                        atlas_dir,
                        opts.hf_repo,
                        path_in_repo="atlas",
                        dry_run=dry_run,
                    )
        except PreemptionError:
            preempted = True
        finally:
            try:
                termination_result = watchdog.trigger_once()
            except PreemptionError:
                preempted = True
                termination_result = watchdog.trigger_once()
            zero_resource_audit_checklist()

    return V030BatchSummary(
        out_dir=out_dir,
        dry_run=dry_run,
        completed_studies=completed_studies,
        skipped_studies=skipped_studies,
        preempted=preempted,
        atlas_manifest_path=atlas_manifest_path,
        leaderboard_path=leaderboard_path,
        verified_checksum_count=verified_checksum_count,
        pruned_bytes=pruned_bytes,
        termination_result=termination_result,
        elapsed_s=time.perf_counter() - t0,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="v0.3.0 E2E Spot 7B quantization & reasoning study runner.",
    )
    parser.add_argument("--out", type=Path, default=Path("./e2e_v030_artifacts"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-check", action="store_true")
    parser.add_argument(
        "--studies",
        nargs="+",
        default=None,
        choices=list(V030_STUDY_IDS),
    )
    parser.add_argument("--tracks", nargs="+", type=int, choices=[1, 2], default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-runtime-s", type=float, default=DEFAULT_MAX_RUNTIME_S)
    parser.add_argument("--hf-home", type=Path, default=None)
    parser.add_argument("--eval-bin", type=str, default=DEFAULT_EVAL_BIN)
    parser.add_argument("--model-backend", type=str, default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-prune", action="store_true")
    parser.add_argument("--r2-prefix", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--gpu-label", type=str, default=None)
    parser.add_argument("--no-poweroff-fallback", action="store_true")
    parser.add_argument("--allow-no-killswitch", action="store_true")
    parser.add_argument("--probes", type=int, default=_DEFAULT_PROBES)
    parser.add_argument("--samples", type=int, default=_DEFAULT_SAMPLES)
    parser.add_argument("--max-layers", type=int, default=_DEFAULT_MAX_LAYERS)
    parser.add_argument("--seq-len", type=int, default=_DEFAULT_SEQ_LEN)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    if args.smoke_check:
        report = run_smoke_check(
            out_dir=args.out,
            eval_bin=str(args.eval_bin),
            dry_run=bool(args.dry_run),
            seed=int(args.seed),
        )
        return 0 if bool(report["overall_ok"]) else 1

    if args.studies is not None:
        selected = tuple(str(sid) for sid in args.studies)
    elif args.tracks is not None:
        track_set = {int(t) for t in args.tracks}
        selected = tuple(spec.study_id for spec in V030_STUDY_SPECS if spec.track in track_set)
    else:
        selected = V030_STUDY_IDS

    opts = V030RunOptions(
        seed=int(args.seed),
        max_runtime_s=float(args.max_runtime_s),
        hf_home=args.hf_home,
        eval_bin=str(args.eval_bin),
        model_backend=str(args.model_backend),
        skip_eval=bool(args.skip_eval),
        skip_prune=bool(args.skip_prune),
        r2_prefix=args.r2_prefix,
        hf_repo=args.hf_repo,
        allow_poweroff_fallback=not bool(args.no_poweroff_fallback),
        allow_no_killswitch=bool(args.allow_no_killswitch),
        probes=int(args.probes),
        samples=int(args.samples),
        max_layers=int(args.max_layers),
        seq_len=int(args.seq_len),
        gpu_label=args.gpu_label,
    )
    summary = run_v030_batch(
        out_dir=args.out,
        study_ids=selected,
        dry_run=bool(args.dry_run),
        options=opts,
    )
    print(
        f"v0.3.0 batch finished in {summary.elapsed_s:.2f}s | "
        f"completed={len(summary.completed_studies)} skipped={len(summary.skipped_studies)} "
        f"preempted={summary.preempted} verified_sha256={summary.verified_checksum_count} "
        f"pruned_bytes={summary.pruned_bytes}"
    )
    return 143 if summary.preempted else 0


if __name__ == "__main__":
    sys.exit(main())
