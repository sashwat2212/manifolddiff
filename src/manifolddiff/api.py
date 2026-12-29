"""High-level Python SDK orchestrating ManifoldDiff checkpoint geometry comparisons."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import subprocess
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast

import numpy as np
import torch
from torch import nn
from torch.autograd import forward_ad
from torch.nn.attention import SDPBackend, sdpa_kernel

from manifolddiff import __version__
from manifolddiff.engines.continuous import (
    BasisMethod,
    LayerActivationCapture,
    SimpleLinearSSM,
    build_tangent_basis,
)
from manifolddiff.engines.dispatcher import ADBackendName, select_ad_backend
from manifolddiff.io.schema import (
    SCHEMA_VERSION,
    DiffReport,
    LayerMetricsRecord,
    ProvenanceMetadata,
    SampleMetricsRecord,
)
from manifolddiff.kernels.fisher_rao_triton import fisher_rao_pullback
from manifolddiff.metrics.baselines import (
    divergence_gap,
    linear_cka,
    rbf_cka,
    rsa_similarity,
)
from manifolddiff.metrics.bootstrap import bootstrap_ci
from manifolddiff.metrics.spd import SPDMetricsResult, aggregate_msa, compare_spd_metrics

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from contextlib import AbstractContextManager

    from numpy.typing import NDArray

EngineMode = Literal["continuous", "statistical"]
BaselineMode = Literal["all", "cka", "none"]
DemoStudyName = Literal["rich-vs-lazy", "rnn-vs-ssm"]

_logger = logging.getLogger("manifolddiff")
_CHART_SCHEMA: Final[str] = "manifolddiff-chart-v1"
_EXTRACTED_GEO_SCHEMA: Final[str] = "manifolddiff-extracted-geometry-v1"
_MIN_RMS_FLOOR: Final[float] = 1e-6
_FD_WARNING_THRESHOLD: Final[float] = 0.05
_FD_REL_STEP: Final[float] = 1e-3
_NORM_EPS: Final[float] = 1e-12
_FD_ULP_MULTIPLIER: Final[float] = 8.0
_LOW_PRECISION_DTYPES: Final[frozenset[torch.dtype]] = frozenset({torch.float16, torch.bfloat16})
_AD_RANK: dict[ADBackendName, int] = {
    "exact_dual_jvp": 0,
    "local_vjp": 1,
    "central_fd": 2,
}

_make_dual = cast(
    "Callable[[torch.Tensor, torch.Tensor], torch.Tensor]",
    getattr(forward_ad, "make_dual"),  # noqa: B009
)
_unpack_dual = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]",
    getattr(forward_ad, "unpack_dual"),  # noqa: B009
)
_from_numpy = cast(
    "Callable[[NDArray[np.generic]], torch.Tensor]",
    getattr(torch, "from_numpy"),  # noqa: B009
)
_savez = cast("Callable[..., None]", getattr(np, "savez"))  # noqa: B009


def _pick_ad_backend(ad_a: ADBackendName, ad_b: ADBackendName) -> ADBackendName:
    return ad_a if _AD_RANK[ad_a] >= _AD_RANK[ad_b] else ad_b


def _coerce_ad_backend(name: str) -> ADBackendName:
    if name == "exact_dual_jvp":
        return "exact_dual_jvp"
    if name == "local_vjp":
        return "local_vjp"
    if name == "central_fd":
        return "central_fd"
    msg = f"Unsupported AD backend {name!r}."
    raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class DiffConfig:
    """Configuration for a ManifoldDiff comparison run."""

    engine: EngineMode = "continuous"
    probes: int = 16
    seed: int = 42
    damping_eps: float = 1e-5
    basis_method: BasisMethod = "qr"
    force_ad: ADBackendName | Literal["auto"] = "auto"
    baselines: BaselineMode = "all"
    seq_len: int = 1
    audit_fd: bool = True
    chunk_size: int = 4096
    bootstrap_resamples: int = 200
    study_id: str = "manifolddiff-study"
    title: str = "ManifoldDiff Geometry Report"
    description: str = ""
    model_a_id: str = "model_a"
    model_a_revision: str = "local"
    model_b_id: str = "model_b"
    model_b_revision: str = "local"


@dataclass(frozen=True, slots=True)
class ExtractedGeometry:
    """Single-model extracted pullback metrics and activations for sequential diffing."""

    device: str
    dtype: str
    chart_fingerprint: str
    pullbacks: dict[str, torch.Tensor]
    activations: dict[str, torch.Tensor]
    ad_backends: dict[str, str]
    model_id: str
    model_revision: str


def _detect_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return out or "unknown"


def _detect_triton_version() -> str:
    try:
        return metadata.version("triton")
    except metadata.PackageNotFoundError:
        return "not-installed"


def _to_numpy_compatible(tensor: torch.Tensor) -> torch.Tensor:
    cpu_t = tensor.detach().cpu().contiguous()
    if cpu_t.dtype == torch.bfloat16:
        return cpu_t.to(torch.float32)
    return cpu_t


def _compute_chart_fingerprint(
    inputs: torch.Tensor,
    cfg: DiffConfig,
    *,
    chart_extra: str | None = None,
) -> str:
    hasher = hashlib.sha256()
    header = {
        "schema": _CHART_SCHEMA,
        "engine": cfg.engine,
        "probes": cfg.probes,
        "seed": cfg.seed,
        "basis_method": cfg.basis_method,
        "seq_len": cfg.seq_len,
        "inputs_shape": [int(dim) for dim in inputs.shape],
        "chart_extra": chart_extra,
    }
    hasher.update(json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    hasher.update(_to_numpy_compatible(inputs).numpy().tobytes())
    return hasher.hexdigest()


def _geometry_cache_paths(path: str | Path) -> tuple[Path, Path]:
    raw = Path(path)
    npz_path = raw if raw.suffix == ".npz" else Path(f"{raw}.npz")
    meta_path = npz_path.with_name(f"{npz_path.stem}.meta.json")
    return npz_path, meta_path


def save_extracted_geometry(geo: ExtractedGeometry, path: str | Path) -> Path:
    """Persist an :class:`ExtractedGeometry` as zero-pickle ``.npz`` plus ``.meta.json``."""
    npz_path, meta_path = _geometry_cache_paths(path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, NDArray[np.generic]] = {}
    pullback_keys: dict[str, str] = {}
    for idx, (layer_name, tensor) in enumerate(geo.pullbacks.items()):
        key = f"pullback_{idx}"
        pullback_keys[layer_name] = key
        arrays[key] = _to_numpy_compatible(tensor).numpy()

    activation_keys: dict[str, str] = {}
    for idx, (layer_name, tensor) in enumerate(geo.activations.items()):
        key = f"activation_{idx}"
        activation_keys[layer_name] = key
        arrays[key] = _to_numpy_compatible(tensor).numpy()

    _savez(npz_path, **arrays)
    meta_payload = {
        "schema": _EXTRACTED_GEO_SCHEMA,
        "device": geo.device,
        "dtype": geo.dtype,
        "chart_fingerprint": geo.chart_fingerprint,
        "model_id": geo.model_id,
        "model_revision": geo.model_revision,
        "ad_backends": dict(geo.ad_backends),
        "pullback_keys": pullback_keys,
        "activation_keys": activation_keys,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
    return npz_path


def _require_str_field(payload: dict[str, object], key: str, source: Path) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        msg = f"Expected non-empty string field {key!r} in {source}."
        raise ValueError(msg)
    return value


def _require_str_dict(payload: dict[str, object], key: str, source: Path) -> dict[str, str]:
    raw = payload.get(key)
    if not isinstance(raw, dict):
        msg = f"Expected mapping field {key!r} in {source}."
        raise TypeError(msg)
    mapping = cast("dict[object, object]", raw)
    result: dict[str, str] = {}
    for k, v in mapping.items():
        if not isinstance(k, str) or not isinstance(v, str):
            msg = f"Expected string keys and values in {key!r} of {source}."
            raise TypeError(msg)
        result[k] = v
    return result


def load_extracted_geometry(path: str | Path) -> ExtractedGeometry:
    """Load an :class:`ExtractedGeometry` from ``.npz`` (no pickle) + ``.meta.json``."""
    npz_path, meta_path = _geometry_cache_paths(path)
    if not npz_path.is_file():
        msg = f"Extracted geometry cache array file not found: {npz_path}"
        raise FileNotFoundError(msg)
    if not meta_path.is_file():
        msg = f"Extracted geometry metadata file not found: {meta_path}"
        raise FileNotFoundError(msg)

    raw_meta: object = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(raw_meta, dict):
        msg = f"Extracted geometry metadata must be a JSON object: {meta_path}"
        raise TypeError(msg)
    meta = cast("dict[str, object]", raw_meta)
    schema = _require_str_field(meta, "schema", meta_path)
    if schema != _EXTRACTED_GEO_SCHEMA:
        msg = (
            f"Unsupported extracted geometry schema {schema!r}; expected {_EXTRACTED_GEO_SCHEMA!r}."
        )
        raise ValueError(msg)

    device = _require_str_field(meta, "device", meta_path)
    dtype = _require_str_field(meta, "dtype", meta_path)
    chart_fingerprint = _require_str_field(meta, "chart_fingerprint", meta_path)
    model_id = _require_str_field(meta, "model_id", meta_path)
    model_revision = _require_str_field(meta, "model_revision", meta_path)
    ad_backends = _require_str_dict(meta, "ad_backends", meta_path)
    pullback_keys = _require_str_dict(meta, "pullback_keys", meta_path)
    activation_keys = _require_str_dict(meta, "activation_keys", meta_path)

    pullbacks: dict[str, torch.Tensor] = {}
    activations: dict[str, torch.Tensor] = {}
    with np.load(npz_path, allow_pickle=False) as archive:
        available = set(archive.files)
        for layer_name, arr_key in pullback_keys.items():
            if arr_key not in available:
                msg = f"Missing pullback array {arr_key!r} for layer {layer_name!r} in {npz_path}."
                raise ValueError(msg)
            pullbacks[layer_name] = _from_numpy(np.array(archive[arr_key], copy=True))
        for layer_name, arr_key in activation_keys.items():
            if arr_key not in available:
                msg = (
                    f"Missing activation array {arr_key!r} for layer {layer_name!r} in {npz_path}."
                )
                raise ValueError(msg)
            activations[layer_name] = _from_numpy(np.array(archive[arr_key], copy=True))

    return ExtractedGeometry(
        device=device,
        dtype=dtype,
        chart_fingerprint=chart_fingerprint,
        pullbacks=pullbacks,
        activations=activations,
        ad_backends=ad_backends,
        model_id=model_id,
        model_revision=model_revision,
    )


def _validate_x_and_basis(x: torch.Tensor, basis: torch.Tensor) -> tuple[bool, bool]:
    if basis.ndim != 2 or int(basis.shape[1]) <= 0:  # noqa: PLR2004
        msg = f"basis must be 2D with probes > 0, got shape {tuple(basis.shape)}."
        raise ValueError(msg)

    basis_rows = int(basis.shape[0])
    if x.ndim == 1:
        if basis_rows != int(x.shape[0]):
            msg = f"basis rows ({basis_rows}) must match x length ({int(x.shape[0])})."
            raise ValueError(msg)
        return False, False
    if basis_rows == int(x.shape[-1]):
        return True, True
    sample_numel = math.prod(int(dim) for dim in x.shape[1:])
    if basis_rows == sample_numel:
        return True, False
    if basis_rows == x.numel():
        return False, False
    msg = (
        f"basis rows ({basis_rows}) must match x.shape[-1] ({int(x.shape[-1])}), "
        f"per-sample size ({sample_numel}), or x.numel() ({x.numel()})."
    )
    raise ValueError(msg)


def _expand_probe(
    x: torch.Tensor,
    probe_vec: torch.Tensor,
    *,
    batched: bool,
    broadcast_last_dim: bool,
) -> torch.Tensor:
    if x.ndim == 1:
        return probe_vec
    if broadcast_last_dim:
        view_shape = (1,) * (x.ndim - 1) + (int(x.shape[-1]),)
        return probe_vec.view(view_shape).expand_as(x)
    if batched:
        sample_view = (1, *(int(dim) for dim in x.shape[1:]))
        return probe_vec.reshape(sample_view).expand_as(x)
    return probe_vec.reshape(x.shape)


def _flatten_output(y: torch.Tensor, *, batched: bool, batch_size: int) -> torch.Tensor:
    if batched:
        return y.reshape(batch_size, -1)
    return y.reshape(-1)


def _ulp_fd_step(basis_dim: int, rms: float, dtype: torch.dtype) -> float:
    eps_dtype = float(torch.finfo(dtype).eps)
    return _FD_ULP_MULTIPLIER * eps_dtype * math.sqrt(float(basis_dim)) * max(rms, _MIN_RMS_FLOOR)


def _coarser_low_precision_dtype(
    first_dtype: torch.dtype,
    second_dtype: torch.dtype | None,
) -> torch.dtype:
    if second_dtype in _LOW_PRECISION_DTYPES and (
        float(torch.finfo(second_dtype).eps) > float(torch.finfo(first_dtype).eps)
    ):
        return second_dtype
    return first_dtype


def _coarsest_group_out_dtype(
    primals: dict[str, torch.Tensor],
    layer_names: Sequence[str],
) -> torch.dtype | None:
    coarsest: torch.dtype | None = None
    for name in layer_names:
        cand = primals[name].dtype
        if cand in _LOW_PRECISION_DTYPES and (
            coarsest is None or float(torch.finfo(cand).eps) > float(torch.finfo(coarsest).eps)
        ):
            coarsest = cand
    return coarsest


def _make_multi_layer_fn(
    model: nn.Module,
    layer_names: Sequence[str],
) -> Callable[[torch.Tensor], dict[str, torch.Tensor]]:
    def _forward(x: torch.Tensor) -> dict[str, torch.Tensor]:
        with LayerActivationCapture(model, layer_names) as cap:
            _ = model(x)
            missing = [name for name in layer_names if name not in cap.activations]
            if missing:
                msg = f"Target layer {missing[0]!r} did not execute during forward pass."
                raise KeyError(msg)
            return {name: cap.activations[name] for name in layer_names}

    return _forward


def _capture_multi_layer_primals(
    model: nn.Module,
    layer_names: Sequence[str],
    sample_x: torch.Tensor,
) -> dict[str, torch.Tensor]:
    multi_fn = _make_multi_layer_fn(model, layer_names)
    with torch.inference_mode():
        outs = multi_fn(sample_x)
        return {name: out.detach() for name, out in outs.items()}


def _eval_multi_layer_fd(  # noqa: PLR0913
    multi_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    layer_names: Sequence[str],
    x: torch.Tensor,
    basis: torch.Tensor,
    step: float,
    *,
    batched: bool,
    broadcast_last_dim: bool,
) -> dict[str, torch.Tensor]:
    probes = int(basis.shape[1])
    batch_size = int(x.shape[0]) if batched else 1
    inv_two_h = 0.5 / step
    cols_by_layer: dict[str, list[torch.Tensor]] = {name: [] for name in layer_names}

    for j in range(probes):
        direction = _expand_probe(
            x,
            basis[:, j],
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
        delta = direction * step
        pos_outs = multi_fn(x + delta)
        neg_outs = multi_fn(x - delta)
        for name in layer_names:
            y_pos = pos_outs[name]
            y_neg = neg_outs[name]
            if y_pos.dtype in _LOW_PRECISION_DTYPES:
                diff = (y_pos.to(torch.float32) - y_neg.to(torch.float32)) * inv_two_h
            else:
                diff = (y_pos - y_neg) * inv_two_h
            cols_by_layer[name].append(
                _flatten_output(diff, batched=batched, batch_size=batch_size)
            )

    return {name: torch.stack(cols, dim=-1) for name, cols in cols_by_layer.items()}


def _multi_layer_central_fd(  # noqa: PLR0913
    multi_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    layer_names: Sequence[str],
    x: torch.Tensor,
    basis: torch.Tensor,
    primals: dict[str, torch.Tensor],
    *,
    batched: bool,
    broadcast_last_dim: bool,
    audit_fd: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, bool]]:
    out_dtype = _coarsest_group_out_dtype(primals, layer_names)
    d_basis = int(basis.shape[0])

    with torch.inference_mode():
        x_f64 = x.detach().to(torch.float64)
        rms = math.sqrt(float(torch.mean(x_f64 * x_f64).item()))
        base_step = _FD_REL_STEP * max(rms, _MIN_RMS_FLOOR)
        step = (
            max(base_step, _ulp_fd_step(d_basis, rms, out_dtype))
            if out_dtype in _LOW_PRECISION_DTYPES
            else base_step
        )

        if x.dtype in _LOW_PRECISION_DTYPES:
            x_f32 = x.detach().to(torch.float32)
            basis_f32 = basis.detach().to(device=x.device, dtype=torch.float32)
            try:
                tangents_h = _eval_multi_layer_fd(
                    multi_fn,
                    layer_names,
                    x_f32,
                    basis_f32,
                    step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
            except RuntimeError:
                x_eval = x
                basis_eval = basis.detach().to(device=x.device, dtype=x.dtype)
                eff_dtype = _coarser_low_precision_dtype(x.dtype, out_dtype)
                step = max(base_step, _ulp_fd_step(d_basis, rms, eff_dtype))
                tangents_h = _eval_multi_layer_fd(
                    multi_fn,
                    layer_names,
                    x_eval,
                    basis_eval,
                    step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
            else:
                x_eval = x_f32
                basis_eval = basis_f32
                fallback_step = max(base_step, _ulp_fd_step(d_basis, rms, x.dtype))
                zeroed = [
                    name
                    for name in layer_names
                    if float(tangents_h[name].abs().max().item()) == 0.0
                ]
                if zeroed and fallback_step > step:
                    tangents_safe = _eval_multi_layer_fd(
                        multi_fn,
                        zeroed,
                        x_f32,
                        basis_f32,
                        fallback_step,
                        batched=batched,
                        broadcast_last_dim=broadcast_last_dim,
                    )
                    updated_any = False
                    for name in zeroed:
                        if float(tangents_safe[name].abs().max().item()) > 0.0:
                            tangents_h[name] = tangents_safe[name]
                            updated_any = True
                    if updated_any:
                        step = fallback_step
        else:
            x_eval = x
            basis_eval = basis.detach().to(device=x.device, dtype=x.dtype)
            tangents_h = _eval_multi_layer_fd(
                multi_fn,
                layer_names,
                x_eval,
                basis_eval,
                step,
                batched=batched,
                broadcast_last_dim=broadcast_last_dim,
            )

        if not audit_fd:
            return tangents_h, dict.fromkeys(layer_names, False)

        audit_step = step * 2.0 if step > base_step else step * 0.5
        tangents_audit = _eval_multi_layer_fd(
            multi_fn,
            layer_names,
            x_eval,
            basis_eval,
            audit_step,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
        warnings_by_layer: dict[str, bool] = {}
        for name in layer_names:
            diff_f64 = (tangents_h[name] - tangents_audit[name]).to(torch.float64)
            ref_f64 = (
                tangents_audit[name].to(torch.float64)
                if audit_step < step
                else tangents_h[name].to(torch.float64)
            )
            diff_norm = math.sqrt(float(torch.sum(diff_f64 * diff_f64).item()))
            ref_norm = math.sqrt(float(torch.sum(ref_f64 * ref_f64).item()))
            rel_err = 0.0 if diff_norm == 0.0 else diff_norm / max(ref_norm, _NORM_EPS)
            warnings_by_layer[name] = rel_err > _FD_WARNING_THRESHOLD
        return tangents_h, warnings_by_layer


def _multi_layer_exact_dual_jvp(  # noqa: PLR0913
    multi_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    layer_names: Sequence[str],
    x: torch.Tensor,
    basis: torch.Tensor,
    primals: dict[str, torch.Tensor],
    *,
    batched: bool,
    broadcast_last_dim: bool,
    audit_fd: bool,
) -> tuple[dict[str, torch.Tensor], dict[str, ADBackendName], dict[str, bool]]:
    probes = int(basis.shape[1])
    batch_size = int(x.shape[0]) if batched else 1
    cols_by_layer: dict[str, list[torch.Tensor]] = {name: [] for name in layer_names}

    try:
        with (
            torch.inference_mode(mode=False),
            torch.no_grad(),
            sdpa_kernel(SDPBackend.MATH),
            forward_ad.dual_level(),
        ):
            x_primal = x.detach().clone()
            basis_local = basis.detach().to(device=x.device, dtype=x.dtype).clone()
            for j in range(probes):
                tangent_in = _expand_probe(
                    x_primal,
                    basis_local[:, j],
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                dual_in = _make_dual(x_primal, tangent_in)
                dual_outs = multi_fn(dual_in)
                for name in layer_names:
                    primal_out, tangent_out = _unpack_dual(dual_outs[name])
                    if tangent_out is None:
                        tangent_out = torch.zeros_like(primal_out)
                    cols_by_layer[name].append(
                        _flatten_output(tangent_out, batched=batched, batch_size=batch_size)
                    )
    except NotImplementedError:
        fd_tangents, fd_warnings = _multi_layer_central_fd(
            multi_fn,
            layer_names,
            x,
            basis,
            primals,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
            audit_fd=audit_fd,
        )
        return (
            fd_tangents,
            dict.fromkeys(layer_names, "central_fd"),
            fd_warnings,
        )

    return (
        {name: torch.stack(cols, dim=-1) for name, cols in cols_by_layer.items()},
        dict.fromkeys(layer_names, "exact_dual_jvp"),
        dict.fromkeys(layer_names, False),
    )


def _multi_layer_local_vjp(  # noqa: PLR0913
    multi_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    layer_names: Sequence[str],
    x: torch.Tensor,
    basis: torch.Tensor,
    *,
    batched: bool,
    broadcast_last_dim: bool,
) -> dict[str, torch.Tensor]:
    batch_size = int(x.shape[0]) if batched else 1
    results: dict[str, torch.Tensor] = {}

    with torch.inference_mode(mode=False), torch.enable_grad():
        x_req = x.detach().clone()
        x_req.requires_grad = True
        basis_local = basis.detach().to(device=x.device, dtype=x.dtype)
        probes = int(basis_local.shape[1])
        outs = multi_fn(x_req)

        flat_outs: dict[str, torch.Tensor] = {}
        tasks: list[tuple[str, int]] = []
        rows_by_layer: dict[str, list[torch.Tensor]] = {}
        for name in layer_names:
            y_flat = _flatten_output(outs[name], batched=batched, batch_size=batch_size)
            flat_outs[name] = y_flat
            d_out = int(y_flat.shape[-1])
            if not y_flat.requires_grad:
                zero_shape = (batch_size, d_out, probes) if batched else (d_out, probes)
                results[name] = torch.zeros(zero_shape, device=y_flat.device, dtype=y_flat.dtype)
            else:
                rows_by_layer[name] = []
                tasks.extend((name, coord) for coord in range(d_out))

        total_tasks = len(tasks)
        for task_idx, (name, coord) in enumerate(tasks):
            y_flat = flat_outs[name]
            grad_out = torch.zeros_like(y_flat)
            if batched:
                grad_out[:, coord] = 1.0
            else:
                grad_out[coord] = 1.0

            grad_result = cast(
                "tuple[torch.Tensor | None, ...]",
                torch.autograd.grad(
                    y_flat,
                    x_req,
                    grad_outputs=grad_out,
                    retain_graph=task_idx < total_tasks - 1,
                    allow_unused=True,
                ),
            )
            grad_x_opt = grad_result[0]
            grad_x = torch.zeros_like(x_req) if grad_x_opt is None else grad_x_opt
            if batched and broadcast_last_dim:
                d_in = int(x_req.shape[-1])
                grad_summed = grad_x.reshape(batch_size, -1, d_in).sum(dim=1)
                row = torch.matmul(grad_summed, basis_local)
            elif batched:
                row = torch.matmul(grad_x.reshape(batch_size, -1), basis_local)
            else:
                row = torch.matmul(grad_x.reshape(-1), basis_local)
            rows_by_layer[name].append(row.detach())

        for name, rows in rows_by_layer.items():
            results[name] = torch.stack(rows, dim=-2)

    return results


def _compute_multi_layer_tangents(  # noqa: PLR0913
    model: nn.Module,
    layer_names: Sequence[str],
    sample_x: torch.Tensor,
    basis: torch.Tensor,
    primals: dict[str, torch.Tensor],
    *,
    is_quantized: bool,
    config: DiffConfig,
) -> tuple[dict[str, torch.Tensor], dict[str, ADBackendName], dict[str, bool]]:
    batched, broadcast_last_dim = _validate_x_and_basis(sample_x, basis)
    batch_size = int(sample_x.shape[0]) if batched else 1
    grouped: dict[ADBackendName, list[str]] = {
        "exact_dual_jvp": [],
        "local_vjp": [],
        "central_fd": [],
    }
    for name in layer_names:
        primal = primals[name]
        d_out = (
            int(primal.shape[-1])
            if config.engine == "statistical"
            else int(_flatten_output(primal, batched=batched, batch_size=batch_size).shape[-1])
        )
        backend = select_ad_backend(
            is_quantized,
            seq_len=config.seq_len,
            d_out=d_out,
            probes=config.probes,
            force_backend=config.force_ad,
        )
        grouped[backend].append(name)

    tangents_all: dict[str, torch.Tensor] = {}
    backends_all: dict[str, ADBackendName] = {}
    warnings_all: dict[str, bool] = {}

    jvp_layers = grouped["exact_dual_jvp"]
    if jvp_layers:
        t_jvp, b_jvp, w_jvp = _multi_layer_exact_dual_jvp(
            _make_multi_layer_fn(model, jvp_layers),
            jvp_layers,
            sample_x,
            basis,
            primals,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
            audit_fd=config.audit_fd,
        )
        tangents_all.update(t_jvp)
        backends_all.update(b_jvp)
        warnings_all.update(w_jvp)

    vjp_layers = grouped["local_vjp"]
    if vjp_layers:
        t_vjp = _multi_layer_local_vjp(
            _make_multi_layer_fn(model, vjp_layers),
            vjp_layers,
            sample_x,
            basis,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
        tangents_all.update(t_vjp)
        for name in vjp_layers:
            backends_all[name] = "local_vjp"
            warnings_all[name] = False

    fd_layers = grouped["central_fd"]
    if fd_layers:
        t_fd, w_fd = _multi_layer_central_fd(
            _make_multi_layer_fn(model, fd_layers),
            fd_layers,
            sample_x,
            basis,
            primals,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
            audit_fd=config.audit_fd,
        )
        tangents_all.update(t_fd)
        for name in fd_layers:
            backends_all[name] = "central_fd"
        warnings_all.update(w_fd)

    return tangents_all, backends_all, warnings_all


def _pullback_from_layer_tangents(
    hidden: torch.Tensor,
    tangents: torch.Tensor,
    config: DiffConfig,
    *,
    lm_head: torch.Tensor | None,
    lm_head_bias: torch.Tensor | None,
) -> torch.Tensor:
    if config.engine == "statistical":
        if lm_head is None:
            msg = "engine='statistical' requires an lm_head tensor."
            raise ValueError(msg)
        if hidden.ndim not in {1, 2}:
            msg = (
                "Statistical mode requires 1D (d_model,) or 2D (B, d_model) layer outputs, "
                f"got shape {tuple(hidden.shape)}."
            )
            raise ValueError(msg)
        unbatched = hidden.ndim == 1
        hidden_b = hidden.unsqueeze(0) if unbatched else hidden
        tangents_b = tangents.unsqueeze(0) if unbatched else tangents
        metric_b = fisher_rao_pullback(
            hidden_b,
            tangents_b,
            lm_head,
            lm_head_bias=lm_head_bias,
            chunk_size=config.chunk_size,
        )
        g_mat = metric_b.squeeze(0) if metric_b.ndim == 3 else metric_b  # noqa: PLR2004
        return g_mat.detach().to(device="cpu", dtype=torch.float64)

    jac = tangents.squeeze(0) if tangents.ndim == 3 else tangents  # noqa: PLR2004
    jac_f64 = jac.to(torch.float64)
    metric = torch.matmul(jac_f64.transpose(-1, -2), jac_f64)
    return (0.5 * (metric + metric.transpose(-1, -2))).detach().to(device="cpu")


def extract_model_geometry(  # noqa: PLR0913
    model: nn.Module,
    inputs: torch.Tensor,
    layer_names: Sequence[str],
    config: DiffConfig | None = None,
    *,
    lm_head: torch.Tensor | None = None,
    lm_head_bias: torch.Tensor | None = None,
    is_quantized: bool = False,
    model_id: str | None = None,
    model_revision: str | None = None,
    sample_context_fn: Callable[[int], AbstractContextManager[object]] | None = None,
    device: str | torch.device | None = None,
    dtype: str | torch.dtype | None = None,
    chart_extra: str | None = None,
) -> ExtractedGeometry:
    """Extract single-model pullback metrics and activations via single-pass multi-layer capture."""
    cfg = config or DiffConfig()
    if inputs.ndim < 2 or inputs.shape[0] < 2:  # noqa: PLR2004
        msg = "inputs must have shape (N, ...) with N >= 2 calibration samples."
        raise ValueError(msg)
    if not layer_names:
        msg = "layer_names must contain at least one named module."
        raise ValueError(msg)
    if cfg.engine == "statistical" and lm_head is None:
        msg = "engine='statistical' requires an lm_head tensor."
        raise ValueError(msg)

    display_names = [name or "root" for name in layer_names]
    if len(set(display_names)) != len(display_names):
        msg = f"Duplicate layer names are not allowed: {display_names!r}."
        raise ValueError(msg)

    # Record original runtime device/dtype before any CPU offload.
    recorded_device = str(device) if device is not None else str(inputs.device)
    recorded_dtype = str(dtype) if dtype is not None else str(inputs.dtype)
    chart_fingerprint = _compute_chart_fingerprint(inputs, cfg, chart_extra=chart_extra)

    model.eval()
    n_samples = int(inputs.shape[0])
    pullbacks_accum: dict[str, list[torch.Tensor]] = {disp: [] for disp in display_names}
    activations_accum: dict[str, list[torch.Tensor]] = {disp: [] for disp in display_names}
    layer_ad: dict[str, ADBackendName] = dict.fromkeys(display_names, "exact_dual_jvp")
    fd_warned: set[str] = set()
    dataset_for_pca = inputs if cfg.basis_method == "pca" else None

    for sample_idx in range(n_samples):
        sample_x = inputs[sample_idx : sample_idx + 1]
        basis = build_tangent_basis(
            sample_x,
            probes=cfg.probes,
            method=cfg.basis_method,
            seed=cfg.seed + sample_idx,
            dataset=dataset_for_pca,
        )
        ctx = sample_context_fn(sample_idx) if sample_context_fn is not None else nullcontext()
        with ctx:
            primals = _capture_multi_layer_primals(model, layer_names, sample_x)
            if cfg.baselines != "none":
                for raw_name, disp_name in zip(layer_names, display_names, strict=True):
                    activations_accum[disp_name].append(
                        primals[raw_name].detach().reshape(1, -1).cpu()
                    )
            tangents_by_layer, backends_by_layer, warnings_by_layer = _compute_multi_layer_tangents(
                model,
                layer_names,
                sample_x,
                basis,
                primals,
                is_quantized=is_quantized,
                config=cfg,
            )
            for raw_name, disp_name in zip(layer_names, display_names, strict=True):
                g_cpu = _pullback_from_layer_tangents(
                    primals[raw_name],
                    tangents_by_layer[raw_name],
                    cfg,
                    lm_head=lm_head,
                    lm_head_bias=lm_head_bias,
                )
                pullbacks_accum[disp_name].append(g_cpu)
                sample_ad = backends_by_layer[raw_name]
                layer_ad[disp_name] = _pick_ad_backend(layer_ad[disp_name], sample_ad)
                if warnings_by_layer[raw_name] and disp_name not in fd_warned:
                    fd_warned.add(disp_name)
                    _logger.warning(
                        "Central-FD convergence audit exceeded 5%% relative drift on layer %s "
                        "(sample %d).",
                        disp_name,
                        sample_idx,
                        extra={"event": "ad.fd_warning", "layer": disp_name},
                    )

    pullbacks = {disp: torch.stack(mats, dim=0) for disp, mats in pullbacks_accum.items()}
    activations = (
        {disp: torch.cat(acts, dim=0) for disp, acts in activations_accum.items()}
        if cfg.baselines != "none"
        else {}
    )
    return ExtractedGeometry(
        device=recorded_device,
        dtype=recorded_dtype,
        chart_fingerprint=chart_fingerprint,
        pullbacks=pullbacks,
        activations=activations,
        ad_backends=dict(layer_ad),
        model_id=model_id if model_id is not None else cfg.model_a_id,
        model_revision=model_revision if model_revision is not None else cfg.model_a_revision,
    )


def _compute_layer_baselines(
    geo_a: ExtractedGeometry,
    geo_b: ExtractedGeometry,
    layer_name: str,
    baseline_mode: BaselineMode,
) -> tuple[float, float, float]:
    if baseline_mode == "none":
        return 0.0, 0.0, 0.0
    if layer_name not in geo_a.activations or layer_name not in geo_b.activations:
        msg = (
            f"Missing cached activations for layer {layer_name!r} required when "
            f"baselines={baseline_mode!r}."
        )
        raise ValueError(msg)
    act_a = geo_a.activations[layer_name]
    act_b = geo_b.activations[layer_name]
    cka_lin = linear_cka(act_a, act_b)
    if baseline_mode == "cka":
        return cka_lin, 0.0, 0.0
    return cka_lin, rbf_cka(act_a, act_b), rsa_similarity(act_a, act_b, method="spearman")


def _validate_layer_pullback_shape(
    display_layer: str,
    pb_a: torch.Tensor,
    pb_b: torch.Tensor,
) -> tuple[int, int]:
    if pb_a.ndim != 3 or pb_b.ndim != 3 or tuple(pb_a.shape) != tuple(pb_b.shape):  # noqa: PLR2004
        msg = (
            f"Pullback shape mismatch on layer {display_layer!r}: "
            f"{tuple(pb_a.shape)} vs {tuple(pb_b.shape)} (expected identical (N, k, k))."
        )
        raise ValueError(msg)
    n_samples = int(pb_a.shape[0])
    k_dim = int(pb_a.shape[1])
    if int(pb_a.shape[2]) != k_dim:
        msg = f"Pullback metrics on layer {display_layer!r} must be square, got {pb_a.shape}."
        raise ValueError(msg)
    if n_samples < 2:  # noqa: PLR2004
        msg = f"Expected at least 2 calibration samples on layer {display_layer!r}."
        raise ValueError(msg)
    return n_samples, k_dim


def _validate_and_align_extracted_pair(
    geo_a: ExtractedGeometry,
    geo_b: ExtractedGeometry,
) -> tuple[list[str], int, int]:
    if geo_a.chart_fingerprint != geo_b.chart_fingerprint:
        msg = (
            "Cannot compare extracted geometries with mismatched chart_fingerprint: "
            f"{geo_a.chart_fingerprint!r} != {geo_b.chart_fingerprint!r}."
        )
        raise ValueError(msg)
    if not geo_a.pullbacks:
        msg = "geo_a.pullbacks must contain at least one layer."
        raise ValueError(msg)
    layer_names = list(geo_a.pullbacks.keys())
    if set(layer_names) != set(geo_b.pullbacks.keys()):
        msg = (
            "Layer mismatch between extracted geometries: "
            f"{sorted(layer_names)!r} vs {sorted(geo_b.pullbacks.keys())!r}."
        )
        raise ValueError(msg)

    expected_samples = 0
    expected_probes = 0
    for idx, display_layer in enumerate(layer_names):
        n_samples, k_dim = _validate_layer_pullback_shape(
            display_layer,
            geo_a.pullbacks[display_layer],
            geo_b.pullbacks[display_layer],
        )
        if idx == 0:
            expected_samples, expected_probes = n_samples, k_dim
        elif (n_samples, k_dim) != (expected_samples, expected_probes):
            msg = f"Inconsistent pullback shape on layer {display_layer!r}."
            raise ValueError(msg)
    return layer_names, expected_samples, expected_probes


def compare_extracted_geometries(
    geo_a: ExtractedGeometry,
    geo_b: ExtractedGeometry,
    config: DiffConfig | None = None,
) -> DiffReport:
    """Compare two extracted single-model geometries on a verified shared tangent chart."""
    cfg = config or DiffConfig()
    layer_names, n_samples, probe_count = _validate_and_align_extracted_pair(geo_a, geo_b)

    layer_records: list[LayerMetricsRecord] = []
    sample_records: list[SampleMetricsRecord] = []
    overall_ad: ADBackendName = "exact_dual_jvp"

    for layer_idx, display_layer in enumerate(layer_names):
        pb_a = geo_a.pullbacks[display_layer]
        pb_b = geo_b.pullbacks[display_layer]
        cka_lin, cka_r, rsa_val = _compute_layer_baselines(
            geo_a, geo_b, display_layer, cfg.baselines
        )
        ad_a = _coerce_ad_backend(geo_a.ad_backends.get(display_layer, "exact_dual_jvp"))
        ad_b = _coerce_ad_backend(geo_b.ad_backends.get(display_layer, "exact_dual_jvp"))
        layer_ad = _pick_ad_backend(ad_a, ad_b)
        overall_ad = _pick_ad_backend(overall_ad, layer_ad)

        spd_results: list[SPDMetricsResult] = []
        for sample_idx in range(n_samples):
            res = compare_spd_metrics(
                pb_a[sample_idx],
                pb_b[sample_idx],
                eps=cfg.damping_eps,
                include_baselines=(cfg.baselines == "all"),
            )
            spd_results.append(res)
            sample_records.append(
                SampleMetricsRecord(
                    study_id=cfg.study_id,
                    sample_idx=sample_idx,
                    layer_idx=layer_idx,
                    layer_name=display_layer,
                    msa_distance=res.msa_distance,
                    msa_similarity=res.msa_similarity,
                    hilbert_distance=res.hilbert_distance,
                    cond_a=res.cond_a,
                    cond_b=res.cond_b,
                    degenerate_flag=res.degenerate_flag,
                )
            )

        _logger.debug(
            "Completed layer %s using AD backend %s",
            display_layer,
            layer_ad,
            extra={"event": "layer.complete", "layer": display_layer, "ad_backend": layer_ad},
        )

        sample_dists = [r.msa_distance for r in spd_results]
        msa_dist, msa_sim = aggregate_msa(torch.tensor(sample_dists, dtype=torch.float64))
        ci_low, ci_high = bootstrap_ci(
            sample_dists,
            n_resamples=cfg.bootstrap_resamples,
            seed=cfg.seed + layer_idx,
        )
        n_eig = min(len(r.top_gen_eigvals) for r in spd_results)
        mean_eigvals = [
            float(sum(r.top_gen_eigvals[i] for r in spd_results) / n_samples) for i in range(n_eig)
        ]
        div_gap = 0.0 if cfg.baselines == "none" else divergence_gap(cka_lin, msa_sim)

        layer_records.append(
            LayerMetricsRecord(
                study_id=cfg.study_id,
                layer_idx=layer_idx,
                layer_name=display_layer,
                msa_distance=msa_dist,
                msa_similarity=msa_sim,
                msa_ci_low=ci_low,
                msa_ci_high=ci_high,
                hilbert_distance=float(sum(r.hilbert_distance for r in spd_results) / n_samples),
                cka_linear=cka_lin,
                cka_rbf=cka_r,
                rsa_spearman=rsa_val,
                divergence_gap=div_gap,
                airm_distance=float(sum(r.airm_distance for r in spd_results) / n_samples),
                log_euclid_distance=float(
                    sum(r.log_euclid_distance for r in spd_results) / n_samples
                ),
                bures_w_distance=float(sum(r.bures_w_distance for r in spd_results) / n_samples),
                cond_a=float(sum(r.cond_a for r in spd_results) / n_samples),
                cond_b=float(sum(r.cond_b for r in spd_results) / n_samples),
                logdet_a=float(sum(r.logdet_a for r in spd_results) / n_samples),
                logdet_b=float(sum(r.logdet_b for r in spd_results) / n_samples),
                eff_rank_a=float(sum(r.eff_rank_a for r in spd_results) / n_samples),
                eff_rank_b=float(sum(r.eff_rank_b for r in spd_results) / n_samples),
                top_gen_eigvals=mean_eigvals,
                ad_backend=layer_ad,
                degenerate_flag=any(r.degenerate_flag for r in spd_results),
            )
        )

    provenance = ProvenanceMetadata(
        schema_version=SCHEMA_VERSION,
        manifolddiff_version=__version__,
        git_sha=_detect_git_sha(),
        pytorch_version=torch.__version__,
        triton_version=_detect_triton_version(),
        device=geo_a.device,
        dtype=geo_a.dtype,
        seed=cfg.seed,
        engine=cfg.engine,
        ad_backend=overall_ad,
        damping_eps=cfg.damping_eps,
        probe_count=probe_count,
        sample_count=n_samples,
        model_a_id=geo_a.model_id,
        model_a_revision=geo_a.model_revision,
        model_b_id=geo_b.model_id,
        model_b_revision=geo_b.model_revision,
        created_at_utc=datetime.now(tz=UTC).isoformat(),
    )

    return DiffReport(
        study_id=cfg.study_id,
        title=cfg.title,
        description=cfg.description,
        provenance=provenance,
        layers=layer_records,
        samples=sample_records,
    )


def diff_modules(  # noqa: PLR0913
    model_a: nn.Module,
    model_b: nn.Module,
    inputs: torch.Tensor,
    layer_names: Sequence[str],
    config: DiffConfig | None = None,
    *,
    lm_head_a: torch.Tensor | None = None,
    lm_head_b: torch.Tensor | None = None,
    lm_head_bias_a: torch.Tensor | None = None,
    lm_head_bias_b: torch.Tensor | None = None,
    is_quantized_a: bool = False,
    is_quantized_b: bool = False,
) -> DiffReport:
    """Compute layerwise intrinsic MSA and extrinsic baselines between two PyTorch modules."""
    cfg = config or DiffConfig()
    geo_a = extract_model_geometry(
        model_a,
        inputs,
        layer_names,
        config=cfg,
        lm_head=lm_head_a,
        lm_head_bias=lm_head_bias_a,
        is_quantized=is_quantized_a,
        model_id=cfg.model_a_id,
        model_revision=cfg.model_a_revision,
    )
    geo_b = extract_model_geometry(
        model_b,
        inputs,
        layer_names,
        config=cfg,
        lm_head=lm_head_b,
        lm_head_bias=lm_head_bias_b,
        is_quantized=is_quantized_b,
        model_id=cfg.model_b_id,
        model_revision=cfg.model_b_revision,
    )
    return compare_extracted_geometries(geo_a, geo_b, config=cfg)


def _train_regime_mlp(
    *,
    init_scale: float,
    lr: float,
    steps: int,
    seed: int,
) -> nn.Sequential:
    gen = torch.Generator().manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(6, 32),
        nn.Tanh(),
        nn.Linear(32, 32),
        nn.Tanh(),
        nn.Linear(32, 1),
    )
    with torch.no_grad():
        for module in net:
            if isinstance(module, nn.Linear):
                module.weight.normal_(0.0, init_scale / (module.in_features**0.5), generator=gen)
                module.bias.zero_()
    x_train = torch.randn(96, 6, generator=gen)
    y_train = (x_train[:, 0] * x_train[:, 1] - 0.5 * x_train[:, 2] ** 2).unsqueeze(-1)
    params = list(net.parameters())
    for _ in range(steps):
        loss = nn.functional.mse_loss(net(x_train), y_train)
        grads = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for param, grad in zip(params, grads, strict=True):
                param.sub_(grad, alpha=lr)
    net.eval()
    return net


def run_demo_study(  # noqa: PLR0913
    study: DemoStudyName,
    *,
    probes: int | None = None,
    samples: int = 12,
    seed: int = 42,
    damping_eps: float = 1e-5,
    baselines: BaselineMode = "all",
) -> DiffReport:
    """Run a fast built-in arXiv:2603.28764 demonstration study locally on CPU/MPS."""
    gen = torch.Generator().manual_seed(seed)
    if study == "rich-vs-lazy":
        resolved_probes = 6 if probes is None else probes
        rich = _train_regime_mlp(init_scale=0.15, lr=0.2, steps=80, seed=seed)
        lazy = _train_regime_mlp(init_scale=3.0, lr=0.005, steps=80, seed=seed)
        inputs = torch.randn(samples, 6, generator=gen)
        cfg = DiffConfig(
            engine="continuous",
            probes=resolved_probes,
            seed=seed,
            damping_eps=damping_eps,
            baselines=baselines,
            study_id="paper-repro-rich-vs-lazy",
            title="Rich vs. Lazy Training Regime (arXiv:2603.28764)",
            description=(
                "Intrinsic geometry divergence between feature-learning (rich) and "
                "NTK-like (lazy) MLPs trained on a quadratic task."
            ),
            model_a_id="mlp-rich",
            model_b_id="mlp-lazy",
        )
        return diff_modules(rich, lazy, inputs, layer_names=["0", "2"], config=cfg)

    resolved_probes = 4 if probes is None else probes

    class _GRUWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rnn = nn.GRU(input_size=4, hidden_size=12, batch_first=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.rnn(x)
            return out[:, -1, :]

    class _SSMWrapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ssm = SimpleLinearSSM(d_input=4, d_state=12)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.ssm(x)
            return out[:, -1, :]

    gru = _GRUWrapper()
    ssm = _SSMWrapper()
    seq_inputs = torch.randn(samples, 5, 4, generator=gen)
    cfg = DiffConfig(
        engine="continuous",
        probes=resolved_probes,
        seed=seed,
        damping_eps=damping_eps,
        baselines=baselines,
        study_id="paper-repro-rnn-vs-ssm",
        title="Continuous GRU vs. Linear SSM (arXiv:2603.28764)",
        description=(
            "Pullback geometry comparison between a nonlinear GRU and a pure-PyTorch "
            "diagonal rotational-damped Linear SSM."
        ),
        model_a_id="gru-12d",
        model_b_id="s4d-lru-12d",
    )
    return diff_modules(gru, ssm, seq_inputs, layer_names=[""], config=cfg)
