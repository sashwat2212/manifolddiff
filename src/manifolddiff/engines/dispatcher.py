"""3-Tier Automatic Differentiation dispatcher for neural tangent computation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, cast

import torch
from torch.autograd import forward_ad
from torch.nn.attention import SDPBackend, sdpa_kernel

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

ADBackendName = Literal["exact_dual_jvp", "local_vjp", "central_fd"]
_MAX_EXACT_JVP_SEQ_LEN = 512
MIN_RMS_FLOOR: Final[float] = 1e-6
FD_WARNING_THRESHOLD: Final[float] = 0.05
FD_REL_STEP: Final[float] = 1e-3
NORM_EPS: Final[float] = 1e-12
FD_ULP_MULTIPLIER: Final[float] = 8.0
LOW_PRECISION_DTYPES: Final[frozenset[torch.dtype]] = frozenset({torch.float16, torch.bfloat16})


def ulp_fd_step(basis_dim: int, rms: float, dtype: torch.dtype) -> float:
    """Compute the minimum ULP-safe finite-difference step for a low-precision dtype."""
    eps_dtype = float(torch.finfo(dtype).eps)
    return FD_ULP_MULTIPLIER * eps_dtype * math.sqrt(float(basis_dim)) * max(rms, MIN_RMS_FLOOR)


def coarser_low_precision_dtype(
    input_dtype: torch.dtype,
    out_dtype: torch.dtype | None,
) -> torch.dtype:
    """Return the coarser dtype among ``input_dtype`` and low-precision ``out_dtype``."""
    if out_dtype in LOW_PRECISION_DTYPES and (
        float(torch.finfo(out_dtype).eps) > float(torch.finfo(input_dtype).eps)
    ):
        return out_dtype
    return input_dtype


def coarsest_group_out_dtype(
    primals: dict[str, torch.Tensor],
    layer_names: Sequence[str],
) -> torch.dtype | None:
    """Return the coarsest low-precision output dtype across ``layer_names``, if any."""
    coarsest: torch.dtype | None = None
    for name in layer_names:
        cand = primals[name].dtype
        if cand in LOW_PRECISION_DTYPES and (
            coarsest is None or float(torch.finfo(cand).eps) > float(torch.finfo(coarsest).eps)
        ):
            coarsest = cand
    return coarsest


make_dual = cast(
    "Callable[[torch.Tensor, torch.Tensor], torch.Tensor]",
    getattr(forward_ad, "make_dual"),  # noqa: B009
)
unpack_dual = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]",
    getattr(forward_ad, "unpack_dual"),  # noqa: B009
)


@dataclass(frozen=True)
class TangentResult:
    """Container for projected directional derivatives and AD provenance."""

    tangents: torch.Tensor
    backend: ADBackendName
    fd_rel_error: float | None = None
    fd_warning: bool = False


def select_ad_backend(
    is_quantized: bool,  # noqa: FBT001
    seq_len: int,
    d_out: int,
    probes: int,
    force_backend: ADBackendName | Literal["auto"] = "auto",
) -> ADBackendName:
    """Select the optimal differentiation backend for the given model and shape regime.

    Routing policy:
      1. Quantized / non-AD layers -> ``"central_fd"``
      2. ``seq_len <= 512`` and ``d_out >= probes`` -> ``"exact_dual_jvp"``
      3. ``d_out < probes`` -> ``"local_vjp"``
      4. Otherwise (long sequence with large output dim) -> ``"central_fd"``
    """
    if seq_len < 0:
        msg = f"seq_len must be non-negative, got {seq_len}."
        raise ValueError(msg)
    if d_out <= 0:
        msg = f"d_out must be positive, got {d_out}."
        raise ValueError(msg)
    if probes <= 0:
        msg = f"probes must be positive, got {probes}."
        raise ValueError(msg)

    if force_backend != "auto":
        return force_backend
    if is_quantized:
        return "central_fd"
    if seq_len <= _MAX_EXACT_JVP_SEQ_LEN and d_out >= probes:
        return "exact_dual_jvp"
    if d_out < probes:
        return "local_vjp"
    return "central_fd"


def validate_x_and_basis(x: torch.Tensor, basis: torch.Tensor) -> tuple[bool, bool]:
    """Validate ``x`` and ``basis`` shapes and return ``(batched, broadcast_last_dim)``."""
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


def expand_probe(
    x: torch.Tensor,
    probe_vec: torch.Tensor,
    *,
    batched: bool,
    broadcast_last_dim: bool,
) -> torch.Tensor:
    """Expand a probe column to match ``x.shape``."""
    if x.ndim == 1:
        return probe_vec
    if broadcast_last_dim:
        view_shape = (1,) * (x.ndim - 1) + (int(x.shape[-1]),)
        return probe_vec.view(view_shape).expand_as(x)
    if batched:
        sample_view = (1, *(int(dim) for dim in x.shape[1:]))
        return probe_vec.reshape(sample_view).expand_as(x)
    return probe_vec.reshape(x.shape)


def flatten_output(y: torch.Tensor, *, batched: bool, batch_size: int) -> torch.Tensor:
    """Flatten output tensor to ``(d_out,)`` or ``(batch, d_out)``."""
    if batched:
        return y.reshape(batch_size, -1)
    return y.reshape(-1)


def _project_vjp_grad(  # noqa: PLR0913
    grad_x: torch.Tensor,
    x_req: torch.Tensor,
    basis_local: torch.Tensor,
    *,
    batched: bool,
    broadcast_last_dim: bool,
    batch_size: int,
) -> torch.Tensor:
    if batched and broadcast_last_dim:
        d_in = int(x_req.shape[-1])
        grad_summed = grad_x.reshape(batch_size, -1, d_in).sum(dim=1)
        return torch.matmul(grad_summed, basis_local).detach()
    if batched:
        return torch.matmul(grad_x.reshape(batch_size, -1), basis_local).detach()
    return torch.matmul(grad_x.reshape(-1), basis_local).detach()


def _fd_rel_error(
    tangents_h: torch.Tensor,
    tangents_audit: torch.Tensor,
    *,
    step: float,
    audit_step: float,
) -> float:
    diff_f64 = (tangents_h - tangents_audit).to(torch.float64)
    ref_f64 = (
        tangents_audit.to(torch.float64) if audit_step < step else tangents_h.to(torch.float64)
    )
    diff_norm = math.sqrt(float(torch.sum(diff_f64 * diff_f64).item()))
    ref_norm = math.sqrt(float(torch.sum(ref_f64 * ref_f64).item()))
    return 0.0 if diff_norm == 0.0 else diff_norm / max(ref_norm, NORM_EPS)


class ExactDualJVPBackend:
    """Tier 1 backend: exact forward-mode dual JVP under math SDPA."""

    def compute(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
    ) -> TangentResult:
        """Compute exact tangents via ``sdpa_kernel(MATH)`` + ``forward_ad.dual_level()``."""
        batched, broadcast_last_dim = validate_x_and_basis(x, basis)
        probes = int(basis.shape[1])
        batch_size = int(x.shape[0]) if batched else 1

        cols: list[torch.Tensor] = []
        with (
            torch.inference_mode(mode=False),
            torch.no_grad(),
            sdpa_kernel(SDPBackend.MATH),
            forward_ad.dual_level(),
        ):
            x_primal = x.detach().clone()
            basis_local = basis.detach().to(device=x.device, dtype=x.dtype).clone()

            for j in range(probes):
                tangent_in = expand_probe(
                    x_primal,
                    basis_local[:, j],
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                dual_in = make_dual(x_primal, tangent_in)
                dual_out = fn(dual_in)
                primal_out, tangent_out = unpack_dual(dual_out)
                if tangent_out is None:
                    tangent_out = torch.zeros_like(primal_out)
                cols.append(flatten_output(tangent_out, batched=batched, batch_size=batch_size))

        tangents = torch.stack(cols, dim=-1)
        return TangentResult(tangents=tangents, backend="exact_dual_jvp")


class LocalVJPBackend:
    """Tier 2 backend: reverse-mode VJP over output coordinates (FlashAttention-safe)."""

    def compute(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
    ) -> TangentResult:
        """Compute exact tangents by pulling back each output coordinate via reverse AD."""
        batched, broadcast_last_dim = validate_x_and_basis(x, basis)
        batch_size = int(x.shape[0]) if batched else 1

        with torch.inference_mode(mode=False), torch.enable_grad():
            x_req = x.detach().clone()
            x_req.requires_grad = True
            basis_local = basis.detach().to(device=x.device, dtype=x.dtype)
            y = fn(x_req)
            y_flat = flatten_output(y, batched=batched, batch_size=batch_size)
            d_out = int(y_flat.shape[-1])
            probes = int(basis_local.shape[1])

            if not y_flat.requires_grad:
                zero_shape = (batch_size, d_out, probes) if batched else (d_out, probes)
                zeros = torch.zeros(zero_shape, device=y_flat.device, dtype=y_flat.dtype)
                return TangentResult(tangents=zeros, backend="local_vjp")

            rows: list[torch.Tensor] = []
            for coord in range(d_out):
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
                        retain_graph=coord < d_out - 1,
                        allow_unused=True,
                    ),
                )
                grad_x_opt = grad_result[0]
                grad_x = torch.zeros_like(x_req) if grad_x_opt is None else grad_x_opt
                rows.append(
                    _project_vjp_grad(
                        grad_x,
                        x_req,
                        basis_local,
                        batched=batched,
                        broadcast_last_dim=broadcast_last_dim,
                        batch_size=batch_size,
                    )
                )

        tangents = torch.stack(rows, dim=-2)
        return TangentResult(tangents=tangents, backend="local_vjp")


class CentralFDBackend:
    """Tier 3 backend: RMS-scaled central finite differences with optional convergence audit."""

    def __init__(
        self,
        *,
        rel_step: float = FD_REL_STEP,
        audit_convergence: bool = False,
        warning_threshold: float = FD_WARNING_THRESHOLD,
    ) -> None:
        """Configure step size scaling and convergence audit thresholds."""
        if rel_step <= 0.0:
            msg = f"rel_step must be positive, got {rel_step}."
            raise ValueError(msg)
        if warning_threshold <= 0.0:
            msg = f"warning_threshold must be positive, got {warning_threshold}."
            raise ValueError(msg)
        self._rel_step = rel_step
        self._audit_convergence = audit_convergence
        self._warning_threshold = warning_threshold

    def _eval_step(  # noqa: PLR0913
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
        step: float,
        *,
        batched: bool,
        broadcast_last_dim: bool,
    ) -> torch.Tensor:
        outs = _eval_multi_layer_fd(
            lambda inp: {"_single": fn(inp)},
            ["_single"],
            x,
            basis,
            step,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
        return outs["_single"]

    def _compute_fd_step(  # noqa: PLR0913
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
        rms: float,
        *,
        batched: bool,
        broadcast_last_dim: bool,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
        """Evaluate FD perturbations in float32 where supported, else ULP-safe fallback."""
        base_step = self._rel_step * max(rms, MIN_RMS_FLOOR)
        d_basis = int(basis.shape[0])
        if x.dtype in LOW_PRECISION_DTYPES:
            x_f32 = x.detach().to(torch.float32)
            basis_f32 = basis.detach().to(device=x.device, dtype=torch.float32)
            resolved_out_dtype: torch.dtype | None = out_dtype
            try:
                if resolved_out_dtype is None:
                    resolved_out_dtype = fn(x_f32).dtype
                step = (
                    max(base_step, ulp_fd_step(d_basis, rms, resolved_out_dtype))
                    if resolved_out_dtype in LOW_PRECISION_DTYPES
                    else base_step
                )
                tangents_h = self._eval_step(
                    fn,
                    x_f32,
                    basis_f32,
                    step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
            except RuntimeError:
                basis_native = basis.detach().to(device=x.device, dtype=x.dtype)
                eff_dtype = coarser_low_precision_dtype(x.dtype, resolved_out_dtype)
                safe_step = max(base_step, ulp_fd_step(d_basis, rms, eff_dtype))
                tangents_h = self._eval_step(
                    fn,
                    x,
                    basis_native,
                    safe_step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                return x, basis_native, safe_step, tangents_h

            # If fn internally downcast float32 inputs to bfloat16/float16 and cast back
            # to float32, step can underflow ULP to exact zero; retry with ULP-safe step.
            fallback_step = max(base_step, ulp_fd_step(d_basis, rms, x.dtype))
            if float(tangents_h.abs().max().item()) == 0.0 and fallback_step > step:
                tangents_safe = self._eval_step(
                    fn,
                    x_f32,
                    basis_f32,
                    fallback_step,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                if float(tangents_safe.abs().max().item()) > 0.0:
                    return x_f32, basis_f32, fallback_step, tangents_safe
            return x_f32, basis_f32, step, tangents_h

        basis_local = basis.detach().to(device=x.device, dtype=x.dtype)
        resolved_out_dtype = fn(x).dtype if out_dtype is None else out_dtype
        step = (
            max(base_step, ulp_fd_step(d_basis, rms, resolved_out_dtype))
            if resolved_out_dtype in LOW_PRECISION_DTYPES
            else base_step
        )
        tangents_h = self._eval_step(
            fn,
            x,
            basis_local,
            step,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
        return x, basis_local, step, tangents_h

    def compute(
        self,
        fn: Callable[[torch.Tensor], torch.Tensor],
        x: torch.Tensor,
        basis: torch.Tensor,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> TangentResult:
        """Compute central finite-difference tangents with optional convergence audit.

        Audits ``h`` vs. ``h/2`` normally, or ``h`` vs. ``2h`` when ``h`` was raised to the
        low-precision ULP floor so the audit step does not fall back into rounding noise.
        """
        batched, broadcast_last_dim = validate_x_and_basis(x, basis)

        with torch.inference_mode():
            x_f64 = x.detach().to(torch.float64)
            rms = math.sqrt(float(torch.mean(x_f64 * x_f64).item()))
            base_step = self._rel_step * max(rms, MIN_RMS_FLOOR)
            x_eval, basis_eval, step, tangents_h = self._compute_fd_step(
                fn,
                x,
                basis,
                rms,
                batched=batched,
                broadcast_last_dim=broadcast_last_dim,
                out_dtype=out_dtype,
            )

            if not self._audit_convergence:
                return TangentResult(
                    tangents=tangents_h,
                    backend="central_fd",
                    fd_rel_error=None,
                    fd_warning=False,
                )

            audit_step = step * 2.0 if step > base_step else step * 0.5
            tangents_audit = self._eval_step(
                fn,
                x_eval,
                basis_eval,
                audit_step,
                batched=batched,
                broadcast_last_dim=broadcast_last_dim,
            )
            rel_err = _fd_rel_error(tangents_h, tangents_audit, step=step, audit_step=audit_step)
            return TangentResult(
                tangents=tangents_h,
                backend="central_fd",
                fd_rel_error=rel_err,
                fd_warning=rel_err > self._warning_threshold,
            )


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
        direction = expand_probe(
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
            if y_pos.dtype in LOW_PRECISION_DTYPES:
                diff = (y_pos.to(torch.float32) - y_neg.to(torch.float32)) * inv_two_h
            else:
                diff = (y_pos - y_neg) * inv_two_h
            cols_by_layer[name].append(flatten_output(diff, batched=batched, batch_size=batch_size))

    return {name: torch.stack(cols, dim=-1) for name, cols in cols_by_layer.items()}


def _audit_multi_layer_fd(  # noqa: PLR0913
    multi_fn: Callable[[torch.Tensor], dict[str, torch.Tensor]],
    layer_names: Sequence[str],
    tangents_h: Mapping[str, torch.Tensor],
    step_by_layer: Mapping[str, float],
    *,
    x_eval: torch.Tensor,
    basis_eval: torch.Tensor,
    base_step: float,
    batched: bool,
    broadcast_last_dim: bool,
) -> dict[str, bool]:
    groups_by_step: dict[float, list[str]] = {}
    for name in layer_names:
        groups_by_step.setdefault(step_by_layer[name], []).append(name)

    warnings_by_layer: dict[str, bool] = {}
    for layer_step, group_layers in groups_by_step.items():
        audit_step = layer_step * 2.0 if layer_step > base_step else layer_step * 0.5
        tangents_audit = _eval_multi_layer_fd(
            multi_fn,
            group_layers,
            x_eval,
            basis_eval,
            audit_step,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
        for name in group_layers:
            warnings_by_layer[name] = (
                _fd_rel_error(
                    tangents_h[name],
                    tangents_audit[name],
                    step=layer_step,
                    audit_step=audit_step,
                )
                > FD_WARNING_THRESHOLD
            )
    return warnings_by_layer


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
    out_dtype = coarsest_group_out_dtype(primals, layer_names)
    d_basis = int(basis.shape[0])

    with torch.inference_mode():
        x_f64 = x.detach().to(torch.float64)
        rms = math.sqrt(float(torch.mean(x_f64 * x_f64).item()))
        base_step = FD_REL_STEP * max(rms, MIN_RMS_FLOOR)
        step = (
            max(base_step, ulp_fd_step(d_basis, rms, out_dtype))
            if out_dtype in LOW_PRECISION_DTYPES
            else base_step
        )
        step_by_layer: dict[str, float] = dict.fromkeys(layer_names, step)

        if x.dtype in LOW_PRECISION_DTYPES:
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
                eff_dtype = coarser_low_precision_dtype(x.dtype, out_dtype)
                step = max(base_step, ulp_fd_step(d_basis, rms, eff_dtype))
                step_by_layer = dict.fromkeys(layer_names, step)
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
                fallback_step = max(base_step, ulp_fd_step(d_basis, rms, x.dtype))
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
                    for name in zeroed:
                        if float(tangents_safe[name].abs().max().item()) > 0.0:
                            tangents_h[name] = tangents_safe[name]
                            step_by_layer[name] = fallback_step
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

        warnings_by_layer = _audit_multi_layer_fd(
            multi_fn,
            layer_names,
            tangents_h,
            step_by_layer,
            x_eval=x_eval,
            basis_eval=basis_eval,
            base_step=base_step,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
        )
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
                tangent_in = expand_probe(
                    x_primal,
                    basis_local[:, j],
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                )
                dual_in = make_dual(x_primal, tangent_in)
                dual_outs = multi_fn(dual_in)
                for name in layer_names:
                    primal_out, tangent_out = unpack_dual(dual_outs[name])
                    if tangent_out is None:
                        tangent_out = torch.zeros_like(primal_out)
                    cols_by_layer[name].append(
                        flatten_output(tangent_out, batched=batched, batch_size=batch_size)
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
            y_flat = flatten_output(outs[name], batched=batched, batch_size=batch_size)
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
            rows_by_layer[name].append(
                _project_vjp_grad(
                    grad_x,
                    x_req,
                    basis_local,
                    batched=batched,
                    broadcast_last_dim=broadcast_last_dim,
                    batch_size=batch_size,
                )
            )

        for name, rows in rows_by_layer.items():
            results[name] = torch.stack(rows, dim=-2)

    return results


def compute_multi_layer_tangents(  # noqa: PLR0913
    multi_fn_factory: Callable[[Sequence[str]], Callable[[torch.Tensor], dict[str, torch.Tensor]]],
    layer_names: Sequence[str],
    sample_x: torch.Tensor,
    basis: torch.Tensor,
    primals: dict[str, torch.Tensor],
    *,
    is_quantized: bool = False,
    seq_len: int = 1,
    probes: int | None = None,
    use_last_dim_d_out: bool = False,
    force_backend: ADBackendName | Literal["auto"] = "auto",
    audit_fd: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, ADBackendName], dict[str, bool]]:
    """Compute directional tangents for multiple layers in a single pass per AD backend group."""
    batched, broadcast_last_dim = validate_x_and_basis(sample_x, basis)
    batch_size = int(sample_x.shape[0]) if batched else 1
    probe_count = int(basis.shape[1]) if probes is None else probes
    grouped: dict[ADBackendName, list[str]] = {
        "exact_dual_jvp": [],
        "local_vjp": [],
        "central_fd": [],
    }
    for name in layer_names:
        primal = primals[name]
        d_out = (
            int(primal.shape[-1])
            if use_last_dim_d_out
            else int(flatten_output(primal, batched=batched, batch_size=batch_size).shape[-1])
        )
        backend = select_ad_backend(
            is_quantized,
            seq_len=seq_len,
            d_out=d_out,
            probes=probe_count,
            force_backend=force_backend,
        )
        grouped[backend].append(name)

    tangents_all: dict[str, torch.Tensor] = {}
    backends_all: dict[str, ADBackendName] = {}
    warnings_all: dict[str, bool] = {}

    jvp_layers = grouped["exact_dual_jvp"]
    if jvp_layers:
        t_jvp, b_jvp, w_jvp = _multi_layer_exact_dual_jvp(
            multi_fn_factory(jvp_layers),
            jvp_layers,
            sample_x,
            basis,
            primals,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
            audit_fd=audit_fd,
        )
        tangents_all.update(t_jvp)
        backends_all.update(b_jvp)
        warnings_all.update(w_jvp)

    vjp_layers = grouped["local_vjp"]
    if vjp_layers:
        t_vjp = _multi_layer_local_vjp(
            multi_fn_factory(vjp_layers),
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
            multi_fn_factory(fd_layers),
            fd_layers,
            sample_x,
            basis,
            primals,
            batched=batched,
            broadcast_last_dim=broadcast_last_dim,
            audit_fd=audit_fd,
        )
        tangents_all.update(t_fd)
        for name in fd_layers:
            backends_all[name] = "central_fd"
        warnings_all.update(w_fd)

    return tangents_all, backends_all, warnings_all


def compute_tangents(  # noqa: PLR0913
    fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    basis: torch.Tensor,
    *,
    is_quantized: bool = False,
    seq_len: int = 1,
    d_out: int | None = None,
    force_backend: ADBackendName | Literal["auto"] = "auto",
    audit_fd: bool = False,
) -> TangentResult:
    """Dispatch tangent computation across the 3-tier AD stack with automatic FD fallback."""
    batched, _ = validate_x_and_basis(x, basis)
    probes = int(basis.shape[1])

    if d_out is None:
        with torch.inference_mode():
            primal = fn(x)
            batch_size = int(x.shape[0]) if batched else 1
            flat_primal = flatten_output(primal, batched=batched, batch_size=batch_size)
            inferred_d_out = int(flat_primal.shape[-1])
    else:
        inferred_d_out = d_out

    backend = select_ad_backend(
        is_quantized,
        seq_len=seq_len,
        d_out=inferred_d_out,
        probes=probes,
        force_backend=force_backend,
    )

    if backend == "exact_dual_jvp":
        try:
            return ExactDualJVPBackend().compute(fn, x, basis)
        except NotImplementedError:
            return CentralFDBackend(audit_convergence=audit_fd).compute(fn, x, basis)
    if backend == "local_vjp":
        return LocalVJPBackend().compute(fn, x, basis)
    return CentralFDBackend(audit_convergence=audit_fd).compute(fn, x, basis)
