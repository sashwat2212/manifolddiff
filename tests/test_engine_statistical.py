from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad

from manifolddiff.api import DiffConfig, diff_modules
from manifolddiff.engines.continuous import build_tangent_basis
from manifolddiff.engines.dispatcher import (
    CentralFDBackend,
    ExactDualJVPBackend,
    LocalVJPBackend,
    TangentResult,
    compute_tangents,
    select_ad_backend,
)
from manifolddiff.engines.statistical import compute_statistical_pullback
from manifolddiff.kernels.fisher_rao_triton import fisher_rao_pullback
from manifolddiff.metrics.spd import compare_spd_metrics

if TYPE_CHECKING:
    from collections.abc import Callable

_eigvalsh = cast(
    "Callable[[torch.Tensor], torch.Tensor]",
    getattr(torch.linalg, "eigvalsh"),  # noqa: B009
)
_unpack_dual = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]",
    getattr(forward_ad, "unpack_dual"),  # noqa: B009
)


def test_select_ad_backend_routing_matrix() -> None:
    assert select_ad_backend(is_quantized=True, seq_len=128, d_out=64, probes=16) == "central_fd"
    assert (
        select_ad_backend(is_quantized=False, seq_len=128, d_out=64, probes=16) == "exact_dual_jvp"
    )
    assert (
        select_ad_backend(is_quantized=False, seq_len=512, d_out=16, probes=16) == "exact_dual_jvp"
    )
    assert select_ad_backend(is_quantized=False, seq_len=128, d_out=8, probes=16) == "local_vjp"
    assert select_ad_backend(is_quantized=False, seq_len=1024, d_out=8, probes=16) == "local_vjp"
    assert select_ad_backend(is_quantized=False, seq_len=1024, d_out=64, probes=16) == "central_fd"
    assert (
        select_ad_backend(
            is_quantized=False,
            seq_len=128,
            d_out=64,
            probes=16,
            force_backend="local_vjp",
        )
        == "local_vjp"
    )


def test_all_three_ad_backends_agree_on_smooth_map() -> None:
    gen = torch.Generator().manual_seed(3)
    mlp = nn.Sequential(nn.Linear(6, 12), nn.Tanh(), nn.Linear(12, 8)).to(torch.float64)
    x = torch.randn(2, 6, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=4, method="qr", seed=3)

    res_jvp = ExactDualJVPBackend().compute(mlp, x, basis)
    res_vjp = LocalVJPBackend().compute(mlp, x, basis)
    res_fd = CentralFDBackend(audit_convergence=True).compute(mlp, x, basis)

    assert isinstance(res_jvp, TangentResult)
    assert res_jvp.backend == "exact_dual_jvp"
    assert res_vjp.backend == "local_vjp"
    assert res_fd.backend == "central_fd"
    assert res_jvp.tangents.shape == (2, 8, 4)
    assert res_vjp.tangents.shape == (2, 8, 4)
    assert res_fd.tangents.shape == (2, 8, 4)

    assert torch.allclose(res_jvp.tangents, res_vjp.tangents, atol=1e-7, rtol=1e-6)
    assert torch.allclose(res_jvp.tangents, res_fd.tangents, atol=1e-4, rtol=1e-4)
    assert res_fd.fd_rel_error is not None
    assert res_fd.fd_rel_error < 1e-3
    assert res_fd.fd_warning is False


def test_dispatcher_falls_back_to_central_fd_on_not_implemented_error() -> None:
    gen = torch.Generator().manual_seed(9)
    weight = torch.randn(8, 5, generator=gen, dtype=torch.float64)
    x = torch.randn(5, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=3, method="qr", seed=9)

    def no_forward_ad_fn(t: torch.Tensor) -> torch.Tensor:
        _, tangent = _unpack_dual(t)
        if tangent is not None:
            msg = "simulated missing forward AD kernel"
            raise NotImplementedError(msg)
        return weight @ t

    res = compute_tangents(
        no_forward_ad_fn,
        x,
        basis,
        is_quantized=False,
        seq_len=32,
        d_out=8,
        audit_fd=True,
    )
    assert res.backend == "central_fd"
    expected = weight @ basis
    assert torch.allclose(res.tangents, expected, atol=1e-5, rtol=1e-5)
    assert res.fd_warning is False


def test_central_fd_emits_warning_when_step_not_converged() -> None:
    # Highly oscillatory function sin(5000 * x) where h = 1e-3 * rms(x) aliases strongly
    x = torch.ones(4, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=2, method="qr", seed=1)

    def oscillatory(t: torch.Tensor) -> torch.Tensor:
        return torch.sin(5000.0 * t)

    res = CentralFDBackend(audit_convergence=True).compute(oscillatory, x, basis)
    assert res.backend == "central_fd"
    assert res.fd_rel_error is not None
    assert res.fd_rel_error > 0.05
    assert res.fd_warning is True


def test_compute_statistical_pullback_matches_analytical_fisher() -> None:
    gen = torch.Generator().manual_seed(21)
    batch_size, d_in, d_model, vocab_size, k = 2, 6, 8, 128, 4
    hidden_net = nn.Sequential(nn.Linear(d_in, 12), nn.GELU(), nn.Linear(12, d_model))
    lm_head_weight = torch.randn(vocab_size, d_model, generator=gen) * 0.25
    lm_head_bias = torch.randn(vocab_size, generator=gen) * 0.1
    x = torch.randn(batch_size, d_in, generator=gen)
    basis = build_tangent_basis(x, probes=k, method="qr", seed=21)

    metric, ad_backend, fd_warning = compute_statistical_pullback(
        hidden_net,
        lm_head_weight,
        x,
        basis,
        lm_head_bias=lm_head_bias,
        seq_len=64,
        chunk_size=32,
        backend="torch",
    )
    assert ad_backend == "exact_dual_jvp"
    assert fd_warning is False
    assert metric.shape == (batch_size, k, k)
    assert metric.dtype == torch.float64

    # Verify against explicit dense Fisher-Rao on log_softmax
    metric_fd, fd_backend, _ = compute_statistical_pullback(
        hidden_net,
        lm_head_weight,
        x,
        basis,
        lm_head_bias=lm_head_bias,
        is_quantized=True,
        seq_len=64,
        chunk_size=32,
        backend="torch",
        audit_fd=True,
    )
    assert fd_backend == "central_fd"
    assert torch.allclose(metric, metric_fd, atol=1e-3, rtol=1e-3)


def test_compute_statistical_pullback_inference_mode_and_unbatched() -> None:
    gen = torch.Generator().manual_seed(42)
    hidden_net = nn.Linear(5, 7)
    lm_head = torch.randn(64, 7, generator=gen) * 0.2
    x = torch.randn(5, generator=gen)
    basis = build_tangent_basis(x, probes=3, method="qr", seed=42)

    with torch.inference_mode():
        metric, backend, fd_warn = compute_statistical_pullback(
            hidden_net,
            lm_head,
            x,
            basis,
            chunk_size=17,
        )

    assert backend == "exact_dual_jvp"
    assert fd_warn is False
    assert metric.shape == (3, 3)
    assert metric.dtype == torch.float64
    assert torch.allclose(metric, metric.T, atol=1e-10)
    eigvals = _eigvalsh(metric)
    assert float(eigvals.min().item()) >= -1e-10
    assert float(eigvals.max().item()) > 0.0

    with pytest.raises(ValueError, match="lm_head_weight"):
        compute_statistical_pullback(hidden_net, torch.randn(64, 99), x, basis)


def test_compute_tangents_routes_to_local_vjp_and_handles_constant_fn() -> None:
    gen = torch.Generator().manual_seed(55)
    weight = torch.randn(2, 6, generator=gen, dtype=torch.float64)
    x = torch.randn(6, generator=gen, dtype=torch.float64)
    basis = build_tangent_basis(x, probes=4, method="qr", seed=55)

    def narrow_map(t: torch.Tensor) -> torch.Tensor:
        return weight @ t

    res = compute_tangents(narrow_map, x, basis, seq_len=64)
    assert res.backend == "local_vjp"
    assert res.tangents.shape == (2, 4)
    assert torch.allclose(res.tangents, weight @ basis, atol=1e-10)

    const = torch.ones(2, dtype=torch.float64)

    def const_map(_t: torch.Tensor) -> torch.Tensor:
        return const

    res_const = compute_tangents(const_map, x, basis, force_backend="local_vjp")
    assert torch.allclose(res_const.tangents, torch.zeros(2, 4, dtype=torch.float64), atol=1e-12)


def test_central_fd_bfloat16_high_dim_avoids_ulp_underflow() -> None:
    gen = torch.Generator().manual_seed(88)
    d_in, d_out, probes = 2048, 16, 4
    scale = 1.0 / (d_in**0.5)
    x_bf16 = (torch.randn(1, d_in, generator=gen, dtype=torch.float32) * scale).to(torch.bfloat16)
    basis = build_tangent_basis(x_bf16, probes=probes, method="qr", seed=88)

    # Case 1: float32-compatible linear map with bfloat16 input
    lin_f32 = nn.Linear(d_in, d_out, bias=False)
    with torch.no_grad():
        lin_f32.weight.normal_(0.0, 0.25, generator=gen)

    res_f32 = CentralFDBackend().compute(lin_f32, x_bf16, basis)
    expected_f32 = (lin_f32.weight @ basis.to(torch.float32)).unsqueeze(0)
    # Output tangents are cast back to x_bf16.dtype (bfloat16, eps=7.8e-3), so 2.5e-2 bounds ~3 ULP.
    assert torch.allclose(
        res_f32.tangents.to(torch.float32), expected_f32, atol=2.5e-2, rtol=2.5e-2
    )

    # Case 2: native bfloat16 weights rejecting float32 input -> ULP-safe step fallback
    lin_bf16 = nn.Linear(d_in, d_out, bias=False).to(torch.bfloat16)
    res_bf16 = CentralFDBackend().compute(lin_bf16, x_bf16, basis)
    assert float(res_bf16.tangents.abs().max().item()) > 0.0
    assert torch.isfinite(res_bf16.tangents).all()

    # Case 3: module that silently casts float32 input down to bfloat16 (e.g. Linear4bit)
    # without raising RuntimeError must not collapse to zero tangents at high dimension.
    d_high = 4096
    lin_cast = nn.Linear(d_high, d_out, bias=False).to(torch.bfloat16)
    x_ones = torch.ones(1, d_high, dtype=torch.bfloat16)
    basis_high = build_tangent_basis(x_ones, probes=probes, method="qr", seed=89)

    def _downcasting_fn(inp: torch.Tensor) -> torch.Tensor:
        return lin_cast(inp.to(torch.bfloat16))

    res_cast = CentralFDBackend().compute(_downcasting_fn, x_ones, basis_high)
    assert float(res_cast.tangents.abs().max().item()) > 0.0
    assert torch.isfinite(res_cast.tangents).all()


def test_api_continuous_force_ad_local_vjp_and_fd_warning_logging(
    caplog: pytest.LogCaptureFixture,
) -> None:
    gen = torch.Generator().manual_seed(19)
    net_a = nn.Sequential(nn.Linear(8, 2))
    net_b = nn.Sequential(nn.Linear(8, 2))
    inputs = torch.randn(4, 8, generator=gen)

    cfg_vjp = DiffConfig(
        engine="continuous",
        probes=4,
        force_ad="local_vjp",
        study_id="force-vjp-test",
        bootstrap_resamples=20,
    )
    rep_vjp = diff_modules(net_a, net_b, inputs, layer_names=["0"], config=cfg_vjp)
    assert rep_vjp.layers[0].ad_backend == "local_vjp"
    assert rep_vjp.provenance.ad_backend == "local_vjp"

    class _OscillatoryNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sin(5000.0 * self.proj(x))

    osc_a = _OscillatoryNet()
    osc_b = _OscillatoryNet()
    osc_x = torch.ones(3, 4)
    cfg_fd = DiffConfig(
        engine="continuous",
        probes=2,
        force_ad="central_fd",
        audit_fd=True,
        study_id="fd-warn-log-test",
        bootstrap_resamples=20,
    )
    with caplog.at_level(logging.WARNING, logger="manifolddiff"):
        rep_fd = diff_modules(osc_a, osc_b, osc_x, layer_names=[""], config=cfg_fd)
    assert rep_fd.provenance.ad_backend == "central_fd"
    assert any("Central-FD convergence audit" in rec.message for rec in caplog.records)


def test_central_fd_detects_internal_bf16_downcast_at_d3584() -> None:
    d_model = 3584
    d_ff = 512
    vocab_size = 1024
    probes = 8
    gen = torch.Generator().manual_seed(314)

    class _RMSNormSwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.RMSNorm(d_model)
            self.gate = nn.Linear(d_model, d_ff, bias=False)
            self.up = nn.Linear(d_model, d_ff, bias=False)
            self.down = nn.Linear(d_ff, d_model, bias=False)
            with torch.no_grad():
                self.gate.weight.normal_(0.0, d_model**-0.5, generator=gen)
                self.up.weight.normal_(0.0, d_model**-0.5, generator=gen)
                self.down.weight.normal_(0.0, d_ff**-0.5, generator=gen)

        def forward(self, t: torch.Tensor) -> torch.Tensor:
            h = self.norm(t)
            return self.down(torch.nn.functional.silu(self.gate(h)) * self.up(h))

    block_f32 = _RMSNormSwiGLU().eval()
    block_bf16 = _RMSNormSwiGLU().eval()
    block_bf16.load_state_dict(block_f32.state_dict())
    block_bf16 = block_bf16.to(torch.bfloat16)

    x_f32 = torch.randn(1, d_model, generator=gen, dtype=torch.float32)
    basis = build_tangent_basis(x_f32, probes=probes, method="qr", seed=314)
    lm_head = torch.randn(vocab_size, d_model, generator=gen, dtype=torch.float32) * 0.05

    recorded_steps: list[float] = []

    def _downcast_bf16_fn(inp: torch.Tensor) -> torch.Tensor:
        diff = (inp - x_f32).to(torch.float64)
        step_norm = float(torch.sqrt(torch.sum(diff * diff)).item())
        recorded_steps.append(step_norm)
        return block_bf16(inp.to(torch.bfloat16))

    with torch.inference_mode():
        hidden_ref = block_f32(x_f32)
    jvp_res = ExactDualJVPBackend().compute(block_f32, x_f32, basis)
    fd_res = CentralFDBackend(audit_convergence=True).compute(_downcast_bf16_fn, x_f32, basis)

    rms = float((x_f32.to(torch.float64).pow(2).mean()).sqrt().item())
    eps_bf16 = float(torch.finfo(torch.bfloat16).eps)
    expected_step = 8.0 * eps_bf16 * (d_model**0.5) * max(rms, 1e-6)
    nonzero_steps = [s for s in recorded_steps if s > 0.0]
    assert nonzero_steps, "Expected non-zero finite-difference perturbations"
    min_step = min(nonzero_steps)
    max_step = max(nonzero_steps)
    assert min_step == pytest.approx(expected_step, rel=1e-3)
    assert max_step == pytest.approx(2.0 * expected_step, rel=1e-3)

    g_ref = fisher_rao_pullback(hidden_ref, jvp_res.tangents, lm_head, backend="torch").squeeze(0)
    g_fd = fisher_rao_pullback(
        hidden_ref,
        fd_res.tangents.to(torch.float32),
        lm_head,
        backend="torch",
    ).squeeze(0)
    spd = compare_spd_metrics(g_ref, g_fd, eps=1e-5, include_baselines=False)
    assert spd.msa_distance < 0.05


def test_central_fd_retains_probed_out_dtype_on_runtime_fallback() -> None:
    from manifolddiff.engines.dispatcher import ulp_fd_step  # noqa: PLC0415

    gen = torch.Generator().manual_seed(77)
    d_model = 16
    x_fp16 = torch.randn(1, d_model, generator=gen, dtype=torch.float16)
    x_f32 = x_fp16.to(torch.float32)
    basis = build_tangent_basis(x_fp16, probes=2, method="qr", seed=13)
    weight_fp16 = torch.randn(d_model, d_model, generator=gen, dtype=torch.float16) * 0.2

    native_steps: list[float] = []

    def _probe_bf16_then_fail_f32(inp: torch.Tensor) -> torch.Tensor:
        if inp.dtype == torch.float32:
            if torch.equal(inp, x_f32):
                # Initial unperturbed probe returns coarser bfloat16 output.
                return (inp @ weight_fp16.to(torch.float32)).to(torch.bfloat16)
            msg = "simulated float32 kernel failure on perturbed input"
            raise RuntimeError(msg)
        diff = (inp.to(torch.float64) - x_fp16.to(torch.float64)).reshape(-1)
        native_steps.append(float(diff.pow(2).sum().sqrt().item()))
        return (inp @ weight_fp16).to(torch.bfloat16)

    res = CentralFDBackend(audit_convergence=False).compute(
        _probe_bf16_then_fail_f32, x_fp16, basis
    )
    assert res.backend == "central_fd"
    assert native_steps, "Expected native fp16 fallback evaluations."

    rms = float(x_fp16.to(torch.float64).pow(2).mean().sqrt().item())
    expected_bf16_step = ulp_fd_step(d_model, rms, torch.bfloat16)
    fp16_step = ulp_fd_step(d_model, rms, torch.float16)
    assert expected_bf16_step > 4.0 * fp16_step
    assert min(native_steps) == pytest.approx(expected_bf16_step, rel=0.05)


def test_multi_layer_central_fd_audits_each_layer_at_its_own_step() -> None:
    from manifolddiff.engines.dispatcher import (  # noqa: PLC0415
        FD_REL_STEP,
        MIN_RMS_FLOOR,
        _multi_layer_central_fd,  # pyright: ignore[reportPrivateUsage]
        ulp_fd_step,
    )

    gen = torch.Generator().manual_seed(88)
    d_model = 16
    x_bf16 = torch.ones(1, d_model, dtype=torch.bfloat16)
    x_f32 = x_bf16.to(torch.float32)
    basis = build_tangent_basis(x_bf16, probes=2, method="qr", seed=19)
    w_ok = torch.randn(d_model, d_model, generator=gen, dtype=torch.float32) * 0.25

    rms = float(x_bf16.to(torch.float64).pow(2).mean().sqrt().item())
    base_step = FD_REL_STEP * max(rms, MIN_RMS_FLOOR)
    fallback_step = max(base_step, ulp_fd_step(d_model, rms, torch.bfloat16))
    assert fallback_step > 10.0 * base_step

    recorded_steps: list[float] = []

    def _multi_fn(inp: torch.Tensor) -> dict[str, torch.Tensor]:
        diff = (inp.to(torch.float64) - x_f32.to(torch.float64)).reshape(-1)
        step_norm = float(diff.pow(2).sum().sqrt().item())
        recorded_steps.append(step_norm)
        # layer_ok stays in float32 (nonzero at base_step) and is nonlinear enough that
        # auditing at 2 * fallback_step would diverge wildly from base_step.
        y_ok = inp @ w_ok + 0.5 * (inp - x_f32).pow(3)
        # layer_downcast quantizes through bfloat16 -> zeroes out at base_step, nonzero at fallback.
        y_downcast = inp.to(torch.bfloat16).to(torch.float32)
        return {"layer_ok": y_ok, "layer_downcast": y_downcast}

    primals = {
        "layer_ok": torch.zeros(1, d_model, dtype=torch.float32),
        "layer_downcast": torch.zeros(1, d_model, dtype=torch.float32),
    }
    tangents, warnings = _multi_layer_central_fd(
        _multi_fn,
        ("layer_ok", "layer_downcast"),
        x_bf16,
        basis,
        primals,
        batched=True,
        broadcast_last_dim=False,
        audit_fd=True,
    )

    assert float(tangents["layer_ok"].abs().max().item()) > 0.0
    assert float(tangents["layer_downcast"].abs().max().item()) > 0.0
    # layer_ok must be audited at base_step * 0.5 (not 2 * fallback_step), and layer_downcast
    # must be audited at 2 * fallback_step.
    assert any(math.isclose(s, base_step * 0.5, rel_tol=1e-2) for s in recorded_steps)
    assert any(math.isclose(s, fallback_step * 2.0, rel_tol=1e-2) for s in recorded_steps)
    assert warnings["layer_ok"] is False
    assert warnings["layer_downcast"] is False
