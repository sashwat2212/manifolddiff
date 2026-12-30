"""Triton GPU DSL kernel for vocabulary-chunked online Fisher-Rao accumulation.

Kept in a dedicated module so Triton's AST compiler sees pure Triton DSL
signatures without Python type-checker wrapper globals.
"""
# pyright: basic
# ruff: noqa: ANN001, ANN202, PLR0913, PLR0917

import triton
import triton.language as tl


@triton.jit
def fisher_rao_tile_kernel(
    z_ptr,
    dz_ptr,
    m_ptr,
    l_ptr,
    mu_ptr,
    c_ptr,
    stride_zb,
    stride_zv,
    stride_dzb,
    stride_dzv,
    stride_dzk,
    stride_mub,
    stride_muk,
    stride_cb,
    stride_ck1,
    stride_ck2,
    v_len,
    k_dim,
    block_v: tl.constexpr,
    block_k: tl.constexpr,
):
    """Fused online softmax + Chan centered covariance tile accumulation in FP32 SRAM."""
    pid_b = tl.program_id(0)
    offs_k = tl.arange(0, block_k)
    mask_k = offs_k < k_dim
    neg_inf_guard = -1e38
    min_weight = 1e-30

    run_m = tl.load(m_ptr + pid_b).to(tl.float32)
    run_l = tl.load(l_ptr + pid_b).to(tl.float32)

    mu_ptrs = mu_ptr + pid_b * stride_mub + offs_k * stride_muk
    run_mu = tl.load(mu_ptrs, mask=mask_k, other=0.0).to(tl.float32)

    c_ptrs = c_ptr + pid_b * stride_cb + offs_k[:, None] * stride_ck1 + offs_k[None, :] * stride_ck2
    mask_kk = mask_k[:, None] & mask_k[None, :]
    run_c = tl.load(c_ptrs, mask=mask_kk, other=0.0).to(tl.float32)

    for v_start in range(0, v_len, block_v):
        offs_v = v_start + tl.arange(0, block_v)
        mask_v = offs_v < v_len

        z = tl.load(
            z_ptr + pid_b * stride_zb + offs_v * stride_zv,
            mask=mask_v,
            other=-float("inf"),
        ).to(tl.float32)
        tile_m = tl.max(z, axis=0)
        tile_m_safe = tl.where(tile_m <= neg_inf_guard, 0.0, tile_m)
        tile_w = tl.where(mask_v, tl.exp(z - tile_m_safe), 0.0)
        tile_l = tl.sum(tile_w, axis=0)
        tile_l_safe = tl.maximum(tile_l, min_weight)

        dz_ptrs = (
            dz_ptr
            + pid_b * stride_dzb
            + offs_v[:, None] * stride_dzv
            + offs_k[None, :] * stride_dzk
        )
        dz = tl.load(dz_ptrs, mask=mask_v[:, None] & mask_k[None, :], other=0.0).to(tl.float32)

        tile_mu = tl.sum(tile_w[:, None] * dz, axis=0) / tile_l_safe
        dz_c = dz - tile_mu[None, :]
        w_dz_c = tile_w[:, None] * dz_c
        tile_c = tl.dot(tl.trans(w_dz_c), dz_c, input_precision="ieee")

        new_m = tl.maximum(run_m, tile_m)
        alpha_run = tl.where(run_m <= neg_inf_guard, 0.0, tl.exp(run_m - new_m))
        alpha_tile = tl.where(tile_m <= neg_inf_guard, 0.0, tl.exp(tile_m - new_m))

        w_a = run_l * alpha_run
        w_b = tile_l * alpha_tile
        w_new = w_a + w_b
        w_new_safe = tl.maximum(w_new, min_weight)

        delta = tile_mu - run_mu
        mu_new = run_mu + (w_b / w_new_safe) * delta
        cross_w = (w_a / w_new_safe) * w_b
        run_c = (
            run_c * alpha_run + tile_c * alpha_tile + cross_w * (delta[:, None] * delta[None, :])
        )
        run_m = new_m
        run_l = w_new
        run_mu = mu_new

    tl.store(m_ptr + pid_b, run_m)
    tl.store(l_ptr + pid_b, run_l)
    tl.store(mu_ptrs, run_mu, mask=mask_k)
    tl.store(c_ptrs, run_c, mask=mask_kk)
