"""Fused BF16 streaming attention kernels (Triton) for the 2x7x7 window used by H3 and Wan2.2.

With `window_size = (2, 7, 7)` a window holds at most two latents: the current one and one cached. The two
kernels fuse, per latent step, (1) q/k RMSNorm + RoPE for the current latent and the cached keys, and
(2) the patch-query attention over both latents' local 7x7 windows and all carrier tokens, merged in one
online-softmax pass.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

WINDOW = 7  # spatial window the kernels are written for; (kt, kh, kw) = (2, 7, 7)
MAX_LATENTS = 2  # current latent plus at most one cached latent (kt - 1 = 1)


@triton.jit
def _qk_norm_rope_kernel(
    q_raw_ptr, k_raw_ptr, previous_k_ptr,
    cos_ptr, sin_ptr, q_norm_ptr, k_norm_ptr, q_rot_ptr, rotated_keys_ptr,
    batch: tl.constexpr, total_tokens: tl.constexpr, frame_tokens: tl.constexpr,
    heads: tl.constexpr, dim: tl.constexpr, rotary_dim: tl.constexpr,
    num_latents: tl.constexpr, eps: tl.constexpr, BLOCK_M: tl.constexpr,
):
    flat_token = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    head = tl.program_id(1)
    dims = tl.arange(0, dim)
    valid = flat_token < batch * total_tokens
    batch_index = flat_token // total_tokens
    token = flat_token % total_tokens
    patch = valid & (token < frame_tokens)
    offsets = ((flat_token * heads + head) * dim)[:, None] + dims[None, :]

    q_raw = tl.load(q_raw_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    k_raw = tl.load(k_raw_ptr + offsets, mask=valid[:, None], other=0.0).to(tl.float32)
    q_scale = tl.rsqrt(tl.sum(q_raw * q_raw, axis=1) / dim + eps)
    k_scale = tl.rsqrt(tl.sum(k_raw * k_raw, axis=1) / dim + eps)
    q_norm = (q_raw * q_scale[:, None]).to(tl.bfloat16)
    k_norm = (k_raw * k_scale[:, None]).to(tl.bfloat16)
    tl.store(q_norm_ptr + offsets, q_norm, mask=valid[:, None])
    tl.store(k_norm_ptr + offsets, k_norm, mask=valid[:, None])

    half_rotary: tl.constexpr = rotary_dim // 2
    partner_dims = tl.where(dims < half_rotary, dims + half_rotary, dims - half_rotary)
    partner_offsets = ((flat_token * heads + head) * dim)[:, None] + partner_dims[None, :]
    rotary_mask = patch[:, None] & (dims[None, :] < rotary_dim)
    q_partner_raw = tl.load(q_raw_ptr + partner_offsets, mask=rotary_mask, other=0.0).to(tl.float32)
    k_partner_raw = tl.load(k_raw_ptr + partner_offsets, mask=rotary_mask, other=0.0).to(tl.float32)
    q_partner = (q_partner_raw * q_scale[:, None]).to(tl.bfloat16)
    k_partner = (k_partner_raw * k_scale[:, None]).to(tl.bfloat16)
    sign = tl.where(dims < half_rotary, -1.0, 1.0)
    q_partner *= sign
    k_partner *= sign

    current_rope_offsets = ((num_latents - 1) * frame_tokens + token)[:, None] * rotary_dim + dims[None, :]
    current_cos = tl.load(cos_ptr + current_rope_offsets, mask=rotary_mask, other=1.0)
    current_sin = tl.load(sin_ptr + current_rope_offsets, mask=rotary_mask, other=0.0)
    q_rot = tl.where(dims[None, :] < rotary_dim, q_norm * current_cos + q_partner * current_sin, q_norm)
    patch_offsets = ((batch_index * frame_tokens + token) * heads + head)[:, None] * dim + dims[None, :]
    tl.store(q_rot_ptr + patch_offsets, q_rot, mask=patch[:, None])

    for latent in range(num_latents):
        if latent == num_latents - 1:  # the current latent
            latent_key = k_norm
            latent_partner = k_partner
        else:  # the cached latent
            latent_key = tl.load(previous_k_ptr + offsets, mask=patch[:, None], other=0.0)
            latent_partner = tl.load(previous_k_ptr + partner_offsets, mask=rotary_mask, other=0.0) * sign
        rope_offsets = (latent * frame_tokens + token)[:, None] * rotary_dim + dims[None, :]
        latent_cos = tl.load(cos_ptr + rope_offsets, mask=rotary_mask, other=1.0)
        latent_sin = tl.load(sin_ptr + rope_offsets, mask=rotary_mask, other=0.0)
        rotated = tl.where(
            dims[None, :] < rotary_dim,
            latent_key * latent_cos + latent_partner * latent_sin,
            latent_key,
        )
        key_offsets = ((((batch_index * num_latents + latent) * frame_tokens + token) * heads + head)[:, None] * dim
                       + dims[None, :])
        tl.store(rotated_keys_ptr + key_offsets, rotated, mask=patch[:, None])


@triton.jit
def _local_carrier_attention_kernel(
    q_rot_ptr, q_raw_ptr, rotated_keys_ptr,
    value0_ptr, value1_ptr,
    carrier_k_ptr, carrier_v_ptr, out_ptr,
    height: tl.constexpr, width: tl.constexpr, heads: tl.constexpr,
    total_tokens: tl.constexpr, scale: tl.constexpr,
    BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr, REGION_H: tl.constexpr,
    REGION_W: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_C: tl.constexpr,
    DIM: tl.constexpr, NUM_LATENTS: tl.constexpr, WINDOW: tl.constexpr,
    NUM_CARRIERS: tl.constexpr,
):
    tile = tl.program_id(0)
    batch_head = tl.program_id(1)
    batch_index = batch_head // heads
    head = batch_head % heads
    tiles_w = tl.cdiv(width, BLOCK_W)
    tile_h = tile // tiles_w
    tile_w = tile % tiles_w

    rows = tl.arange(0, BLOCK_H * BLOCK_W)
    dims = tl.arange(0, DIM)
    qh = tile_h * BLOCK_H + rows // BLOCK_W
    qw = tile_w * BLOCK_W + rows % BLOCK_W
    q_valid = (qh < height) & (qw < width)
    q_index = qh * width + qw
    frame_tokens: tl.constexpr = height * width
    q_offsets = (((batch_index * frame_tokens + q_index) * heads + head) * DIM)[:, None] + dims[None, :]
    q_raw_offsets = (((batch_index * total_tokens + q_index) * heads + head) * DIM)[:, None] + dims[None, :]
    query = tl.load(q_rot_ptr + q_offsets, mask=q_valid[:, None], other=0.0)
    raw_query = tl.load(q_raw_ptr + q_raw_offsets, mask=q_valid[:, None], other=0.0)

    radius: tl.constexpr = WINDOW // 2
    region_h0 = tl.maximum(0, tl.minimum(tile_h * BLOCK_H - radius, height - REGION_H))
    region_w0 = tl.maximum(0, tl.minimum(tile_w * BLOCK_W - radius, width - REGION_W))
    q_start_h = tl.maximum(0, tl.minimum(qh - radius, height - WINDOW))
    q_start_w = tl.maximum(0, tl.minimum(qw - radius, width - WINDOW))
    m_i = tl.full((BLOCK_H * BLOCK_W,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_H * BLOCK_W,), tl.float32)
    acc = tl.zeros((BLOCK_H * BLOCK_W, DIM), tl.float32)
    region_size: tl.constexpr = REGION_H * REGION_W
    total_keys: tl.constexpr = NUM_LATENTS * region_size

    for start_n in range(0, total_keys, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        latent = cols // region_size
        spatial = cols % region_size
        kh = region_h0 + spatial // REGION_W
        kw = region_w0 + spatial % REGION_W
        key_valid = (cols < total_keys) & (kh < height) & (kw < width)
        key_index = kh * width + kw
        key_offsets = (((((batch_index * NUM_LATENTS + latent) * frame_tokens + key_index) * heads + head) * DIM)[:, None]
                       + dims[None, :])
        key = tl.load(rotated_keys_ptr + key_offsets, mask=key_valid[:, None], other=0.0)
        scores = tl.dot(query, tl.trans(key), out_dtype=tl.float32) * scale
        visible = (
            q_valid[:, None] & key_valid[None, :]
            & (kh[None, :] >= q_start_h[:, None]) & (kh[None, :] < q_start_h[:, None] + WINDOW)
            & (kw[None, :] >= q_start_w[:, None]) & (kw[None, :] < q_start_w[:, None] + WINDOW)
        )
        scores = tl.where(visible, scores, -float("inf"))
        has_visible = tl.max(visible.to(tl.int32), axis=1) != 0
        m_ij = tl.where(has_visible, tl.maximum(m_i, tl.max(scores, axis=1)), m_i)
        alpha = tl.where(has_visible, tl.exp2((m_i - m_ij) * 1.4426950408889634), 1.0)
        probability = tl.exp2((scores - m_ij[:, None]) * 1.4426950408889634)
        probability = tl.where(visible, probability, 0.0)
        l_i = l_i * alpha + tl.sum(probability, axis=1)
        value_offsets = ((((batch_index * total_tokens + key_index) * heads + head) * DIM)[:, None] + dims[None, :])
        value = tl.load(value0_ptr + value_offsets, mask=key_valid[:, None] & (latent[:, None] == 0), other=0.0)
        if NUM_LATENTS >= 2:
            value += tl.load(value1_ptr + value_offsets, mask=key_valid[:, None] & (latent[:, None] == 1), other=0.0)
        acc = acc * alpha[:, None] + tl.dot(probability.to(value.dtype), value, out_dtype=tl.float32)
        m_i = m_ij

    carrier = tl.arange(0, BLOCK_C)
    carrier_valid = carrier < NUM_CARRIERS
    carrier_offsets = ((((batch_index * NUM_CARRIERS + carrier) * heads + head) * DIM)[:, None] + dims[None, :])
    carrier_key = tl.load(carrier_k_ptr + carrier_offsets, mask=carrier_valid[:, None], other=0.0)
    scores = tl.dot(raw_query, tl.trans(carrier_key), out_dtype=tl.float32) * scale
    visible = q_valid[:, None] & carrier_valid[None, :]
    scores = tl.where(visible, scores, -float("inf"))
    m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
    alpha = tl.exp2((m_i - m_ij) * 1.4426950408889634)
    probability = tl.exp2((scores - m_ij[:, None]) * 1.4426950408889634)
    probability = tl.where(visible, probability, 0.0)
    l_i = l_i * alpha + tl.sum(probability, axis=1)
    carrier_value = tl.load(carrier_v_ptr + carrier_offsets, mask=carrier_valid[:, None], other=0.0)
    acc = acc * alpha[:, None] + tl.dot(probability.to(carrier_value.dtype), carrier_value, out_dtype=tl.float32)
    tl.store(out_ptr + q_offsets, acc / l_i[:, None], mask=q_valid[:, None])


def fused_qk_norm_rope(
    raw_query: torch.Tensor,
    raw_key: torch.Tensor,
    cached_keys: list[torch.Tensor],
    cos: torch.Tensor,
    sin: torch.Tensor,
    patch_tokens: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, total_tokens, heads, dim = raw_query.shape
    num_latents = len(cached_keys) + 1
    rotary_dim = cos.shape[-1]
    if raw_query.dtype != torch.bfloat16 or dim != 64 or rotary_dim % 2 or rotary_dim > dim:
        raise ValueError("fused QK norm/RoPE requires BF16, head_dim=64 and an even rotary_dim <= 64")
    if num_latents > MAX_LATENTS or cos.shape[0] != num_latents:
        raise ValueError(f"fused QK norm/RoPE supports at most {MAX_LATENTS} latents in the window, got {num_latents}")
    query = torch.empty_like(raw_query)
    key = torch.empty_like(raw_key)
    rotated_query = torch.empty((batch, patch_tokens, heads, dim), device=raw_query.device, dtype=raw_query.dtype)
    rotated_keys = torch.empty(
        (batch, num_latents, patch_tokens, heads, dim), device=raw_query.device, dtype=raw_query.dtype
    )
    previous = cached_keys[0] if cached_keys else raw_key  # unused placeholder when there is no cached latent
    # Launch constants from the 2026-12-29 offline sweep (tools\kernel_sweep.py, Phase 2): the previous
    # BM8 / w4 / s2 ranked #20 of 24 at 720p and #17 of 24 at 480p. Large grids favour a bigger token
    # block (720p: BM16, 1.05x); small grids favour more warps per block (480p: BM8 w8, 1.76x).
    if patch_tokens >= 3000:
        block_m, num_warps, num_stages = 16, 4, 2
    else:
        block_m, num_warps, num_stages = 8, 8, 2
    _qk_norm_rope_kernel[(triton.cdiv(batch * total_tokens, block_m), heads)](
        raw_query, raw_key, previous, cos, sin, query, key, rotated_query, rotated_keys,
        batch=batch, total_tokens=total_tokens, frame_tokens=patch_tokens, heads=heads,
        dim=dim, rotary_dim=rotary_dim, num_latents=num_latents, eps=eps, BLOCK_M=block_m,
        num_warps=num_warps, num_stages=num_stages,
    )
    return query, key, rotated_query, rotated_keys


@triton.jit
def _register_attention_kernel(
    query_ptr, key0_ptr, key1_ptr, value0_ptr, value1_ptr, out_ptr, lse_ptr,
    total_tokens: tl.constexpr, scale: tl.constexpr,
    heads: tl.constexpr, DIM: tl.constexpr, NUM_LATENTS: tl.constexpr,
    NUM_CARRIERS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    # FORK: the carrier-query branch of the fused path. The five carrier queries see **every** token of
    # every latent in the window (no RoPE, no windowing), so the per-latent `_fmha_torch` loop the upstream
    # code runs here - and the exact LSE merge of its results - is one attention over the concatenated
    # keys. This kernel does that in a single launch (online softmax), replacing a launch-heavy eager
    # loop. The two-pointer key / value layout mirrors `_local_carrier_attention_kernel`: latent 0 reads
    # key0 / value0, latent 1 reads key1 / value1 (NUM_LATENTS == 1 passes the same tensor twice; the
    # second load is compiled out). Scores stay in fp32 registers like the sibling kernel (the eager
    # `_fmha_torch` rounds them to bf16, so this is the more accurate side of the unit gate).
    batch_index = tl.program_id(0)
    head = tl.program_id(1)
    carriers = tl.arange(0, BLOCK_M)
    carrier_valid = carriers < NUM_CARRIERS
    dims = tl.arange(0, DIM)

    q_offsets = (((batch_index * NUM_CARRIERS + carriers) * heads + head) * DIM)[:, None] + dims[None, :]
    query = tl.load(query_ptr + q_offsets, mask=carrier_valid[:, None], other=0.0)

    m_i = tl.full((BLOCK_M,), -float("inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, DIM), tl.float32)
    total_keys: tl.constexpr = NUM_LATENTS * total_tokens

    for start_n in range(0, total_keys, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        key_valid = cols < total_keys
        latent = cols // total_tokens
        token = cols % total_tokens
        kv_offsets = ((((batch_index * total_tokens + token) * heads + head) * DIM)[:, None] + dims[None, :])
        key = tl.load(key0_ptr + kv_offsets, mask=key_valid[:, None] & (latent[:, None] == 0), other=0.0)
        if NUM_LATENTS >= 2:
            key += tl.load(key1_ptr + kv_offsets, mask=key_valid[:, None] & (latent[:, None] == 1), other=0.0)
        scores = tl.dot(query, tl.trans(key), out_dtype=tl.float32) * scale
        scores = tl.where(key_valid[None, :], scores, -float("inf"))
        m_ij = tl.maximum(m_i, tl.max(scores, axis=1))
        alpha = tl.exp2((m_i - m_ij) * 1.4426950408889634)
        probability = tl.exp2((scores - m_ij[:, None]) * 1.4426950408889634)
        probability = tl.where(key_valid[None, :], probability, 0.0)
        l_i = l_i * alpha + tl.sum(probability, axis=1)
        value = tl.load(value0_ptr + kv_offsets, mask=key_valid[:, None] & (latent[:, None] == 0), other=0.0)
        if NUM_LATENTS >= 2:
            value += tl.load(value1_ptr + kv_offsets, mask=key_valid[:, None] & (latent[:, None] == 1), other=0.0)
        acc = acc * alpha[:, None] + tl.dot(probability.to(value.dtype), value, out_dtype=tl.float32)
        m_i = m_ij

    tl.store(out_ptr + q_offsets, acc / l_i[:, None], mask=carrier_valid[:, None])
    lse_offsets = (batch_index * NUM_CARRIERS + carriers) * heads + head
    tl.store(lse_ptr + lse_offsets, m_i + tl.log(l_i), mask=carrier_valid)


def fused_local_carrier_attention(
    rotated_query: torch.Tensor,
    query: torch.Tensor,
    rotated_keys: torch.Tensor,
    latent_values: list[torch.Tensor],
    carrier_key: torch.Tensor,
    carrier_value: torch.Tensor,
    height: int,
    width: int,
    window: int,
) -> torch.Tensor:
    batch, _, heads, dim = rotated_query.shape
    total_tokens = query.shape[1]
    num_latents = len(latent_values)
    num_carriers = carrier_key.shape[1]
    if window != WINDOW or min(height, width) < window:
        raise ValueError(f"fused local attention requires a {WINDOW}x{WINDOW} window, got {window}")
    if dim != 64 or num_latents > MAX_LATENTS or num_carriers != 5 * num_latents:
        raise ValueError(f"fused local attention requires head_dim=64, at most {MAX_LATENTS} latents "
                         "and five carrier tokens per latent")
    output = torch.empty_like(rotated_query)
    block_h, block_w = 4, 8
    grid = (triton.cdiv(height, block_h) * triton.cdiv(width, block_w), batch * heads)
    _local_carrier_attention_kernel[grid](
        rotated_query, query, rotated_keys, latent_values[0], latent_values[-1],
        carrier_key, carrier_value, output,
        height=height, width=width, heads=heads, total_tokens=total_tokens, scale=dim**-0.5,
        BLOCK_H=block_h, BLOCK_W=block_w, REGION_H=block_h + window - 1, REGION_W=block_w + window - 1,
        # BLOCK_N / num_stages from the 2026-12-29 sweep (tools\kernel_sweep.py, Phase 2): the previous
        # BN64 / s3 ranked #21 of 40 at 720p and #22 of 40 at 480p; BN32 / s2 with the same (4, 8) tile
        # wins both grids (1.97x @ 720p, 2.11x @ 480p).
        BLOCK_N=32, BLOCK_C=16, DIM=dim, NUM_LATENTS=num_latents, WINDOW=window,
        NUM_CARRIERS=num_carriers, num_warps=4, num_stages=2,
    )
    return output


def fused_register_attention(
    register_query: torch.Tensor,
    latent_keys: list[torch.Tensor],
    latent_values: list[torch.Tensor],
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FORK: the fused path's carrier-query branch in one launch. `register_query` (B, num_carriers, heads,
    dim) - the normalized, unrotated carrier queries of the current latent - attends to **every** token of
    every latent in `latent_keys` / `latent_values` (each (B, total_tokens, heads, dim), oldest first), which
    is what the upstream per-latent `_fmha_torch` loop plus the exact LSE merge computes. Returns
    (out, lse): out like register_query, lse (B, num_carriers, heads) fp32 - the log-sum-exp of the scaled
    scores, shaped so a single-element merge in `_fused_attention_output` is the identity. Launch constants
    are the 2026-12-29 offline sweep's winners (tools\\kernel_sweep.py)."""
    batch, num_carriers, heads, dim = register_query.shape
    total_tokens = latent_keys[0].shape[1]
    num_latents = len(latent_keys)
    if register_query.dtype != torch.bfloat16 or dim != 64:
        raise ValueError("fused register attention requires BF16 and head_dim=64")
    if num_latents > MAX_LATENTS:
        raise ValueError(f"fused register attention supports at most {MAX_LATENTS} latents in the window, "
                         f"got {num_latents}")
    if num_carriers > 16:
        raise ValueError(f"fused register attention supports up to 16 carrier queries, got {num_carriers}")
    out = torch.empty_like(register_query)
    lse = torch.empty((batch, num_carriers, heads), device=register_query.device, dtype=torch.float32)
    block_m = 16  # tl.dot needs M >= 16; the five carriers are padded (masked) up to it
    _register_attention_kernel[(batch, heads)](
        register_query, latent_keys[0], latent_keys[-1], latent_values[0], latent_values[-1], out, lse,
        total_tokens=total_tokens, scale=scale, heads=heads, DIM=dim, NUM_LATENTS=num_latents,
        # num_stages from the 2026-12-29 sweep (tools\kernel_sweep.py, Phase 2): the winner at both
        # grids (2.03x @ 720p, 1.24x @ 480p), bit-identical output to num_stages=2.
        NUM_CARRIERS=num_carriers, BLOCK_M=block_m, BLOCK_N=64, num_warps=4, num_stages=3,
    )
    return out, lse
