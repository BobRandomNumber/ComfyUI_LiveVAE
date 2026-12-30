"""Causal window attention (causal in time, local in space) and the transformer block built on it.

There is only a streaming path: every call processes all tokens of **one latent**.

The tokens of one latent are `h*w` patch tokens plus the latent's carrier tokens (`num_register_tokens` learnable
registers and one zero token). With `window_size = (kt, kh, kw)` in latents / tokens:

- A patch query attends, in each latent of the window (itself and the previous kt-1, never the future), to the
  kh x kw patch keys centered on its own position (the window shifts inward at the borders, no padding). Only
  this branch uses RoPE. It also attends to all carrier keys of every latent in the window. Each branch is one
  kernel call, and the branches are merged exactly with log-sum-exp, which equals one softmax over the union
  of keys.
- A carrier query attends to all tokens of every latent in the window, one FMHA call per latent, merged the
  same way.

The K/V cache (`WindowCache`) stores the K / V of all tokens of the previous kt-1 latents, after q/k normalization
and **before rotation**: each step rotates them again with coordinates rebased so that the oldest latent in the
window is at time 0.

**Compute regions and torch.compile.** Projection, normalization, rotation, merging and the output projection are
written as four pure tensor functions, the "compute regions":

    norm              the block's first RMSNorm
    qkv               Q/K/V projections, q/k normalization and RoPE
    attention_output  log-sum-exp merge of the attention branches and the output projection
    block_tail        residual, second RMSNorm, SwiGLU FFN, residual

The attention kernels themselves are C++ / Triton calls, and the streaming loop and K/V cache stay in Python, so
none of those are compile candidates. Each region has an eager implementation (the function itself) and a compiled
one generated on first use (`dynamic=False, fullgraph=True`, specialized per shape); `bind_regions` selects one
per block. Weights are passed as arguments, so all layers, and the encoder and decoder, share one compiled
artifact per shape. Eager and compiled results are not bit-identical (the compiled graph fuses the fp32
intermediates into one kernel).

LIVEVAE-WINDOWS FORK (ComfyUI_LiveVAE): NATTEN has no Windows wheels, so this vendored copy replaces both
NATTEN kernel calls with pure PyTorch re-implementations (see the "pure PyTorch kernels" section below) and
forces the cutlass-fna backend. The fused-attention Triton kernels (upstream: disabled as Hopper-only) are
portable and enabled on CUDA devices via `runtime.fused_attention`; the standard path remains the fallback
for CPU / non-bf16 / small grids / other carrier counts. Everything else is upstream verbatim; individual
fork edits are marked with a FORK comment.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
# FORK: the upstream NATTEN imports were removed here (hopper_na2d_forward, cutlass_fna_generic, fmha,
# maybe_pad / token_permute, check_all_args, ...) - NATTEN has no Windows wheels; the two kernel calls
# are re-implemented in pure PyTorch below.

# FORK: the fused kernels need Triton (triton-windows on Windows); the pack must import without it - the
# fused flag then stays off and the standard path runs everywhere.
try:
    from .fused_attention import fused_local_carrier_attention, fused_qk_norm_rope, fused_register_attention
    _FUSED_IMPORT_OK = True
except ImportError:
    fused_local_carrier_attention = fused_qk_norm_rope = fused_register_attention = None
    _FUSED_IMPORT_OK = False
from .quant import linear as _linear, weight_payload  # FORK #3: int8_convrot dispatch for the weight slots

BACKENDS = ("cutlass-fna",)  # FORK: hopper-fna removed together with NATTEN
FUSED_WINDOW = (2, 7, 7)  # the window size the fused Triton kernels are written for
REGIONS = ("norm", "qkv", "attention_output", "block_tail")


def resolve_backend(backend: str) -> str:
    """FORK: `auto` and `cutlass-fna` both select the pure PyTorch window attention; hopper-fna is gone.
    (Upstream `auto` picked hopper-fna on compute capability major >= 9, which would misroute a 5070 Ti
    reporting (12, 0) to the Hopper-only kernel; the config pins cutlass-fna and the fork forces it.)"""
    if backend == "auto":
        return "cutlass-fna"
    if backend not in BACKENDS:
        raise ValueError(f"backend must be auto / {' / '.join(BACKENDS)}, got {backend!r}")
    return backend


# ----------------------------------------------------------------------------------------------- pure PyTorch kernels

_WINDOW_CHUNK_BYTES = 128 * 1024 * 1024  # gathered key / value band budget per chunk of query rows


def _window_starts(size: int, kernel: int, device: torch.device) -> torch.Tensor:
    """Per-query window start of a full-size `kernel` window centered on the query, clamped to the grid:
    the "the window shifts inward at the borders, no padding" rule of the module docstring."""
    if size <= kernel:
        return torch.zeros(size, dtype=torch.long, device=device)
    return (torch.arange(size, device=device) - kernel // 2).clamp(0, size - kernel)


def _window_attention_torch(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, height: int, width: int,
                            kernel_size: tuple[int, int], scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """kh x kw window attention in pure PyTorch, replacing NATTEN's `cutlass_fna_generic` (FORK).

    q (B, height*width, heads, d) holds the patch tokens of one latent in (h, w) order; k / v the same
    layout. Returns (out, lse): out like q, lse (B, height*width, heads) fp32 - the log-sum-exp of the
    scaled scores, which is what the exact branch merge in `_attention_output` consumes.

    Semantics copied from NATTEN's window attention as re-expressed by upstream's own fused Triton
    kernels (fused_attention.py): a full kernel-sized window centered on the query, shifted inward at
    the borders (start clamped to [0, dim - kernel]), no padding, non-causal, scores scaled by `scale`.
    Query rows are processed in chunks so the gathered key / value bands stay within _WINDOW_CHUNK_BYTES.
    The score matmul runs in the input dtype (bf16 tensor cores, fp32 accumulation); softmax and lse are
    fp32; the PV matmul runs in the input dtype like the fused kernel's `probability.to(value.dtype)`.
    The one deviation from the kernels: scores are rounded to the input dtype before the fp32 softmax
    (the kernels keep them in fp32 registers), worth ~0.2% on the logits."""
    batch, num_tokens, heads, dim = query.shape
    kh, kw = kernel_size
    q = query.view(batch, height, width, heads, dim)
    k = key.view(batch, height, width, heads, dim)
    v = value.view(batch, height, width, heads, dim)
    device = query.device
    kr = _window_starts(height, kh, device)[:, None] + torch.arange(kh, device=device)[None, :]  # (H, kh)
    kc = _window_starts(width, kw, device)[:, None] + torch.arange(kw, device=device)[None, :]  # (W, kw)
    row_bytes = kh * width * kw * heads * dim * query.element_size()
    chunk = max(1, min(height, _WINDOW_CHUNK_BYTES // max(1, row_bytes)))
    out = torch.empty_like(query)
    lse = torch.empty(batch, num_tokens, heads, dtype=torch.float32, device=device)
    k_flat = k.reshape(batch, num_tokens, heads, dim)
    v_flat = v.reshape(batch, num_tokens, heads, dim)
    for i0 in range(0, height, chunk):
        i1 = min(i0 + chunk, height)
        # Token index of every key of every query of rows [i0, i1): (rows, kh, W, kw) flattened.
        index = (kr[i0:i1].view(i1 - i0, kh, 1, 1) * width + kc.view(1, 1, width, kw)).reshape(-1)
        k_band = k_flat.index_select(1, index).view(batch, i1 - i0, kh, width, kw, heads, dim)
        v_band = v_flat.index_select(1, index).view(batch, i1 - i0, kh, width, kw, heads, dim)
        # Labels: b batch, r query row, w query column, h head, d head_dim, a key row offset, c key col
        # offset. Query (r, w) attends to keys k_band[b, r, a, w, c, h, :] over all (a, c).
        scores = torch.einsum("brwhd,brawchd->brwhac", q[:, i0:i1], k_band).float() * scale
        top = scores.amax(dim=(-2, -1), keepdim=True)
        p = (scores - top).exp()
        total = p.sum(dim=(-2, -1), keepdim=True)
        lse[:, i0 * width:i1 * width] = (top + total.log()).reshape(batch, (i1 - i0) * width, heads)
        probs = (p / total).to(v_band.dtype)
        out[:, i0 * width:i1 * width] = torch.einsum("brwhac,brawchd->brwhd", probs, v_band).reshape(
            batch, (i1 - i0) * width, heads, dim)
    return out, lse


def _fmha_torch(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Full non-causal multi-head attention in pure PyTorch, replacing NATTEN's `functional.attention`
    (FORK): q (B, Nq, heads, d) attends to all of k / v (B, Nk, heads, d). Returns (out, lse): out like
    q, lse (B, Nq, heads) fp32. The QK / PV matmuls run in the input dtype (bf16 tensor cores, fp32
    accumulation); the scores are rounded to the input dtype before the fp32 softmax / log-sum-exp - the
    same deviation from the fused kernels' fp32 registers that `_window_attention_torch` documents.
    Keeping the big q / k tensors out of fp32 matters: the carrier branch runs this against a full
    latent's keys on every step."""
    q = query.permute(0, 2, 1, 3)  # (B, heads, Nq, d)
    k = key.permute(0, 2, 3, 1)  # (B, heads, d, Nk)
    v = value.permute(0, 2, 1, 3)  # (B, heads, Nk, d)
    scores = torch.matmul(q, k).float() * scale  # (B, heads, Nq, Nk) fp32
    lse = torch.logsumexp(scores, dim=-1)  # (B, heads, Nq)
    out = torch.matmul(scores.softmax(dim=-1).to(v.dtype), v)  # (B, heads, Nq, d)
    return out.permute(0, 2, 1, 3).contiguous(), lse.permute(0, 2, 1).contiguous()


# ----------------------------------------------------------------------------------------------- torch.compile of the regions

_COMPILED: dict = {}  # (eager function, backend) -> its compiled version


def compiled(fn, backend=None):
    """The full-graph compiled version of `fn` (wrapped once per function and backend). Graphs are specialized
    per shape, so each resolution and each cache length compiles once. Dynamo keeps 8 cache entries per function
    by default, which three resolutions already exhaust, so the limit is raised to 64 the first time a region
    is compiled. `backend` defaults to None (the platform default - Inductor on GPU, where this pack compiles);
    the CPU smoke test passes "eager" because Inductor's CPU codegen needs OpenMP headers this toolchain lacks."""
    key = (fn, backend)
    wrapped = _COMPILED.get(key)
    if wrapped is None:
        config = torch._dynamo.config
        config.cache_size_limit = max(config.cache_size_limit, 64)
        kwargs = {} if backend is None else {"backend": backend}
        wrapped = _COMPILED[key] = torch.compile(fn, dynamic=False, fullgraph=True, **kwargs)
    return wrapped


def select(fn, region: str, regions, backend=None) -> object:
    """The compiled version of `fn` if `region` is in `regions`, otherwise `fn` itself."""
    return compiled(fn, backend) if region in regions else fn


def as_regions(value) -> frozenset[str]:
    """Validate a collection of region names."""
    regions = frozenset(str(item) for item in value)
    unknown = regions - set(REGIONS)
    if unknown:
        raise ValueError(f"unknown compile regions {sorted(unknown)}; expected a subset of {REGIONS}")
    return regions


# ----------------------------------------------------------------------------------------------- formulas and small modules


def rms_norm(x: torch.Tensor, normalized_shape, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """RMSNorm computed in fp32, returned in the dtype of `x`.

    FORK: the weight is upcast to fp32 alongside the activation. The fused CUDA rms_norm kernel requires
    input and weight dtypes to match; passing the bf16 weight through made every call fall back to the
    non-fused path and emitted a dynamo dtype-mismatch warning (layer_norm.cpp:349). bf16 -> fp32 is
    lossless, so the math is unchanged.
    """
    return F.rms_norm(x.float(), normalized_shape, weight.float() if weight is not None else None, eps).to(x.dtype)


def swiglu(x: torch.Tensor, w_proj: torch.Tensor, b_proj: torch.Tensor | None, w_out: torch.Tensor,
           b_out: torch.Tensor | None) -> torch.Tensor:
    """SwiGLU FFN: Linear(D -> 2*inner), split in two, inner * silu(gate), Linear(inner -> D).

    FORK #3: `w_proj` / `w_out` may be `(qweight, qscale_bits)` tuples (int8 convrot GEMM through
    quant.linear); with dense weight tensors the math is exactly the previous `F.linear`."""
    inner, gate = _linear(x, w_proj, b_proj).chunk(2, dim=-1)
    return _linear(inner * F.silu(gate), w_out, b_out)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE on the first `rot` channels (channel i pairs with channel i + rot/2); the remaining channels
    pass through. `cos` / `sin` of shape (N, 1, rot) broadcast to (B, N, heads, rot)."""
    rotary_dim = cos.shape[-1]
    x_rotary, x_pass = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = x_rotary.chunk(2, dim=-1)
    return torch.cat([x_rotary * cos + torch.cat([-second, first], dim=-1) * sin, x_pass], dim=-1)


class RMSNorm(nn.Module):
    """Parameter holder for `rms_norm`. With `elementwise_affine=False` it has no weight (q / k normalization)."""

    def __init__(self, dim: int, eps: float, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.normalized_shape = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.normalized_shape, self.weight, self.eps)


class _GateProjection(nn.Module):
    def __init__(self, dim: int, inner_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, 2 * inner_dim)


class FeedForward(nn.Module):
    """SwiGLU FFN with inner = ffn_mult * D. The submodule layout matches the checkpoint keys: `net.0.proj`
    (D -> 2*inner) and `net.2` (inner -> D); `net.1` is an empty placeholder."""

    def __init__(self, dim: int, ffn_mult: int) -> None:
        super().__init__()
        inner_dim = ffn_mult * dim
        self.net = nn.ModuleList([_GateProjection(dim, inner_dim), nn.Identity(), nn.Linear(inner_dim, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, out = self.net[0].proj, self.net[2]
        return swiglu(x, weight_payload(gate), gate.bias, weight_payload(out), out.bias)  # FORK #3


# ----------------------------------------------------------------------------------------------- K/V cache


class WindowCache:
    """K/V cache of one attention layer: K / V of all tokens of the previous latents in the window (oldest first,
    at most kt-1), each (B, h*w + carriers, heads, head_dim) in token order. K is normalized and not rotated."""

    def __init__(self, max_latents: int) -> None:
        self.max_latents = max_latents
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []

    def __len__(self) -> int:
        return len(self.keys)

    def push(self, key: torch.Tensor, value: torch.Tensor) -> None:
        self.keys.append(key)
        self.values.append(value)
        if len(self.keys) > self.max_latents:
            del self.keys[0], self.values[0]


# ----------------------------------------------------------------------------------------------- compute regions


def _norm(hidden_states: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The block's first RMSNorm."""
    return rms_norm(hidden_states, weight.shape, weight, eps)


def _qkv(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor | tuple, b_q: torch.Tensor | None,
    w_k: torch.Tensor | tuple, b_k: torch.Tensor | None,
    w_v: torch.Tensor | tuple, b_v: torch.Tensor | None,
    eps: float,
    heads: int,
    head_dim: int,
    patch_tokens: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cached_keys: list[torch.Tensor],
    cached_values: list[torch.Tensor],
):
    """Q/K/V stage: three projections, q/k normalization and RoPE - everything stays in token order (the
    window kernel consumes token-order tensors directly; upstream's NATTEN layout permutation is gone).

    Each `w_*` is a weight tensor (dense) or a `(qweight, qscale_bits)` tuple (quantized, FORK #3); `head_dim`
    is passed explicitly because a tuple weight slot carries no `.shape`. `cos` / `sin` have shape
    (latents in window, h*w, 1, rot), ordered oldest to current. q and the current latent's k use the last
    table; the i-th cached latent uses the i-th table.

    Returns q / k / v (all tokens, not rotated), the patch q (not rotated, for the carrier branch), the patch
    q (rotated), the patch k (rotated) and the patch v of every latent in the window (oldest first, current
    last), and the carrier k / v of the whole window concatenated.
    """
    dtype = hidden_states.dtype
    dim_head = head_dim  # FORK #3: passed explicitly - a tuple weight slot carries no .shape
    # FORK #3: _linear dispatches a dense weight tensor (bit-identical to the old F.linear) and a
    # (qweight, qscale_bits) tuple (int8 convrot custom op).
    query = rms_norm(_linear(hidden_states, w_q, b_q).unflatten(2, (heads, dim_head)), (dim_head,), None, eps)
    key = rms_norm(_linear(hidden_states, w_k, b_k).unflatten(2, (heads, dim_head)), (dim_head,), None, eps)
    value = _linear(hidden_states, w_v, b_v).unflatten(2, (heads, dim_head))
    cos, sin = cos.to(dtype), sin.to(dtype)
    patch_query = query[:, :patch_tokens]
    rotated_query = apply_rope(patch_query, cos[-1], sin[-1])
    latent_keys = [k[:, :patch_tokens] for k in cached_keys] + [key[:, :patch_tokens]]
    latent_values = [v[:, :patch_tokens] for v in cached_values] + [value[:, :patch_tokens]]
    rotated_keys = [apply_rope(k, cos[i], sin[i]) for i, k in enumerate(latent_keys)]
    register_key = torch.cat([k[:, patch_tokens:] for k in cached_keys] + [key[:, patch_tokens:]], dim=1)
    register_value = torch.cat([v[:, patch_tokens:] for v in cached_values] + [value[:, patch_tokens:]], dim=1)
    return query, key, value, patch_query, rotated_query, rotated_keys, latent_values, register_key, register_value


def _attention_output(
    patch_outs: list[torch.Tensor],
    patch_lses: list[torch.Tensor],
    register_outs: list[torch.Tensor],
    register_lses: list[torch.Tensor],
    w_out: torch.Tensor,
    b_out: torch.Tensor | None,
) -> torch.Tensor:
    """Exact log-sum-exp merge of the branches (one softmax per key set for the same queries equals one softmax
    over the union: out = sum_i exp(lse_i - logsumexp_i lse_i) * out_i), concatenation of the patch and carrier
    rows, and the output projection."""

    def merge(outs, lses):
        lse = torch.stack([l.float() for l in lses])
        weights = (lse - lse.logsumexp(dim=0)).exp().unsqueeze(-1).unbind(0)
        return sum(out.float() * weight for out, weight in zip(outs, weights)).to(outs[0].dtype)

    patch_rows = merge(patch_outs, patch_lses)
    hidden_states = torch.cat([patch_rows, merge(register_outs, register_lses)], dim=1).flatten(2, 3)
    return _linear(hidden_states, w_out, b_out)  # FORK #3: tuple-aware (quantized weight slot)


def _fused_attention_output(
    patch_rows: torch.Tensor,
    register_outs: list[torch.Tensor],
    register_lses: list[torch.Tensor],
    w_out: torch.Tensor,
    b_out: torch.Tensor | None,
) -> torch.Tensor:
    """Merge the carrier-query branches and project the fused patch rows in one graph."""
    lse = torch.stack([item.float() for item in register_lses])
    weights = (lse - lse.logsumexp(dim=0)).exp().unsqueeze(-1).unbind(0)
    register_rows = sum(out.float() * weight for out, weight in zip(register_outs, weights)).to(patch_rows.dtype)
    hidden_states = torch.cat([patch_rows, register_rows], dim=1).flatten(2, 3)
    return _linear(hidden_states, w_out, b_out)  # FORK #3: tuple-aware (quantized weight slot)


def _block_tail(
    hidden_states: torch.Tensor,
    attn_out: torch.Tensor,
    scale1: torch.Tensor,
    norm2_weight: torch.Tensor,
    eps: float,
    w_proj: torch.Tensor, b_proj: torch.Tensor | None,
    w_out: torch.Tensor, b_out: torch.Tensor | None,
    scale2: torch.Tensor,
) -> torch.Tensor:
    """Second half of the block: LayerScale residual, RMSNorm, SwiGLU FFN, LayerScale residual."""
    hidden_states = hidden_states + attn_out * scale1
    normed = rms_norm(hidden_states, norm2_weight.shape, norm2_weight, eps)
    return hidden_states + swiglu(normed, w_proj, b_proj, w_out, b_out) * scale2


# ----------------------------------------------------------------------------------------------- modules


class CausalWindowAttention(nn.Module):
    """Causal window attention (see the module docstring). Parameter names match the checkpoints: `to_q` / `to_k` /
    `to_v` / `to_out.0`; the q / k normalization has no parameters.

    `forward(x, rope, grid, cache)`: `x` holds the tokens of **one latent**, `[h*w patches][carriers]`, shape
    (B, h*w + carriers, dim); `grid = (h, w)`; `rope = (cos, sin)` covers the patches of every latent in the window
    (cached ones and the current one, oldest first), each (1, (len(cache)+1)*h*w, 1, rot). It reads the K / V of
    past latents from `cache` and pushes the current latent's K / V afterwards. Returns (B, h*w + carriers, dim).
    """

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, window_size, eps: float, backend: str) -> None:
        super().__init__()
        window_size = tuple(int(k) for k in window_size)
        if len(window_size) != 3 or min(window_size) < 1:
            raise ValueError(f"window_size must be 3 positive integers (kt, kh, kw), got {window_size}")
        self.num_heads, self.head_dim, self.window_size = num_heads, head_dim, window_size
        resolve_backend(backend)  # FORK: validates the config (auto / cutlass-fna); the fork has a single backend
        inner_dim = num_heads * head_dim
        self.norm_q = RMSNorm(head_dim, eps, elementwise_affine=False)
        self.norm_k = RMSNorm(head_dim, eps, elementwise_affine=False)
        self.to_q = nn.Linear(dim, inner_dim)
        self.to_k = nn.Linear(dim, inner_dim)
        self.to_v = nn.Linear(dim, inner_dim)
        self.to_out = nn.ModuleList([nn.Linear(inner_dim, dim)])
        self.fused = False
        self._qkv_fn, self._attention_output_fn = _qkv, _attention_output  # see CausalWindowBlock.bind_regions
        self._fused_attention_output_fn = _fused_attention_output

    def new_cache(self) -> WindowCache:
        return WindowCache(max_latents=self.window_size[0] - 1)

    def enable_fused_attention(self) -> bool:
        """Enable the fused BF16 Triton kernels (window 2x7x7, head_dim 64). Returns whether the fused path is
        active: it needs Triton and a CUDA device - without either the flag stays off and the standard path
        runs."""
        if self.window_size != FUSED_WINDOW or self.head_dim != 64:
            raise ValueError(f"fused attention requires window_size={FUSED_WINDOW} and head_dim=64")
        # FORK: upstream disabled this on the claim that the Triton kernels are Hopper-only. They are portable
        # Triton (tl.dot / exp2 / pointer math - no Hopper-only intrinsics) and validated on Blackwell
        # (sm_120); forward() gates per call on device / dtype / grid / carrier count, so
        # anything else falls back to the standard path unchanged.
        self.fused = _FUSED_IMPORT_OK and torch.cuda.is_available()
        return self.fused

    # FORK: the fused path (enabled by enable_fused_attention on CUDA; config runtime.fused_attention). Both
    # attention branches run as Triton kernels here: the patch branch in fused_local_carrier_attention and the
    # carrier branch in fused_register_attention (upstream ran the carrier branch as an eager per-latent
    # _fmha_torch loop; see the merge comment below).
    def _fused_forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        height: int,
        width: int,
        patch_tokens: int,
        cache: WindowCache,
    ) -> torch.Tensor:
        shape = (self.num_heads, self.head_dim)
        # FORK #3: weight_payload / _linear so the fused path stays consistent with quantized weights - the
        # projections run as eager custom ops (the compiled qkv region is bypassed on this path).
        raw_query = _linear(x, weight_payload(self.to_q), self.to_q.bias).unflatten(2, shape)
        raw_key = _linear(x, weight_payload(self.to_k), self.to_k.bias).unflatten(2, shape)
        value = _linear(x, weight_payload(self.to_v), self.to_v.bias).unflatten(2, shape)
        query, key, rotated_query, rotated_keys = fused_qk_norm_rope(
            raw_query, raw_key, cache.keys, cos, sin, patch_tokens, self.norm_q.eps
        )
        latent_keys = [*cache.keys, key]
        latent_values = [*cache.values, value]
        register_key = torch.cat([item[:, patch_tokens:] for item in latent_keys], dim=1)
        register_value = torch.cat([item[:, patch_tokens:] for item in latent_values], dim=1)
        patch_rows = fused_local_carrier_attention(
            rotated_query, query, rotated_keys, latent_values,
            register_key, register_value, height, width, self.window_size[1],
        )
        # FORK: the carrier queries see every token of every latent in the window with no RoPE and no
        # windowing, so the per-latent `_fmha_torch` loop upstream runs here (plus the exact LSE merge of
        # its results) is one attention over the concatenated keys - a single fused kernel replaces the
        # launch-heavy eager loop. The single-element lists keep `_fused_attention_output`'s merge an
        # identity (exp(lse - logsumexp([lse])) == 1), so the compiled output region is unchanged.
        register_query = query[:, patch_tokens:].contiguous()
        register_out, register_lse = fused_register_attention(
            register_query, latent_keys, latent_values, self.head_dim**-0.5)
        cache.push(key, value)
        return self._fused_attention_output_fn(  # FORK #3: weight_payload
            patch_rows, [register_out], [register_lse], weight_payload(self.to_out[0]), self.to_out[0].bias
        )

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int], cache: WindowCache) -> torch.Tensor:
        height, width = grid
        patch_tokens = height * width
        num_latents = len(cache) + 1
        cos, sin = rope
        cos, sin = cos.view(num_latents, patch_tokens, 1, -1), sin.view(num_latents, patch_tokens, 1, -1)
        if (
            self.fused
            and x.is_cuda  # FORK: the Triton kernels need a CUDA device
            and min(height, width) >= self.window_size[1]
            and x.dtype == torch.bfloat16
            and x.shape[1] - patch_tokens == 5
        ):
            return self._fused_forward(x, cos, sin, height, width, patch_tokens, cache)
        kernel_size = (min(self.window_size[1], height), min(self.window_size[2], width))  # a window larger than the grid clamps to it
        # FORK #3: weight_payload passes the (qweight, qscale_bits) tuple of a quantized Linear in place of
        # the weight tensor; head_dim is passed explicitly because a tuple carries no .shape.
        query, key, value, patch_query, rotated_query, rotated_keys, values, register_key, register_value = self._qkv_fn(
            x,
            weight_payload(self.to_q), self.to_q.bias,
            weight_payload(self.to_k), self.to_k.bias,
            weight_payload(self.to_v), self.to_v.bias,
            self.norm_q.eps, self.num_heads, self.head_dim, patch_tokens, cos, sin, cache.keys, cache.values,
        )
        scale = self.head_dim**-0.5
        # Patch queries: one kh x kw window attention per latent in the window, plus one FMHA over all carriers.
        patch_outs, patch_lses = [], []
        for latent_key, latent_value in zip(rotated_keys, values):
            out, lse = _window_attention_torch(rotated_query, latent_key, latent_value, height, width, kernel_size, scale)
            patch_outs.append(out)
            patch_lses.append(lse)
        out, lse = _fmha_torch(patch_query, register_key, register_value, scale)  # FORK
        patch_outs.append(out)
        patch_lses.append(lse)
        # Carrier queries: one FMHA over all tokens of each latent in the window.
        register_query = query[:, patch_tokens:].contiguous()
        register_outs, register_lses = [], []
        for latent_key, latent_value in zip([*cache.keys, key], [*cache.values, value]):
            out, lse = _fmha_torch(register_query, latent_key, latent_value, scale)  # FORK
            register_outs.append(out)
            register_lses.append(lse)
        cache.push(key, value)
        return self._attention_output_fn(  # FORK #3: weight_payload
            patch_outs, patch_lses, register_outs, register_lses,
            weight_payload(self.to_out[0]), self.to_out[0].bias,
        )


class CausalWindowBlock(nn.Module):
    """`RMSNorm -> CausalWindowAttention -> LayerScale -> RMSNorm -> FeedForward -> LayerScale` with two residuals.
    Parameter names match the checkpoints: `norm1` / `attn` / `scale1` / `norm2` / `ff` / `scale2`.
    `forward(x, rope, grid, cache)` has the same signature as the attention."""

    def __init__(self, *, dim: int, num_heads: int, head_dim: int, window_size, ffn_mult: int, norm_eps: float, backend: str) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim, norm_eps)
        self.attn = CausalWindowAttention(dim=dim, num_heads=num_heads, head_dim=head_dim, window_size=window_size, eps=norm_eps,
                                          backend=backend)
        self.scale1 = nn.Parameter(torch.zeros(dim))
        self.norm2 = RMSNorm(dim, norm_eps)
        self.ff = FeedForward(dim, ffn_mult)
        self.scale2 = nn.Parameter(torch.zeros(dim))
        self._norm_fn, self._tail_fn = _norm, _block_tail  # see bind_regions

    def new_cache(self) -> WindowCache:
        return self.attn.new_cache()

    def bind_regions(self, regions, backend=None) -> None:
        """Bind an implementation to every compute region of this block: compiled if the region name is in
        `regions` (a subset of `REGIONS`), eager otherwise. The fused attention merge follows `attention_output`.
        `backend` (default None = the platform default) is forwarded to every compiled region - the CPU smoke
        test passes "eager"."""
        self._norm_fn = select(_norm, "norm", regions, backend)
        self._tail_fn = select(_block_tail, "block_tail", regions, backend)
        self.attn._qkv_fn = select(_qkv, "qkv", regions, backend)
        self.attn._attention_output_fn = select(_attention_output, "attention_output", regions, backend)
        if self.attn.fused:
            self.attn._fused_attention_output_fn = select(_fused_attention_output, "attention_output", regions, backend)

    def forward(self, x: torch.Tensor, rope: tuple[torch.Tensor, torch.Tensor], grid: tuple[int, int], cache: WindowCache) -> torch.Tensor:
        # Submodules are called through .forward (skipping nn.Module.__call__): per-latent streaming at 480p / 720p
        # is bound by CPU dispatch, and this saves a few microseconds per layer.
        attn_out = self.attn.forward(self._norm_fn(x, self.norm1.weight, self.norm1.eps), rope, grid, cache)
        gate, out = self.ff.net[0].proj, self.ff.net[2]
        # FORK #3: weight_payload passes (qweight, qscale_bits) tuples for quantized FFN linears.
        return self._tail_fn(x, attn_out, self.scale1, self.norm2.weight, self.norm2.eps,
                           weight_payload(gate), gate.bias, weight_payload(out), out.bias, self.scale2)
