"""The model classes: `LiveVAEEncoder` (frames -> latents) and `LiveVAEDecoder` (latents -> frames).

Both are streaming models built on the same trunk (`causal_window.CausalWindowBlock` x L with per-layer K/V
caches); the pieces they share are plain module-level functions, called explicitly from each class. The
architecture is given entirely by constructor arguments, whose names are the keys of the JSON configs:

    latent_channels, latent_mean, latent_std      latent width and its per-channel normalization statistics
    patch_size, patch_size_t                      spatial and temporal patch size (pixels / frames per token)
    frames_per_latent, frames_per_latent_repeat   how many frames each latent covers; with repeat the list cycles
                                                  (H3: [1, 4, 4, 4, 4]), without it the last entry repeats forever
                                                  (Wan2.2: [1, 4])
    rope_theta, rope_axes_dim, rope_time_unit,    RoPE setup, see `RoPE3D`; `rope_time_unit` is "frame" or
    rope_time_scale, rope_spatial_step,           "latent"
    rope_precision
    num_layers, num_attention_heads,              transformer trunk
    attention_head_dim, window_size,
    num_register_tokens, ffn_mult, norm_eps
    backend                                       window-attention backend: "auto" / "cutlass-fna" (FORK: NATTEN is gone)

A model instance handles one video stream at a time (the state lives in the instance). Several streams of the
same resolution can share the batch dimension. Call `reset()` before every new video - the K/V cache must not
leak between videos (the pack's adapter does that around every encode / decode).
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn as nn

from .causal_window import REGIONS, CausalWindowBlock, as_regions
from .quant import linear as _linear, weight_payload  # FORK #3: int8_convrot dispatch

PIXEL_CHANNELS = 3  # RGB
ROPE_PRECISIONS = {"bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64}


def _device_guard(device: torch.device):
    """FORK: make the model's CUDA device current for the call (the fused Triton kernels launch there), but
    no-op on CPU devices - `torch.cuda.device()` raises there (CPU test-kit path, ComfyUI --cpu-vae)."""
    return torch.cuda.device(device) if device.type == "cuda" else contextlib.nullcontext()


# ----------------------------------------------------------------------------------------------- frames <-> latents

def latent_span(frames_per_latent, repeat: bool, index: int) -> int:
    """Number of pixel frames covered by latent `index`."""
    n = len(frames_per_latent)
    return frames_per_latent[index % n if repeat else min(index, n - 1)]


def first_frame(frames_per_latent, repeat: bool, index: int) -> int:
    """Index of the first frame covered by latent `index`."""
    n = len(frames_per_latent)
    if repeat:
        return (index // n) * sum(frames_per_latent) + sum(frames_per_latent[: index % n])
    return sum(frames_per_latent[: min(index, n - 1)]) + max(0, index - (n - 1)) * frames_per_latent[-1]


# ----------------------------------------------------------------------------------------------- model pieces


class Patchify(nn.Module):
    """Pixels (B, 3, pt, H, W), the pt frame slots of one latent, to tokens (B, h*w, 3*pt*p*p).
    Token order is (h, w); feature order is (c, t, y, x). No parameters."""

    def __init__(self, patch_size: int, patch_size_t: int) -> None:
        super().__init__()
        self.patch_size, self.patch_size_t = patch_size, patch_size_t

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        batch_size, channels, slots, height, width = frames.shape
        p, pt = self.patch_size, self.patch_size_t
        num_latents, h, w = slots // pt, height // p, width // p
        x = frames.view(batch_size, channels, num_latents, pt, h, p, w, p)
        return x.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(batch_size, num_latents * h * w, channels * pt * p * p)


class Unpatchify(nn.Module):
    """Tokens (B, h*w, 3*pt*p*p) to pixels (B, 3, pt, p*h, p*w); the inverse of `Patchify`. No parameters."""

    def __init__(self, patch_size: int, patch_size_t: int, channels: int = PIXEL_CHANNELS) -> None:
        super().__init__()
        self.patch_size, self.patch_size_t, self.channels = patch_size, patch_size_t, channels

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch_size = tokens.shape[0]
        p, pt, c = self.patch_size, self.patch_size_t, self.channels
        x = tokens.view(batch_size, 1, height, width, c, pt, p, p)
        return x.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(batch_size, c, pt, height * p, width * p)


class RoPE3D(nn.Module):
    """Three-axis (t, h, w) RoPE: the time coordinates of a latent window times an (h, w) grid give (cos, sin),
    each (1, T*h*w, 1, rot) in fp32, token order (t, h, w).

    - `axes_dim = (d_t, d_h, d_w)`: rotated channels per axis (even); rot = sum(d). Axis `a` uses the frequencies
      `1 / theta ** (arange(0, d_a, 2) / d_a)` and angle = coordinate * frequency. The three axes are concatenated
      as t, h, w and then duplicated (rotate-half layout, see `causal_window.apply_rope`).
    - Spatial coordinate = token index * `spatial_step`. Time coordinates are supplied by the caller.
    - `precision` is the precision of the frequency table and must match how the weights were trained.
      `float64`: frequencies and angles in fp64. `float32`: both in fp32. `bfloat16`: frequencies are computed in
      fp32 and rounded to bf16, angles are computed in fp32. cos / sin are always returned in fp32.

    The frequency table is built on the CPU and is not a buffer, so `.to(dtype)` on the module does not change it.
    Tables are cached per (time coordinates, h, w, device).
    """

    def __init__(self, theta: float, axes_dim, spatial_step: float, precision: str) -> None:
        super().__init__()
        if precision not in ROPE_PRECISIONS:
            raise ValueError(f"rope_precision must be one of {tuple(ROPE_PRECISIONS)}, got {precision!r}")
        axes_dim = tuple(int(d) for d in axes_dim)
        if len(axes_dim) != 3 or any(d <= 0 or d % 2 for d in axes_dim):
            raise ValueError(f"rope_axes_dim must be 3 positive even integers (t, h, w), got {axes_dim}")
        self.axes_dim, self.spatial_step, self.precision = axes_dim, float(spatial_step), precision
        self.rotary_dim = sum(axes_dim)
        self._compute_dtype = torch.float64 if precision == "float64" else torch.float32
        self._freqs = [(1.0 / theta ** (torch.arange(0, d, 2, dtype=self._compute_dtype) / d)).to(ROPE_PRECISIONS[precision])
                       for d in axes_dim]
        self._tables: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}

    def forward(self, times: torch.Tensor, height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tuple(times.tolist()), height, width, str(device))
        if key not in self._tables:
            grids = [
                times.to(device=device, dtype=torch.float32),
                torch.arange(height, dtype=torch.float32, device=device) * self.spatial_step,
                torch.arange(width, dtype=torch.float32, device=device) * self.spatial_step,
            ]
            positions = torch.stack(torch.meshgrid(*grids, indexing="ij"), dim=-1).flatten(0, 2)[None].to(self._compute_dtype)
            angles = torch.cat([positions[..., axis, None] * freq.to(device) for axis, freq in enumerate(self._freqs)], dim=-1)
            angles = angles.tile(2).unsqueeze(2)
            self._tables[key] = (angles.cos().float(), angles.sin().float())
        return self._tables[key]


# ----------------------------------------------------------------------------------------------- shared trunk logic
# Plain functions taking the model as their first argument; both classes call them explicitly.


def _init_trunk(
    model: nn.Module,
    *,
    latent_channels: int,
    latent_mean,
    latent_std,
    patch_size: int,
    patch_size_t: int,
    frames_per_latent,
    frames_per_latent_repeat: bool,
    rope_theta: float,
    rope_axes_dim,
    rope_time_unit: str,
    rope_time_scale: float,
    rope_spatial_step: float,
    rope_precision: str,
    num_layers: int,
    num_attention_heads: int,
    attention_head_dim: int,
    window_size,
    num_register_tokens: int,
    ffn_mult: int,
    norm_eps: float,
    backend: str = "auto",
) -> None:
    """Validate the config and build everything the encoder and the decoder have in common."""
    if len(latent_mean) != latent_channels or len(latent_std) != latent_channels:
        raise ValueError(f"latent_mean / latent_std have {len(latent_mean)} / {len(latent_std)} entries, "
                         f"expected latent_channels={latent_channels}")
    frames_per_latent = tuple(int(f) for f in frames_per_latent)
    if not frames_per_latent or min(frames_per_latent) < 1 or max(frames_per_latent) > patch_size_t:
        raise ValueError(f"every frames_per_latent entry must be in [1, patch_size_t={patch_size_t}], got {frames_per_latent}")
    if rope_time_unit not in ("frame", "latent"):
        raise ValueError(f"rope_time_unit must be frame / latent, got {rope_time_unit!r}")
    if sum(rope_axes_dim) > attention_head_dim:
        raise ValueError(f"rope_axes_dim {tuple(rope_axes_dim)} sums to more than attention_head_dim={attention_head_dim}")
    model.dim = num_attention_heads * attention_head_dim
    model.latent_channels = latent_channels
    model.patch_size, model.patch_size_t = patch_size, patch_size_t
    model.frames_per_latent, model.frames_per_latent_repeat = frames_per_latent, bool(frames_per_latent_repeat)
    model.rope_time_unit, model.rope_time_scale = rope_time_unit, float(rope_time_scale)
    model.window_size = tuple(int(k) for k in window_size)
    model.register_buffer("latent_mean", torch.tensor(latent_mean, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)
    model.register_buffer("latent_std", torch.tensor(latent_std, dtype=torch.float32).view(1, -1, 1, 1, 1), persistent=False)

    model.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, model.dim))
    model.rope = RoPE3D(rope_theta, rope_axes_dim, rope_spatial_step, rope_precision)
    model.transformer_blocks = nn.ModuleList([
        CausalWindowBlock(dim=model.dim, num_heads=num_attention_heads, head_dim=attention_head_dim, window_size=window_size,
                          ffn_mult=ffn_mult, norm_eps=norm_eps, backend=backend)
        for _ in range(num_layers)
    ])
    model.norm_out = nn.LayerNorm(model.dim, eps=norm_eps)
    model.compile_regions = frozenset(REGIONS)
    model.compile_model = False


def _reset(model: nn.Module) -> None:
    """Shared part of `reset()`: clear the K/V caches, the latent counter and the pinned grid."""
    model._caches = [block.new_cache() for block in model.transformer_blocks]
    model._index = 0
    model._grid: tuple[int, int] | None = None


def _window_times(model: nn.Module, first: int, last: int) -> torch.Tensor:
    """RoPE time coordinates of latents first..last, rebased so that the oldest one is at 0."""
    fpl, repeat = model.frames_per_latent, model.frames_per_latent_repeat
    index = range(first, last + 1)
    units = [first_frame(fpl, repeat, i) for i in index] if model.rope_time_unit == "frame" else list(index)
    times = model.rope_time_scale * torch.tensor(units, dtype=torch.float32)
    return times - times[0]


def _run_blocks(model: nn.Module, tokens: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    """Run one latent's tokens through the trunk and advance the latent counter."""
    rope = model.rope(_window_times(model, model._index - len(model._caches[0]), model._index), *grid, tokens.device)
    for block, cache in zip(model.transformer_blocks, model._caches):
        tokens = block.forward(tokens, rope, grid, cache)  # .forward: skip nn.Module.__call__ overhead
    model._index += 1
    return model.norm_out(tokens[:, : grid[0] * grid[1]])


def _project(model: nn.Module, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`proj_in` / `proj_out`. FORK #3: through quant.linear - a quantized layer (weight_payload yields a
    (qweight, qscale_bits) tuple) runs the int8 convrot custom op, a dense weight the plain F.linear math."""
    return _linear(x, weight_payload(layer), layer.bias)


def apply_switches(model: nn.Module, *, fused_attention: bool = False,
                   compile_regions=None, compile_model: bool = False) -> nn.Module:
    """Apply inference switches to a loaded model (after `.to(device)`); `livevae.load_model` calls this with
    the values from the config's `runtime` section.

    fused_attention: use the fused Triton attention kernels (CUDA devices; ignored elsewhere).
    compile_regions: names from `causal_window.REGIONS` to run through torch.compile; None keeps the current
        setting (all four by default), an empty collection disables torch.compile.
    compile_model: additionally compile the whole model with `nn.Module.compile` (the "global" policy).
    """
    if fused_attention:
        for block in model.transformer_blocks:
            block.attn.enable_fused_attention()
    if compile_regions is not None:
        model.compile_regions = as_regions(compile_regions)
    for block in model.transformer_blocks:
        block.bind_regions(model.compile_regions)
    if compile_model and not model.compile_model:
        model.compile(dynamic=False, fullgraph=False)
        model.compile_model = True
    model.reset()
    return model


def _runtime_report(model: nn.Module) -> dict:
    """The inference switches that are actually in effect."""
    return {
        "compile_regions": [region for region in REGIONS if region in model.compile_regions],
        "compile_model": model.compile_model,
        "fused_attention": model.transformer_blocks[0].attn.fused,
        "quantized_modules": getattr(model, "_livevae_quant_modules", 0),  # FORK #3
    }


# ----------------------------------------------------------------------------------------------- the two models


class LiveVAEEncoder(nn.Module):
    """Streaming encoder: pixels in [-1, 1] to normalized latents, one latent at a time.

    As soon as the frames of one latent are available (the span comes from `frames_per_latent`; when the span is
    shorter than `patch_size_t`, zero frames are prepended):
    patchify -> proj_in -> append carriers -> trunk -> proj_out (2C: mean | logvar) -> take the mean
    -> (mean - latent_mean) / latent_std

    `forward(x)` continues the current video: x (B, 3, k, H, W) with any k (one frame or a whole clip) returns the
    latents completed by this call, (B, C, m, H/16, W/16), with m = 0 while the pending frames do not fill a
    latent yet. Feeding a clip at once or frame by frame gives the same result. The output is the normalized
    latent the diffusion model works in (the same space as the original VAE encoder), so it can be fed to the
    original decoder or to `LiveVAEDecoder`.
    """

    def __init__(self, **config) -> None:
        super().__init__()
        _init_trunk(self, **config)
        self.patchify = Patchify(self.patch_size, self.patch_size_t)
        self.proj_in = nn.Linear(PIXEL_CHANNELS * self.patch_size_t * self.patch_size * self.patch_size, self.dim)
        self.proj_out = nn.Linear(self.dim, 2 * self.latent_channels)
        for block in self.transformer_blocks:
            block.bind_regions(self.compile_regions)
        self.reset()

    def reset(self) -> None:
        """Start a new video: clear the K/V caches, the frames waiting for a full latent, the latent counter and
        the cached carriers."""
        _reset(self)
        self._pending: list[torch.Tensor] = []  # each (B, 3, 1, H, W)
        self._carriers: torch.Tensor | None = None  # registers + zero token, built on the first forward of a video

    def runtime_report(self) -> dict:
        return _runtime_report(self)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The Triton kernels launch on the current CUDA device, so make the model's device current for the call.
        with _device_guard(self.register_tokens.device):  # FORK
            return self._forward(x)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _, height, width = x.shape
        if channels != PIXEL_CHANNELS or height % self.patch_size or width % self.patch_size:
            raise ValueError(f"expected (B, {PIXEL_CHANNELS}, k, H, W) with H and W multiples of {self.patch_size}, got {tuple(x.shape)}")
        h, w = height // self.patch_size, width // self.patch_size
        if self._grid not in (None, (h, w)):
            raise ValueError(f"token grid changed from {self._grid} to {(h, w)} within one video; call reset() first")
        self._grid = (h, w)
        x = x.to(self.register_tokens.dtype)  # FORK #3: proj_in may be quantized (no weight Parameter); registers never are
        self._pending.extend(x.split(1, dim=2))
        if self._carriers is None:
            self._carriers = torch.cat([self.register_tokens, torch.zeros_like(self.register_tokens[:, :1])], dim=1)
        fpl, repeat = self.frames_per_latent, self.frames_per_latent_repeat
        pieces = []
        while len(self._pending) >= (span := latent_span(fpl, repeat, self._index)):
            real, self._pending = self._pending[:span], self._pending[span:]
            if span < self.patch_size_t:  # prepend zero frames to fill the patch_size_t frame slots
                real = [real[0].new_zeros(batch_size, PIXEL_CHANNELS, self.patch_size_t - span, height, width), *real]
            tokens = _project(self, self.proj_in, self.patchify(torch.cat(real, dim=2)))
            tokens = torch.cat([tokens, self._carriers.expand(batch_size, -1, -1)], dim=1)
            moments = _project(self, self.proj_out, _run_blocks(self, tokens, (h, w)))
            pieces.append(moments.view(batch_size, 1, h, w, -1).permute(0, 4, 1, 2, 3))
        if not pieces:
            return x.new_empty(batch_size, self.latent_channels, 0, h, w)
        moments = torch.cat(pieces, dim=2)  # (B, 2C, m, h, w)
        # The latent is written into the first C channels of a buffer laid out like `moments`, so the decoder's
        # proj_in sees the same memory layout regardless of how the latent was produced.
        z = torch.empty_like(moments)[:, : self.latent_channels]
        mean = moments[:, : self.latent_channels]
        return torch.div(mean - self.latent_mean.to(z.dtype), self.latent_std.to(z.dtype), out=z)


class LiveVAEDecoder(nn.Module):
    """Streaming decoder: normalized latents to pixels in [-1, 1], one latent at a time.

    For every latent: denormalize (z * latent_std + latent_mean) -> proj_in -> append carriers -> trunk
    -> proj_out -> unpatchify into `patch_size_t` frames -> keep the last `span` frames, the ones this latent
    covers (the span comes from `frames_per_latent`).

    `forward(z)` continues the current video: z (B, C, m, h, w) returns the frames decoded from these m latents,
    (B, 3, k, 16h, 16w). Feeding all latents at once or one by one gives the same result. The input is the
    normalized latent the diffusion model works in (the same space as the original VAE encoder output).
    """

    def __init__(self, **config) -> None:
        super().__init__()
        _init_trunk(self, **config)
        self.proj_in = nn.Linear(self.latent_channels, self.dim)
        self.proj_out = nn.Linear(self.dim, PIXEL_CHANNELS * self.patch_size_t * self.patch_size * self.patch_size)
        self.unpatchify = Unpatchify(self.patch_size, self.patch_size_t)
        for block in self.transformer_blocks:
            block.bind_regions(self.compile_regions)
        self.reset()

    def reset(self) -> None:
        """Start a new video: clear the K/V caches and the latent counter."""
        _reset(self)
        self._carriers: torch.Tensor | None = None  # registers + zero token, built on the first forward of a video

    def runtime_report(self) -> dict:
        return _runtime_report(self)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # The Triton kernels launch on the current CUDA device, so make the model's device current for the call.
        with _device_guard(self.register_tokens.device):  # FORK
            return self._forward(z)

    def _forward(self, z: torch.Tensor) -> torch.Tensor:
        batch_size, channels, num_latents, height, width = z.shape
        if channels != self.latent_channels:
            raise ValueError(f"got {channels} latent channels, expected latent_channels={self.latent_channels}")
        if self._grid not in (None, (height, width)):
            raise ValueError(f"latent grid changed from {self._grid} to {(height, width)} within one video; call reset() first")
        self._grid = (height, width)
        z = z.to(self.register_tokens.dtype)  # FORK #3: proj_in may be quantized (no weight Parameter); registers never are
        z = z * self.latent_std.to(z.dtype) + self.latent_mean.to(z.dtype)
        if self._carriers is None:
            self._carriers = torch.cat([self.register_tokens, torch.zeros_like(self.register_tokens[:, :1])], dim=1)
        fpl, repeat = self.frames_per_latent, self.frames_per_latent_repeat
        pieces = []
        for j in range(num_latents):
            tokens = _project(self, self.proj_in, z[:, :, j].permute(0, 2, 3, 1).reshape(batch_size, height * width, channels))
            tokens = torch.cat([tokens, self._carriers.expand(batch_size, -1, -1)], dim=1)
            span = latent_span(fpl, repeat, self._index)
            pixels = self.unpatchify(_project(self, self.proj_out, _run_blocks(self, tokens, (height, width))), height, width)
            pieces.append(pixels[:, :, self.patch_size_t - span:])
        if not pieces:
            return z.new_empty(batch_size, PIXEL_CHANNELS, 0, height * self.patch_size, width * self.patch_size)
        return torch.cat(pieces, dim=2)
