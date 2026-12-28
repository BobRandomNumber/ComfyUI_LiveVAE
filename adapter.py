"""The `first_stage_model` of the pack: LiveVAE's streaming encoder / decoder behind the `comfy.sd.VAE`
contract of the MiniMax H3 branch of `comfy/sd.py`.

Contract (mirrors what the native H3 VAE promises `comfy.sd.VAE`):
- `encode(pixels)` takes (B, 3, T, H, W) in [-1, 1] (the default `process_input` x*2-1 feeds it) and
  returns normalized latents (B, 24, m, H/16, W/16). LiveVAE's latent space is the native H3 one (the
  config's latent_mean / latent_std are digit-identical to comfy.ldm.minimax.vae.LATENTS_MEAN /
  LATENTS_STD), so no extra scaling happens anywhere in the pipeline. The posterior mean is returned
  (no sampling), trailing frames that do not fill a latent are dropped.
- `decode(latents)` takes normalized latents and returns pixels finalized to [0, 1]: LiveVAE decodes to
  [-1, 1] unclamped and the H3 branch keeps `process_output` the identity, so the x*0.5+0.5 + clamp
  happens here, like it happens inside the native VAE.
- Every call is one fresh video stream (`reset()` first): LiveVAE is a causal streaming model whose K/V
  cache must not leak between videos.
- `encode_tiled` / `decode_tiled` are passthroughs: the H3 branch marks `handles_tiling = True`, and
  comfy.sd.VAE's OOM fallback / `VAEDecodeTiled` then call these. Tiling a causal streaming model with
  state resets would seam the video, so both honestly process the whole input instead.
"""
import torch
from torch import nn


class LiveVAEAdapter(nn.Module):
    def __init__(self, encoder: nn.Module, decoder: nn.Module) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    @torch.inference_mode()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        """(B, 3, T, H, W) pixels in [-1, 1] -> (B, 24, m, H/16, W/16) normalized latents."""
        self.encoder.reset()
        return self.encoder(pixels)

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """(B, 24, m, h, w) normalized latents -> (B, 3, T, 16h, 16w) pixels in [0, 1]."""
        self.decoder.reset()
        pixels = self.decoder(latents)  # [-1, 1], unclamped; freshly allocated, so the finalize runs in place (no full-video temporaries)
        return pixels.mul_(0.5).add_(0.5).clamp_(0.0, 1.0)

    def encode_tiled(self, pixels: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.encode(pixels)

    def decode_tiled(self, latents: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.decode(latents)
