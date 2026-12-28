"""The pack's single node: "Load LiveVAE (H3)".

Builds a genuine `comfy.sd.VAE` around the vendored LiveVAE with the `no_init=True` pattern, replicating
the attributes of the MiniMax H3 branch of `comfy/sd.py`, so every stock node that consumes a VAE - and
every H3 conditioning node - works unmodified. The stock `VAELoader` cannot detect LiveVAE checkpoints
(its H3 branch keys off the native VAE's state-dict layout), hence this loader.
"""
import os

import torch

import folder_paths
from comfy import model_management
import comfy.model_patcher
import comfy.sd

from .adapter import LiveVAEAdapter
from .livevae import load_config, load_model

PACK_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(PACK_DIR, "configs", "h3.json")
# Node defaults: the int8_convrot export (fastest decode). The BF16 encoder.safetensors /
# decoder.safetensors of the LiveVAE release stay selectable in the dropdown.
DEFAULT_ENCODER = "livevae_h3_encoder_int8_convrot.safetensors"
DEFAULT_DECODER = "livevae_h3_decoder_int8_convrot.safetensors"


class LoadLiveVAEH3:
    DESCRIPTION = ("LiveVAE: the causal-window streaming video VAE for MiniMax-H3. Feed it to stock "
                   "VAEDecode / VAEEncode and the H3 conditioning nodes. Weights: the int8_convrot "
                   "export by default (see the pack README), or the BF16 encoder.safetensors / "
                   "decoder.safetensors of the LiveVAE release - loose in models/vae.")
    CATEGORY = "LiveVAE"
    RETURN_TYPES = ("VAE",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        files = folder_paths.get_filename_list("vae")
        return {
            "required": {
                "encoder": (files, {"default": DEFAULT_ENCODER, "tooltip": "The LiveVAE encoder weights (default: the int8_convrot export; the BF16 encoder.safetensors also works)."}),
                "decoder": (files, {"default": DEFAULT_DECODER, "tooltip": "The LiveVAE decoder weights (default: the int8_convrot export; the BF16 decoder.safetensors also works)."}),
            }
        }

    def load(self, encoder, decoder):
        paths = {}
        for part, choice in (("encoder", encoder), ("decoder", decoder)):
            try:
                paths[part] = folder_paths.get_full_path_or_raise("vae", choice)
            except Exception:
                raise FileNotFoundError(
                    f"LiveVAE: {part} weights not found: {choice!r}. Pick the BF16 {part}.safetensors "
                    "of the MeiGen-AI/LiveVAE release (loose in your models/vae folder) in the node, "
                    "or point it at an int8_convrot export (see the pack README)."
                )

        cfg = load_config(CONFIG_PATH)
        cfg["encoder"]["ckpt"] = paths["encoder"]
        cfg["decoder"]["ckpt"] = paths["decoder"]
        # Weights load on the CPU (bf16); the model patcher then manages VRAM exactly like a stock VAE.
        adapter = LiveVAEAdapter(
            load_model(cfg, "encoder", "cpu"),
            load_model(cfg, "decoder", "cpu"),
        )
        return (_build_vae(adapter),)


def _build_vae(adapter: LiveVAEAdapter) -> comfy.sd.VAE:
    """A genuine comfy.sd.VAE with the attributes of the MiniMax H3 branch of comfy/sd.py. The frame
    ratio / index lambdas are verbatim from that branch: canonical H3 frame counts (17k+5 frames <->
    5k+2 latents) make them exactly equal to LiveVAE's own frame / latent math."""
    vae = comfy.sd.VAE(no_init=True)
    vae.first_stage_model = adapter
    vae.latent_channels = 24
    vae.latent_dim = 3
    vae.output_channels = 3
    # frames 17k+5 <-> latents 5k+2, 16x spatial
    vae.upscale_ratio = (lambda a: max(1, (a - 2) // 5 * 17 + 5), 16, 16)
    vae.upscale_index_formula = (4, 16, 16)
    vae.downscale_ratio = (lambda a: max(1, (a - 5) // 17 * 5 + 2) if a > 1 else 1, 16, 16)
    vae.downscale_index_formula = (4, 16, 16)
    # LiveVAE is BF16-trained (the native H3 branch works in fp16)
    vae.working_dtypes = [torch.bfloat16, torch.float32]
    # the adapter's encode_tiled / decode_tiled are whole-input passthroughs
    vae.handles_tiling = True
    # ...so tile sizes do not bound the decode memory: estimates must see the whole clip (same trick as
    # the native H3 noncausal branch, sd.py:1156)
    vae._tile_bounded_shape = lambda shape, *tiles: tuple(shape)
    # no_init=True skips every attribute assignment of __init__, so the stock defaults must be set
    # explicitly here (sd.py:519-520 returns before the default block at 531-553).
    # decode is finalized to [0, 1] by the adapter, so process_output stays the identity (H3 branch);
    # process_input is the stock image * 2 - 1: the LiveVAE encoder takes [-1, 1]
    vae.process_input = lambda image: image * 2.0 - 1.0
    vae.process_output = lambda image: image
    vae.pad_channel_value = None
    vae.disable_offload = False
    vae.not_video = False
    vae.size = None
    vae.extra_1d_channel = None
    vae.crop_input = True  # pixels are cropped to multiples of 16 before encoding, like every stock VAE
    vae.format_encoded = None
    vae.audio_sample_rate = 44100
    vae.seamless_tiling = (False, False)

    def estimate_encode_memory(shape, dtype):
        # the whole input clip is resident during an encode, plus the streaming activations
        elements = shape[0] * shape[2] * shape[3] * shape[4] * 3
        return int(elements * model_management.dtype_size(dtype) * 2.0 + 400_000_000)

    def estimate_decode_memory(shape, dtype):
        # the decoder buffers every decoded frame until the video is complete
        frames = max(1, vae.upscale_ratio[0](shape[2]))
        elements = shape[0] * frames * (shape[3] * 16) * (shape[4] * 16) * 3
        return int(elements * model_management.dtype_size(dtype) * 1.15 + 300_000_000)

    vae.memory_used_encode = lambda shape, dtype: estimate_encode_memory(shape, dtype)
    vae.memory_used_decode = lambda shape, dtype: estimate_decode_memory(shape, dtype)

    device = model_management.vae_device()
    offload_device = model_management.vae_offload_device()
    vae.device = device
    vae.vae_dtype = model_management.vae_dtype(device, vae.working_dtypes)
    vae.output_device = model_management.intermediate_device()
    vae.patcher = comfy.model_patcher.CoreModelPatcher(
        adapter, load_device=device, offload_device=offload_device, fast_disk=False
    )
    adapter.current_patcher = vae.patcher
    model_management.archive_model_dtypes(adapter)
    vae.model_size()
    return vae
