"""ComfyUI_LiveVAE: the LiveVAE streaming video VAE for MiniMax-H3 as a native ComfyUI node.

One node, "Load LiveVAE (H3)", builds a genuine `comfy.sd.VAE`, so stock `VAEDecode` / `VAEEncode` and the
H3 conditioning nodes work unmodified. The vendored `livevae` package is a fork of MeiGen-AI/LiveVAE
(Apache-2.0) ported for Windows and made faster: NATTEN replaced by pure PyTorch, fused Triton attention
and an int8_convrot quantized runtime added (fork edits marked FORK in the code). Weights: the int8_convrot
export by default (`livevae_h3_{encoder,decoder}_int8_convrot.safetensors`), or the BF16
`encoder.safetensors` / `decoder.safetensors` of the LiveVAE release - loose in `models/vae`.
See README.md.
"""
from .nodes import LoadLiveVAEH3

NODE_CLASS_MAPPINGS = {
    "LoadLiveVAEH3": LoadLiveVAEH3,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LoadLiveVAEH3": "Load LiveVAE (H3)",
}
