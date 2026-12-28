<div align="center">

# ComfyUI_LiveVAE

**The [LiveVAE](https://github.com/MeiGen-AI/LiveVAE) streaming video VAE for MiniMax-H3 — a native ComfyUI node, Windows-first, built for speed.**

[![License: Apache-2.0 (code) · MiniMax H3 (weights)](https://img.shields.io/badge/License-Apache--2.0%20%C2%B7%20MiniMax%20H3-blue.svg)](NOTICE)
![Platform: Windows · Linux · NVIDIA](https://img.shields.io/badge/Platform-Windows%20%C2%B7%20Linux%20%C2%B7%20NVIDIA-76b900.svg)
![ComfyUI custom node](https://img.shields.io/badge/ComfyUI-custom--node-ff7f2a.svg)

</div>

> **Side project, not official.** I'm a ComfyUI user, not an engineer, who tinkered with LiveVAE
> until it fit my workflows — unofficial, unendorsed by the LiveVAE / MiniMax / ComfyUI authors,
> best effort, no promises. It also diverges from the original implementation **on purpose** —
> Windows-first port, different defaults, pieces dropped and kernels revived (see *Changes from
> upstream*) — so don't expect the upstream repo's behavior to carry over one-to-one. Bug reports
> welcome.

One node — **Load LiveVAE (H3)** — builds a genuine `comfy.sd.VAE`, so stock `VAEDecode`, `VAEEncode`,
`VAEDecodeTiled` and the H3 conditioning nodes (`MiniMaxH3ImageToVideo` & friends) work unmodified with
it. The stock `VAELoader` cannot detect LiveVAE checkpoints, hence the dedicated loader.

## Speed

LiveVAE decodes 124 frames @ 1344x768 in **2.3 s** (int8) or 5.0 s (bf16) on an RTX 5070 Ti, against ~17 s
for the native H3 VAE — and the output is near-indistinguishable from it (38 dB cross-PSNR; the int8
runtime sits 52 dB above the bf16 one):

| decoder variant        | warm    | peak VRAM | psnr vs bf16 standard  |
|------------------------|---------|-----------|------------------------|
| bf16, standard path    | 15.7 s  | 5306 MiB  | —                      |
| bf16, fused            | 5.0 s   | 6039 MiB  | 61.3 dB (more precise) |
| int8_convrot, standard | 13.0 s  | 7072 MiB  | 52.4 dB                |
| int8_convrot, fused    | 2.3 s   | 7802 MiB  | 52.4 dB                |

The first decode after installing pays a one-time Triton JIT (~6 s), disk-cached afterwards; a new
resolution compiles its torch.compile regions once, cached after.

## Install

1. Clone into your ComfyUI:

   ```bat
   cd ComfyUI\custom_nodes
   git clone https://github.com/BobRandomNumber/ComfyUI_LiveVAE.git
   ```

   (or **Code → Download ZIP** and extract the folder there)
2. Put the BF16 H3 weights of the LiveVAE release **loose** in `ComfyUI\models\vae\`:
   `encoder.safetensors`, `decoder.safetensors`.
3. Recommended — the quantized **int8_convrot** weights (~2x faster decode, the node's default choice),
   published on [Hugging Face](https://huggingface.co/bobrandomnumber/LiveVAE/tree/main/vae):
   `livevae_h3_encoder_int8_convrot.safetensors` / `livevae_h3_decoder_int8_convrot.safetensors`,
   next to the bf16 files (that repo carries the MiniMax H3 LICENSE + NOTICE alongside them). Without
   them, point both dropdowns at the bf16 files (on macOS always do — see *Platform support*).
4. Restart ComfyUI. The node appears in the **LiveVAE** category (right-click → LiveVAE) as
   *Load LiveVAE (H3)*.

Requires a recent ComfyUI: its pinned stack ships `torch` and `comfy_kitchen` (the int8 runtime's
backend). The fused attention kernels need Triton — on Linux PyTorch depends on Triton itself, so
there is nothing to install; on Windows install the separate `triton-windows` package from this
folder's `requirements.txt` (ComfyUI-Manager handles it on install; by hand, portable build:
`python_embeded\python.exe -m pip install -r custom_nodes\ComfyUI_LiveVAE\requirements.txt`).
macOS has no Triton backend — the pack runs without it (see *Platform support*).

## Usage

Drop the node into any H3 workflow in place of `VAELoader`. Encode / decode / conditioning all stay stock.
Frame counts follow the canonical H3 rule: `17k+5` frames <-> `5k+2` latents (e.g. 124 frames <-> 37
latents), 16x spatial compression, 24 latent channels.

- LiveVAE is a **causal streaming** model: it decodes latents in temporal order with a K/V cache. The tiled
  entry points are honest passthroughs (tiling would seam a causal stream); the untiled path is the
  supported one.
- The fused Triton attention kernels (default on CUDA) are the main speed source — see *Changes from
  upstream* below; the pure-PyTorch standard path is the fallback everywhere else.
- The loader skips the wasted random weight init during construction (the strict checkpoint load
  overwrites every Parameter — bit-identical, verified), so the first load is ~1-3 s per ComfyUI session;
  ComfyUI's node cache makes repeat runs instant.

## Platform support

- **Windows / Linux, NVIDIA GPU** — the full experience: fused Triton attention + the CUDA int8
  kernels. Linux needs no extra packages (PyTorch ships Triton); Windows installs `triton-windows`
  via `requirements.txt`. Validated on Windows (RTX 5070 Ti); Linux runs the same code path.
- **macOS** — best effort, untested: no CUDA, so the fused kernels stay off and the standard PyTorch
  path runs on MPS. The int8 export dequantizes its weights on every call off CUDA, so use the
  **BF16** weights on a Mac. If torch.compile misbehaves there, set `"compile_policy": null` in
  `configs/h3.json`.
- **CPU-only machines** — the same standard path: correct, slow (the correctness path, not a speed path).

## Changes from upstream

The vendored `livevae/` package is a fork of upstream, ported for Windows and made faster — every edit is
marked with a `FORK` comment in the code:

- **Windows port**: NATTEN (the window-attention kernels) has no Windows wheels, so both NATTEN kernel
  calls are replaced by pure PyTorch re-implementations with identical semantics.
- **Fused Triton attention**: upstream's fused q/k-norm + RoPE + window/carrier attention kernels
  (disabled behind a "Hopper-only" comment) are portable Triton — revived and enabled by default on
  CUDA, worth 3.1x (bf16) to 5.7x (int8) decode speed.
- **int8_convrot quantized runtime**: ComfyUI-native quantized checkpoints (int8 weights + fp32 scales,
  convrot group 256) run through comfy_kitchen's int8 kernel — ~2.2x decode vs bf16 at 52 dB.
- **Loader fast path**: construction skips the RNG-heavy weight init that the strict load overwrites anyway.
- **Removed**: the optional FP8 path (Transformer Engine has no official Windows support), the standalone
  ffmpeg video I/O helpers (ComfyUI owns video I/O), and the upstream `LiveVAE` convenience wrapper (the
  node drives the encoder / decoder directly).

## License & attribution

- **Code** — Apache-2.0, the same license as upstream: this pack is a **modified work** of
  [MeiGen-AI/LiveVAE](https://github.com/MeiGen-AI/LiveVAE) (copyright the LiveVAE authors); see
  `LICENSE`. Custom node pack by [BobRandomNumber](https://github.com/BobRandomNumber).
- **Weights** — this node runs the LiveVAE H3 encoder / decoder (and int8_convrot derivatives of them),
  which are derivatives of MiniMax-H3 and licensed under the **MiniMax H3 Community License Agreement**
  (Copyright © 2026 MiniMax. All Rights Reserved.) — *not* Apache-2.0. That Agreement limits the
  Applicable Territory to worldwide excluding the European Union, the United Kingdom, the Republic of
  Korea and the United States of America, and imposes use restrictions; see the official
  [LICENSE](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) — the full Agreement
  travels with the weights on
  [Hugging Face](https://huggingface.co/bobrandomnumber/LiveVAE/tree/main/vae). Redistribution
  conditions (NOTICE file + copy of the Agreement) are documented in [`NOTICE`](NOTICE).
