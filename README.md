<div align="center">

# ComfyUI_LiveVAE

**The [LiveVAE](https://github.com/MeiGen-AI/LiveVAE) streaming video VAE for MiniMax-H3 modified for use in ComfyUI, Windows-first, built for speed.**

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

From my basic testing — 124 frames @ 1344x768 on an RTX 5070 Ti, warm decode, the three weight sets
this node runs:

| weight set | files in `models/vae/` | warm |
|---|---|---|
| [native ComfyUI H3 VAE (int8)](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/vae) | `minimax_h3_video_vae_int8_convrot.safetensors` | ~17 s |
| [LiveVAE bf16 (fused)](https://huggingface.co/MeiGen-AI/LiveVAE/tree/main/h3) | `encoder.safetensors` + `decoder.safetensors` | 4.6 s |
| [LiveVAE int8_convrot (fused, ours)](https://huggingface.co/bobrandomnumber/LiveVAE/tree/main/vae) | `livevae_h3_encoder_int8_convrot.safetensors` + `livevae_h3_decoder_int8_convrot.safetensors` | **2.0 s** |

Output is near-indistinguishable from the native VAE (~38 dB cross-PSNR), and the int8 runtime sits
52 dB above the bf16 one.

The production configuration (int8, fused) peaks at **~3.3 GiB** VRAM during that decode (clean
process). CUDA graphs were profiled and shelved: capture is safe and bit-identical, but replay won
only ~5% wall at 720p — the GPU stream, not CPU dispatch, is the critical path. The first decode
after installing pays a one-time Triton JIT (~6 s), disk-cached afterwards; a new resolution
compiles its torch.compile regions once, cached after.

## Install

1. Clone into your ComfyUI:

   ```bat
   cd ComfyUI\custom_nodes
   git clone https://github.com/BobRandomNumber/ComfyUI_LiveVAE.git
   ``` 
2. Download the quantized **int8_convrot** weights (~2x faster decode, the node's default choice),
   published on [Hugging Face](https://huggingface.co/bobrandomnumber/LiveVAE/tree/main/vae):
   `livevae_h3_encoder_int8_convrot.safetensors` / `livevae_h3_decoder_int8_convrot.safetensors`. (on macOS see *Platform support*).   
3. Restart ComfyUI. The node appears in the **LiveVAE** category (right-click → LiveVAE).

Requires a recent ComfyUI: The fused attention kernels need Triton — on Linux PyTorch depends on Triton itself, so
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
- **Video only**: H3 audio is a separate checkpoint (`MiniMaxH3AudioVAE`) that the stock `VAELoader`
  detects on its own — this node replaces only the video slot; wire audio exactly as stock.

## Platform support

- **Windows / Linux, NVIDIA GPU** — the full experience: fused Triton attention + the CUDA int8
  kernels. Linux needs no extra packages (PyTorch ships Triton); Windows installs `triton-windows`
  via `requirements.txt`. Validated on Windows (RTX 5070 Ti); Linux runs the same code path.
- **macOS** — best effort, untested: no CUDA, so the fused kernels stay off and the standard PyTorch
  path runs on MPS. The int8 export dequantizes its weights on every call off CUDA, so use the
  **BF16** weights on a Mac — `encoder.safetensors` / `decoder.safetensors` from the [LiveVAE
  release](https://huggingface.co/MeiGen-AI/LiveVAE) (`h3/` folder). If torch.compile misbehaves
  there, set `"compile_policy": null` in
  `configs/h3.json`.
- **CPU-only machines** — the same standard path: correct, slow (the correctness path, not a speed path).

## Changes from upstream

The vendored `livevae/` package is a fork of upstream, ported for Windows and made faster — every edit is
marked with a `FORK` comment in the code:

- **Windows port**: NATTEN (the window-attention kernels) has no Windows wheels, so both NATTEN kernel
  calls are replaced by pure PyTorch re-implementations with identical semantics.
- **Fused Triton attention**: upstream's fused q/k-norm + RoPE + window/carrier attention kernels
  (disabled behind a "Hopper-only" comment) are portable Triton — revived and enabled by default on
  CUDA. The carrier branch is fused into a single register-attention kernel (one launch per step
  instead of a per-latent loop) and every launch constant comes from an offline sweep — worth 3.3x
  (bf16) to 6.5x (int8) decode speed.
- **int8_convrot quantized runtime**: ComfyUI-native quantized checkpoints (int8 weights + fp32 scales,
  convrot group 256) run through comfy_kitchen's int8 kernel — ~2.3x decode vs bf16 at 52 dB.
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
