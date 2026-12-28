"""Loading the LiveVAE model: `load_config` reads a JSON config, `load_model` builds one part of it
("encoder" / "decoder") - weights loaded strictly, moved to the device in the configured dtype, with the
config's inference switches (fused attention, torch.compile regions) applied."""
from __future__ import annotations

import contextlib
import json
import warnings
from pathlib import Path

import torch
from safetensors.torch import load_file

from .causal_window import REGIONS, as_regions
from .model import LiveVAEDecoder, LiveVAEEncoder, apply_switches

REPO_ROOT = Path(__file__).resolve().parents[1]
DTYPES = {"bf16": torch.bfloat16}
CLASSES = {"encoder": LiveVAEEncoder, "decoder": LiveVAEDecoder}
RUNTIME_KEYS = ("ckpt",)  # keys of the encoder / decoder sections that are not constructor arguments


# ----------------------------------------------------------------------------------------------- loading


def load_config(path: str | Path) -> dict:
    """Read a config. A relative path is looked up in the working directory first, then in the repository root."""
    path = Path(path).expanduser()
    if not path.is_absolute() and not path.is_file():
        path = REPO_ROOT / path
    cfg = json.loads(path.read_text())
    if cfg["runtime"]["dtype"] not in DTYPES:
        raise ValueError(f"{path}: runtime.dtype must be one of {tuple(DTYPES)}")
    return cfg


def resolve_checkpoint(ckpt: str | Path) -> Path:
    """Relative checkpoint paths are resolved against the repository root, not the working directory."""
    path = Path(ckpt).expanduser()
    path = path if path.is_absolute() else REPO_ROOT / path
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    return path


def parse_runtime(runtime: dict) -> tuple[frozenset[str], bool]:
    """The `runtime` section of a config -> (regions to compile, whether to compile the whole model on top).

    `compile_policy`: "local" (default) compiles the regions in `compile_regions` (all four when absent),
    "global" adds one top-level `nn.Module.compile`, and null disables torch.compile entirely.
    """
    policy = runtime.get("compile_policy", "local")
    if policy not in ("local", "global", None):
        raise ValueError(f"runtime.compile_policy must be \"local\", \"global\" or null, got {policy!r}")
    if policy is None:
        if "compile_regions" in runtime:
            raise ValueError("runtime.compile_regions has no effect when runtime.compile_policy is null")
        return frozenset(), False
    return as_regions(runtime.get("compile_regions", REGIONS)), policy == "global"


def _noop_reset(self) -> None:
    """Replacement for the RNG-heavy `reset_parameters` of Linear/Conv during construction."""


@contextlib.contextmanager
def _skip_weight_init():
    """FORK: construction-time weight init is pure waste - `load_state_dict(strict=True)` overwrites every
    Parameter from the checkpoint (encoder+decoder construction: 11.2 s -> 0.02 s, bit-identical). Only the
    RNG-heavy standard layers (Linear / Conv1d-3d) are neutralized; strict mode still errors on any
    Parameter missing from the checkpoint."""
    saved = {}
    for cls in (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d):
        saved[cls] = cls.reset_parameters
        cls.reset_parameters = _noop_reset
    try:
        yield
    finally:
        for cls, fn in saved.items():
            cls.reset_parameters = fn


def load_model(cfg: dict | str | Path, part: str, device: str | torch.device = "cuda") -> torch.nn.Module:
    """Build the `part` ("encoder" / "decoder") of a config: construct the class, load the weights strictly, move
    to `device` in the configured dtype, and apply the inference switches of the config."""
    if not isinstance(cfg, dict):
        cfg = load_config(cfg)
    section, runtime = cfg[part], cfg["runtime"]
    arch = {key: value for key, value in section.items() if key not in RUNTIME_KEYS}
    with _skip_weight_init():
        model = CLASSES[part](**cfg["latent"], **cfg["geometry"], **cfg["rope"], **arch, backend=runtime.get("backend", "auto"))
    state_dict = load_file(resolve_checkpoint(section["ckpt"]))
    # FORK #3: a comfy_quant checkpoint (int8_convrot) swaps the quantized Linears over to the int8
    # runtime before the strict load; a plain bf16 checkpoint takes the untouched path below.
    if any(key.endswith(".comfy_quant") for key in state_dict):
        from .quant import apply_quantized_state_dict
        state_dict, n_quant = apply_quantized_state_dict(model, state_dict)
    else:
        n_quant = 0
    model.load_state_dict(state_dict, strict=True)
    model = model.to(device=device, dtype=DTYPES[runtime["dtype"]]).eval().requires_grad_(False)
    model._livevae_quant_modules = n_quant
    compile_regions, compile_model = parse_runtime(runtime)
    apply_switches(
        model,
        fused_attention=bool(runtime.get("fused_attention", False)),
        compile_regions=compile_regions,
        compile_model=compile_model,
    )
    if runtime.get("fused_attention") and not model.runtime_report()["fused_attention"]:
        warnings.warn("fused attention needs a CUDA device with Triton installed; using the standard path here",
                      stacklevel=2)
    return model
