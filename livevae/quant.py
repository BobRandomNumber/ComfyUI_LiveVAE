"""FORK #3 (ComfyUI_LiveVAE): ComfyUI-native int8_convrot quantized runtime for the vendored Linears.

The pack's loader accepts checkpoints in ComfyUI's quantized format (ComfyUI's `QUANTIZATION.md`):
per-module `<m>.weight` int8 [N, K] + `<m>.weight_scale` fp32 [N, 1] + `<m>.comfy_quant` U8 JSON
({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}). A checkpoint without
`.comfy_quant` keys loads through the untouched bf16 path - the quantized runtime only activates when
the file itself says so.

Mechanics:

- `apply_quantized_state_dict` consumes the quantized keys of a state dict: it drops the bf16 `weight`
  Parameter of every quantized Linear and registers the int8 weight and the fp32 scale (bit-cast to
  int32) as non-persistent buffers on the module. Buffers ride every `.to(device, dtype)` with the
  model; the int32 bit-cast keeps the scale fp32 because `nn.Module.to(dtype)` only casts floating
  point tensors (the ck kernels require fp32 scales).
- The compute regions of `causal_window` receive the weight slot as a plain `(qweight, qscale_bits)`
  *tuple* for a quantized Linear (and as the weight tensor for a dense one) and call `linear()`, which
  dispatches to the opaque `livevae::int8_gemm_convrot` custom op. The tuple - not a user-defined
  payload object - is deliberate: torch.compile property-guards tensor elements, so one compiled
  specialization is shared across every layer exactly like the dense path, whereas a custom object
  would be guarded per instance and force a recompile per layer. The custom op keeps the comfy_kitchen
  call out of the torch.compile graph: `int8_linear` is a Python registry dispatch that fullgraph=True
  cannot trace, while a registered custom op is traced as an opaque node (and runs eagerly everywhere
  else).
- CUDA runs `ck.int8_linear` (dynamic per-row activation quantization inside the kernel). Any other
  device dequantizes through comfy_kitchen's eager backend and runs a plain `F.linear` - the
  correctness path on CPU, never a speed path.
- Group size is fixed at 256; anything else is rejected at load time.

Bias note: every quantized Linear of LiveVAE carries a bias (all 73 / 74 modules of the exported
files do); `attach_quantized` enforces it, because the custom op takes the bias as a tensor.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F

GROUPSIZE = 256  # the only group size this runtime accepts (see module docstring)

_QWEIGHT_BUF = "_livevae_qweight"  # int8 [N, K] buffer, rides .to()
_QSCALE_BUF = "_livevae_qscale"    # int32 [N, 1] buffer: fp32 scale bit-cast, rides .to(), never dtype-cast
_QSTATE_ATTR = "_livevae_q"        # plain attribute: the QuantState of a quantized module


class QuantState:
    """Marker attached to a quantized Linear (stored under `_livevae_q`); carries its group size.
    The compute regions never receive this object - `weight_payload` reads the module's buffers live
    (so `.to()` movement stays visible) and hands them the plain `(qweight, qscale_bits)` tuple
    instead (see the module docstring)."""

    __slots__ = ("module", "groupsize")

    def __init__(self, module: torch.nn.Module, groupsize: int = GROUPSIZE) -> None:
        self.module = module
        self.groupsize = int(groupsize)


# ------------------------------------------------------------------------------------------------ the custom op


def _register_op():
    """Register `livevae::int8_gemm_convrot` once per process. The pack can be imported more than once
    under different module names in a single process, so a duplicate
    registration falls back to the op that is already in the dispatcher."""
    name = "livevae::int8_gemm_convrot"
    namespace, _, fname = name.partition("::")
    try:  # already registered?
        ns = getattr(torch.ops, namespace, None)
        if ns is not None and hasattr(ns, fname):
            return getattr(ns, fname)
    except Exception:
        pass

    @torch.library.custom_op(name, mutates_args=())
    def _int8_gemm_convrot(x: torch.Tensor, qweight: torch.Tensor, qscale_bits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        scale = qscale_bits.view(torch.float32)
        if qweight.device != x.device:
            qweight = qweight.to(x.device)
            scale = scale.to(x.device)
        if x.device.type == "cuda":
            import comfy_kitchen as ck
            return ck.int8_linear(x, qweight, scale, bias=bias, out_dtype=x.dtype,
                                  convrot=True, convrot_groupsize=GROUPSIZE)
        # CPU / other device: dequantize through ck's eager backend, plain linear (correctness path).
        # (The CUDA route casts the bias to the out dtype inside ck itself; the eager fallback does
        # it here so any bias dtype works - addmm requires input / weight / bias to agree.)
        from comfy_kitchen.tensor import TensorWiseINT8Layout
        params = TensorWiseINT8Layout.Params(scale=scale, orig_dtype=torch.float32,
                                             orig_shape=tuple(qweight.shape), convrot=True,
                                             convrot_groupsize=GROUPSIZE)
        w_deq = TensorWiseINT8Layout.dequantize(qweight, params).to(x.dtype)
        return F.linear(x, w_deq, bias.to(x.dtype) if bias is not None else None)

    @_int8_gemm_convrot.register_fake
    def _fake(x: torch.Tensor, qweight: torch.Tensor, qscale_bits: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return torch.empty((*x.shape[:-1], qweight.shape[0]), dtype=x.dtype, device=x.device)

    return _int8_gemm_convrot


_int8_gemm_convrot = _register_op()


def linear(x: torch.Tensor, w, b: torch.Tensor | None = None) -> torch.Tensor:
    """The single GEMM entry point of the compute regions (FORK #3): `w` is either a weight tensor
    (dense - bit-identical to `F.linear(x, w, b)`) or a `(qweight, qscale_bits)` tuple (int8 convrot
    GEMM through the custom op; see the module docstring for why the tuple)."""
    if isinstance(w, tuple):
        return _int8_gemm_convrot(x, w[0], w[1], b)
    return F.linear(x, w, b)


# ------------------------------------------------------------------------------------------------ attaching


def attach_quantized(module: torch.nn.Module, qweight: torch.Tensor, scale: torch.Tensor,
                     groupsize: int = GROUPSIZE) -> QuantState:
    """Turn `module` (an nn.Linear) into a quantized one: drop its weight Parameter, register the int8
    weight and the fp32 scale (as an int32 bit-cast) as non-persistent buffers, attach the QuantState."""
    if groupsize != GROUPSIZE:
        raise ValueError(f"the quantized runtime supports convrot group size {GROUPSIZE} only, got {groupsize}")
    if qweight.dim() != 2:
        raise ValueError(f"quantized weights must be 2-D [N, K], got {tuple(qweight.shape)}")
    if qweight.shape[1] % groupsize:
        raise ValueError(f"rotation group {groupsize} must divide K={qweight.shape[1]}")
    if module.bias is None:
        raise ValueError("quantized LiveVAE linears must carry a bias (the custom op takes it as a tensor)")
    if qweight.dtype not in (torch.int8, torch.uint8):
        raise ValueError(f"quantized weight dtype must be int8/uint8, got {qweight}")
    if scale.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError(f"weight scale dtype must be float, got {scale}")
    qweight = qweight.to(torch.int8).contiguous()
    scale = scale.to(torch.float32).contiguous().view(torch.int32)
    if scale.shape != (qweight.shape[0], 1):
        raise ValueError(f"weight scale must be [N, 1] = [{qweight.shape[0]}, 1], got {tuple(scale.shape)}")
    del module._parameters["weight"]
    module.register_buffer(_QWEIGHT_BUF, qweight, persistent=False)
    module.register_buffer(_QSCALE_BUF, scale, persistent=False)
    state = QuantState(module, groupsize)
    object.__setattr__(module, _QSTATE_ATTR, state)
    return state


def weight_payload(module: torch.nn.Module):
    """The weight-slot payload for the compute regions: the `(qweight, qscale_bits)` tuple of a quantized
    module - read live from its buffers, so `.to()` movement is always visible - otherwise its weight
    Parameter (the dense path is bit-identical to reading `module.weight` as before)."""
    if getattr(module, _QSTATE_ATTR, None) is None:
        return module.weight
    return (module._buffers[_QWEIGHT_BUF], module._buffers[_QSCALE_BUF])


def is_quantized(module: torch.nn.Module) -> bool:
    return getattr(module, _QSTATE_ATTR, None) is not None


# ------------------------------------------------------------------------------------------------ checkpoint loading


def apply_quantized_state_dict(model: torch.nn.Module, state_dict: dict) -> tuple[dict, int]:
    """Consume the `.comfy_quant` entries of a quantized checkpoint (FORK #3), called by `load_model`
    before `load_state_dict`.

    For every quantized module: validate the config, drop its bf16 weight Parameter and attach the
    int8 weight + scale buffers. The consumed keys (`weight`, `weight_scale`, `comfy_quant` of that
    module) are popped from `state_dict`, so the remaining dense keys still load with strict=True.

    Returns `(state_dict, n_quantized_modules)`; `state_dict` is returned unchanged (and the count 0)
    when the checkpoint carries no quantization metadata."""
    conf_keys = sorted(k for k in state_dict if k.endswith(".comfy_quant"))
    if not conf_keys:
        return state_dict, 0
    try:
        import comfy_kitchen  # noqa: F401  (fail fast with a clear message when the pinned dep is missing)
    except ImportError as exc:
        raise RuntimeError(
            "this checkpoint is quantized (comfy_quant) and needs comfy_kitchen, which is not installed"
        ) from exc

    n = 0
    for conf_key in conf_keys:
        module_path = conf_key[: -len(".comfy_quant")]
        conf_bytes = state_dict.pop(conf_key)
        try:
            conf = json.loads(conf_bytes.numpy().tobytes())
        except Exception as exc:
            raise ValueError(f"{module_path}: unreadable comfy_quant config: {exc}") from exc
        fmt = conf.get("format")
        if fmt != "int8_tensorwise":
            raise ValueError(f"{module_path}: unsupported quantization format {fmt!r} "
                             "(the LiveVAE runtime implements int8_tensorwise + convrot only)")
        if not conf.get("convrot", False):
            raise ValueError(f"{module_path}: convrot must be true (the scales are per-row of a rotated weight)")
        groupsize = int(conf.get("convrot_groupsize", GROUPSIZE))
        if groupsize != GROUPSIZE:
            raise ValueError(f"{module_path}: convrot_groupsize {groupsize} != {GROUPSIZE} "
                             "(the runtime's custom op is fixed at 256)")

        try:
            module = model.get_submodule(module_path)
        except AttributeError as exc:
            raise KeyError(f"{module_path}: comfy_quant entry without a matching module") from exc
        if not isinstance(module, torch.nn.Linear):
            raise TypeError(f"{module_path}: quantized entry is not an nn.Linear ({type(module).__name__})")

        w_key, s_key = f"{module_path}.weight", f"{module_path}.weight_scale"
        if w_key not in state_dict or s_key not in state_dict:
            raise KeyError(f"{module_path}: comfy_quant without weight / weight_scale "
                           f"(missing: {[k for k in (w_key, s_key) if k not in state_dict]})")
        qweight, scale = state_dict.pop(w_key), state_dict.pop(s_key)
        if qweight.shape[1] != module.in_features:
            raise ValueError(f"{module_path}: weight K={qweight.shape[1]} != module in_features={module.in_features}")
        if qweight.shape[0] != module.out_features:
            raise ValueError(f"{module_path}: weight N={qweight.shape[0]} != module out_features={module.out_features}")
        attach_quantized(module, qweight, scale, groupsize)
        n += 1

    leftover = [k for k in state_dict if k.endswith(".comfy_quant") or k.endswith(".weight_scale")]
    if leftover:
        raise ValueError(f"unconsumed quantization keys left in the state dict: {leftover[:5]}")
    return state_dict, n
