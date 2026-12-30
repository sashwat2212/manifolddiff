"""Hugging Face, PEFT LoRA, and bitsandbytes NF4 model loading and diff adapters."""

from __future__ import annotations

import gc
import hashlib
import importlib
import inspect
import json
import logging
import math
import re
import warnings
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final, Literal, Self, cast

import numpy as np
import torch
from torch import nn

from manifolddiff.api import (
    BaselineMode,
    DiffConfig,
    EngineMode,
    ExtractedGeometry,
    compare_extracted_geometries,
    extract_model_geometry,
    load_extracted_geometry,
    restore_tensor_dtype,
    save_extracted_geometry,
)
from manifolddiff.calibration_prompts import DEFAULT_CALIBRATION_PROMPTS, load_prompts_file
from manifolddiff.io.safe_loader import (
    SafeLoadPolicy,
    UnsafeCheckpointError,
    hf_load_kwargs,
    validate_checkpoint_path,
)
from manifolddiff.io.safe_loader import (
    validate_gguf_filename as _validate_gguf_filename,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable, Sequence

    from numpy.typing import NDArray
    from torch.utils.hooks import RemovableHandle

    from manifolddiff.io.schema import DiffReport

_from_numpy = cast(
    "Callable[[NDArray[np.generic]], torch.Tensor]",
    getattr(torch, "from_numpy"),  # noqa: B009
)
_savez = cast("Callable[..., None]", getattr(np, "savez"))  # noqa: B009

logger = logging.getLogger(__name__)

DTypeName = Literal["auto", "bfloat16", "float16", "float32"]
ConcreteDTypeName = Literal["bfloat16", "float16", "float32"]
QuantizeMode = Literal["none", "nf4", "auto-prequant"]
TaskMode = Literal["auto", "causal-lm", "vision"]
AdapterEngineMode = Literal["auto", "continuous", "statistical"]
Modality = Literal["causal-lm", "vision"]

_INSTALL_HINT: Final[str] = "uv sync --extra hf --extra quant"
_QUANT_EXT_INSTALL_HINT: Final[str] = "uv sync --extra hf --extra quant-ext"
_GPTQ_INSTALL_HINT: Final[str] = (
    "Install with: uv pip install gptqmodel --no-build-isolation "
    "(and uv sync --extra hf --extra quant-ext)."
)
_DEFAULT_IMAGE_SIZE: Final[int] = 224
_DEFAULT_NUM_CHANNELS: Final[int] = 3
_DTYPE_MAP: Final[dict[ConcreteDTypeName, torch.dtype]] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}
_VALID_DTYPES: Final[frozenset[str]] = frozenset({"auto", "bfloat16", "float16", "float32"})
_VALID_QUANTIZE_MODES: Final[frozenset[str]] = frozenset({"none", "nf4", "auto-prequant"})
_QUANTIZED_MODULE_MARKERS: Final[tuple[str, ...]] = (
    "4bit",
    "8bit",
    "quantlinear",
    "wqlinear",
    "exllama",
    "marlin",
    "awq",
    "gptq",
    "fp8",
    "float8",
    "compressedlinear",
    "ggml",
)
_CANONICAL_BLOCK_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"^(?:.+\.)?model\.layers\.(\d+)$"),
    re.compile(r"^(?:.+\.)?transformer\.h\.(\d+)$"),
    re.compile(r"^(?:.+\.)?encoder\.layer\.(\d+)$"),
    re.compile(r"^(?:.+\.)?stages\.(\d+)$"),
    re.compile(r"^(?:.+\.)?blocks\.(\d+)$"),
)
_SLUG_SAFE_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class HFModelSpec:
    """Immutable specification for loading a Hugging Face, LoRA, prequantized, or GGUF model."""

    repo_or_path: str
    revision: str = "main"
    lora_adapter: str | None = None
    quantize_nf4: bool = False
    quantize_mode: QuantizeMode = "none"
    gguf_file: str | None = None
    dtype: DTypeName = "bfloat16"
    device_map: str | None = None
    policy: SafeLoadPolicy = field(default_factory=SafeLoadPolicy)

    def __post_init__(self) -> None:
        """Validate identifiers, dtype, quantization flags, and GGUF path safety."""
        if not self.repo_or_path.strip():
            msg = "repo_or_path must be a non-empty Hugging Face repo ID or local path."
            raise ValueError(msg)
        if not self.revision.strip():
            msg = "revision must be a non-empty Git ref or commit SHA."
            raise ValueError(msg)
        if self.lora_adapter is not None and not self.lora_adapter.strip():
            msg = "lora_adapter, when provided, must be a non-empty repo ID or local path."
            raise ValueError(msg)
        if self.dtype not in _VALID_DTYPES:
            msg = (
                f"Unsupported dtype {self.dtype!r}; "
                "choose 'auto', 'bfloat16', 'float16', or 'float32'."
            )
            raise ValueError(msg)
        if self.quantize_mode not in _VALID_QUANTIZE_MODES:
            msg = (
                f"Unsupported quantize_mode {self.quantize_mode!r}; "
                "choose 'none', 'nf4', or 'auto-prequant'."
            )
            raise ValueError(msg)
        if self.device_map is not None and not self.device_map.strip():
            msg = "device_map, when provided, must be a non-empty device map string."
            raise ValueError(msg)
        if self.quantize_nf4 and self.quantize_mode == "auto-prequant":
            msg = "Cannot combine quantize_nf4=True with quantize_mode='auto-prequant'."
            raise ValueError(msg)
        if self.gguf_file is not None:
            normalized = _validate_gguf_filename(self.gguf_file)
            object.__setattr__(self, "gguf_file", normalized)
            if self.quantize_nf4 or self.quantize_mode == "nf4":
                msg = (
                    "Cannot combine gguf_file with bitsandbytes NF4 quantization "
                    "(quantize_nf4 / quantize_mode='nf4')."
                )
                raise ValueError(msg)


def _effective_quantize_mode(spec: HFModelSpec) -> QuantizeMode:
    if spec.quantize_nf4 or spec.quantize_mode == "nf4":
        return "nf4"
    return spec.quantize_mode


def _even_subsample(items: Sequence[str], max_items: int) -> list[str]:
    """Deterministically subsample an ordered sequence to at most ``max_items`` entries."""
    if max_items < 1:
        msg = f"max_layers must be >= 1, got {max_items}."
        raise ValueError(msg)
    count = len(items)
    if count <= max_items:
        return list(items)
    if max_items == 1:
        return [items[-1]]

    selected: list[str] = []
    seen: set[int] = set()
    for step in range(max_items):
        idx = round(step * (count - 1) / (max_items - 1))
        if idx not in seen:
            seen.add(idx)
            selected.append(items[idx])
    return selected


def discover_layers(model: nn.Module, *, max_layers: int = 12) -> list[str]:
    """Auto-discover canonical transformer or vision block layers from ``model``.

    Searches canonical Hugging Face block hierarchies in priority order
    (``model.layers.*``, ``transformer.h.*``, ``encoder.layer.*``, ``stages.*``,
    ``blocks.*``), evenly subsampling up to ``max_layers`` when deeper. Falls back
    to non-empty named ``nn.Linear`` / ``nn.Conv2d`` modules if no canonical blocks exist.
    """
    if max_layers < 1:
        msg = f"max_layers must be >= 1, got {max_layers}."
        raise ValueError(msg)

    named_modules = list(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))

    for pattern in _CANONICAL_BLOCK_PATTERNS:
        matches: list[tuple[int, int, str]] = []
        for name, _mod in named_modules:
            if not name:
                continue
            hit = pattern.match(name)
            if hit is not None:
                depth = name.count(".")
                matches.append((depth, int(hit.group(1)), name))
        if matches:
            min_depth = min(depth for depth, _, _ in matches)
            shallowest = sorted(
                ((idx, name) for depth, idx, name in matches if depth == min_depth),
                key=lambda item: item[0],
            )
            return _even_subsample([name for _, name in shallowest], max_layers)

    fallback_all = [
        name for name, mod in named_modules if name and isinstance(mod, (nn.Linear, nn.Conv2d))
    ]
    non_head = [
        name for name in fallback_all if name != "lm_head" and not name.endswith(".lm_head")
    ]
    chosen = non_head or fallback_all
    if not chosen:
        msg = (
            "Could not discover any canonical block, nn.Linear, or nn.Conv2d layers in model. "
            "Pass explicit layer_names instead."
        )
        raise ValueError(msg)
    return _even_subsample(chosen, max_layers)


def _extract_2d_weight(obj: object) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor) and obj.ndim == 2:  # noqa: PLR2004
        return obj.detach()
    weight = getattr(obj, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.ndim == 2:  # noqa: PLR2004
        return weight.detach()
    return None


def _extract_1d_bias(obj: object) -> torch.Tensor | None:
    bias = getattr(obj, "bias", None)
    if isinstance(bias, torch.Tensor) and bias.ndim == 1:
        return bias.detach()
    return None


def extract_lm_head_bias(model: nn.Module) -> torch.Tensor | None:
    """Extract the optional ``(V,)`` unembedding bias vector without mutating model weights."""
    candidates: list[object] = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        inner = getattr(base_model, "model", None)
        if inner is not None:
            candidates.append(inner)

    for candidate in candidates:
        getter = getattr(candidate, "get_output_embeddings", None)
        if callable(getter):
            emb = getter()
            bias = _extract_1d_bias(emb)
            if bias is not None:
                return bias
        lm_head = getattr(candidate, "lm_head", None)
        bias = _extract_1d_bias(lm_head)
        if bias is not None:
            return bias
    return None


def extract_lm_head_weight(model: nn.Module) -> torch.Tensor | None:
    """Extract the floating-point ``(V, d_model)`` unembedding matrix without mutating weights."""
    candidates: list[object] = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        inner = getattr(base_model, "model", None)
        if inner is not None:
            candidates.append(inner)

    for candidate in candidates:
        getter = getattr(candidate, "get_output_embeddings", None)
        if callable(getter):
            emb = getter()
            weight = _extract_2d_weight(emb)
            if weight is not None:
                if not weight.is_floating_point():
                    msg = (
                        f"Extracted lm_head weight has non-floating-point dtype {weight.dtype}; "
                        "quantized or packed lm_head layers require floating-point weights."
                    )
                    raise TypeError(msg)
                return weight
        lm_head = getattr(candidate, "lm_head", None)
        weight = _extract_2d_weight(lm_head)
        if weight is not None:
            if not weight.is_floating_point():
                msg = (
                    f"Extracted lm_head weight has non-floating-point dtype {weight.dtype}; "
                    "quantized or packed lm_head layers require floating-point weights."
                )
                raise TypeError(msg)
            return weight
    return None


def _resolve_device(device: str) -> str:
    cleaned = device.strip()
    if not cleaned:
        msg = "device must be a non-empty PyTorch device string or 'auto'."
        raise ValueError(msg)
    if cleaned != "auto":
        return cleaned
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _validate_hf_policy(spec: HFModelSpec) -> dict[str, bool]:
    policy = spec.policy
    if not policy.use_safetensors and not policy.allow_unsafe_pickle:
        msg = (
            "Refusing use_safetensors=False without allow_unsafe_pickle=True for Hugging Face "
            "model loading (CWE-502 pickle protection)."
        )
        raise UnsafeCheckpointError(msg)

    local_path = Path(spec.repo_or_path)
    if spec.gguf_file is not None:
        normalized_gguf = _validate_gguf_filename(spec.gguf_file)
        if local_path.is_dir():
            base_dir = local_path.resolve(strict=False)
            candidate_gguf = (local_path / normalized_gguf).resolve(strict=False)
            if not candidate_gguf.is_relative_to(base_dir):
                msg = (
                    f"Blocked GGUF file {spec.gguf_file!r} escaping directory {base_dir} "
                    "(symlink / path traversal protection)."
                )
                raise UnsafeCheckpointError(msg)

    if local_path.is_file():
        validate_checkpoint_path(local_path, policy)

    if spec.lora_adapter is not None:
        adapter_path = Path(spec.lora_adapter)
        if adapter_path.is_file():
            validate_checkpoint_path(adapter_path, policy)
        elif (
            adapter_path.is_dir()
            and policy.use_safetensors
            and not policy.allow_unsafe_pickle
            and (adapter_path / "adapter_model.bin").is_file()
            and not (adapter_path / "adapter_model.safetensors").is_file()
        ):
            msg = (
                f"Blocked legacy pickle LoRA adapter in {adapter_path} under default "
                "SafeLoadPolicy (CWE-502). Provide adapter_model.safetensors or pass "
                "--allow-unsafe-pickle."
            )
            raise UnsafeCheckpointError(msg)

    return hf_load_kwargs(policy)


def _import_optional(
    module_name: str,
    purpose: str,
    *,
    install_hint: str = _INSTALL_HINT,
) -> object:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        msg = (
            f"{purpose} requires optional dependency {module_name!r}. Install with: {install_hint}"
        )
        raise ImportError(msg) from exc


def _require_attr(obj: object, attr: str) -> object:
    value: object = getattr(obj, attr, None)
    if value is None:
        msg = f"Expected attribute {attr!r} on {type(obj).__name__}."
        raise AttributeError(msg)
    return value


def _load_hf_config(transformers_mod: object, spec: HFModelSpec) -> object:
    auto_config = _require_attr(transformers_mod, "AutoConfig")
    from_pretrained_cfg = cast(
        "Callable[..., object]",
        _require_attr(auto_config, "from_pretrained"),
    )
    cfg_kwargs: dict[str, object] = {
        "revision": spec.revision,
        "trust_remote_code": spec.policy.trust_remote_code,
    }
    if spec.gguf_file is not None:
        cfg_kwargs["gguf_file"] = spec.gguf_file
    return from_pretrained_cfg(spec.repo_or_path, **cfg_kwargs)


def _get_quant_field(quant_cfg: object, key: str) -> object:
    if isinstance(quant_cfg, Mapping):
        return cast("Mapping[str, object]", quant_cfg).get(key)
    return getattr(quant_cfg, key, None)


def _detect_quant_method(cfg: object) -> str | None:
    quant_cfg = getattr(cfg, "quantization_config", None)
    if quant_cfg is None:
        return None
    raw_method = _get_quant_field(quant_cfg, "quant_method")
    if isinstance(raw_method, str) and raw_method.strip():
        return raw_method.strip().lower()
    cls_name = type(quant_cfg).__name__.lower()
    if "compressedtensors" in cls_name:
        return "compressed-tensors"
    if "gptq" in cls_name:
        return "gptq"
    if "awq" in cls_name:
        return "awq"
    return None


def _is_compressed_tensors_fp8(quant_cfg: object) -> bool:
    fmt = _get_quant_field(quant_cfg, "format")
    if isinstance(fmt, str) and ("float" in fmt.lower() or "fp8" in fmt.lower()):
        return True
    for key in ("quant_algo", "scheme"):
        val = _get_quant_field(quant_cfg, key)
        if isinstance(val, str) and "fp8" in val.lower():
            return True
    config_groups = _get_quant_field(quant_cfg, "config_groups")
    if isinstance(config_groups, Mapping):
        for group in cast("Mapping[object, object]", config_groups).values():
            for section in ("weights", "input_activations", "output_activations"):
                sec = _get_quant_field(group, section)
                if sec is None:
                    continue
                sec_type = _get_quant_field(sec, "type")
                sec_bits = _get_quant_field(sec, "num_bits")
                if isinstance(sec_type, str) and sec_type.lower() == "float" and sec_bits == 8:  # noqa: PLR2004
                    return True
    return False


def _is_compressed_tensors_weight_only(quant_cfg: object) -> bool:
    if _is_compressed_tensors_fp8(quant_cfg):
        return False
    config_groups = _get_quant_field(quant_cfg, "config_groups")
    if isinstance(config_groups, Mapping) and config_groups:
        has_weights = False
        has_activations = False
        for group in cast("Mapping[object, object]", config_groups).values():
            if _get_quant_field(group, "weights") is not None:
                has_weights = True
            if (
                _get_quant_field(group, "input_activations") is not None
                or _get_quant_field(group, "output_activations") is not None
            ):
                has_activations = True
        return has_weights and not has_activations
    fmt = _get_quant_field(quant_cfg, "format")
    if isinstance(fmt, str) and fmt.lower() in {"pack-quantized", "marlin-24"}:
        return True
    scheme = _get_quant_field(quant_cfg, "scheme")
    return isinstance(scheme, str) and scheme.lower() in {"w4a16", "w8a16"}


def _cuda_capability(resolved_device: str) -> tuple[int, int] | None:
    if not resolved_device.startswith("cuda") or not torch.cuda.is_available():
        return None
    dev = torch.device(resolved_device)
    return torch.cuda.get_device_capability(dev.index)


@dataclass(slots=True)
class _QuantLoadPlan:
    skip_to_device: bool
    dequantized: bool
    quant_note: str | None
    quant_method: str | None
    is_gptq_or_awq: bool


def _configure_compressed_tensors(  # noqa: PLR0913
    transformers_mod: object,
    spec: HFModelSpec,
    quant_cfg: object,
    from_pretrained_kwargs: dict[str, object],
    *,
    resolved_device: str,
    dequantize_weight_only: bool,
) -> _QuantLoadPlan:
    _import_optional(
        "compressed_tensors",
        "Loading compressed-tensors models",
        install_hint=_QUANT_EXT_INSTALL_HINT,
    )
    is_fp8 = _is_compressed_tensors_fp8(quant_cfg)
    is_weight_only = _is_compressed_tensors_weight_only(quant_cfg)
    cap = _cuda_capability(resolved_device)
    quant_note: str | None = None
    dequantized = False

    if is_fp8 and cap is not None and cap < (8, 9):
        dequantized = True
        quant_note = (
            f"compressed-tensors FP8 dequantized on CUDA {cap[0]}.{cap[1]} "
            "(< 8.9 Ampere/older lacks native FP8 Tensor Cores)"
        )
        warnings.warn(quant_note, UserWarning, stacklevel=3)
        logger.warning(
            quant_note,
            extra={"event": "hf.quant.dequantize", "repo": spec.repo_or_path},
        )
    elif dequantize_weight_only and is_weight_only:
        dequantized = True
        quant_note = (
            "compressed-tensors weight-only checkpoint dequantized "
            "(dequantize_weight_only=True; enables exact_dual_jvp)"
        )
        logger.info(
            quant_note,
            extra={"event": "hf.quant.dequantize", "repo": spec.repo_or_path},
        )

    if dequantized:
        ct_cls = cast(
            "Callable[..., object]",
            _require_attr(transformers_mod, "CompressedTensorsConfig"),
        )
        from_pretrained_kwargs["quantization_config"] = ct_cls(dequantize=True)

    if spec.device_map is not None:
        from_pretrained_kwargs["device_map"] = spec.device_map
    elif resolved_device.startswith("cuda"):
        from_pretrained_kwargs["device_map"] = "auto"

    skip_to_device = (not dequantized) or ("device_map" in from_pretrained_kwargs)
    return _QuantLoadPlan(
        skip_to_device=skip_to_device,
        dequantized=dequantized,
        quant_note=quant_note,
        quant_method="compressed-tensors",
        is_gptq_or_awq=False,
    )


def _set_default_device_map(
    spec: HFModelSpec,
    from_pretrained_kwargs: dict[str, object],
    resolved_device: str,
) -> None:
    if spec.device_map is not None:
        from_pretrained_kwargs["device_map"] = spec.device_map
    elif resolved_device.startswith("cuda"):
        from_pretrained_kwargs["device_map"] = "auto"


def _configure_nf4(
    transformers_mod: object,
    spec: HFModelSpec,
    quant_method: str | None,
    from_pretrained_kwargs: dict[str, object],
    *,
    resolved_device: str,
) -> _QuantLoadPlan:
    if quant_method in {"compressed-tensors", "gptq", "awq", "fp8"}:
        msg = (
            f"Cannot apply bitsandbytes NF4 on top of prequantized "
            f"{quant_method!r} checkpoint {spec.repo_or_path!r}."
        )
        raise ValueError(msg)
    _import_optional("bitsandbytes", "NF4 quantization")
    bnb_cls = cast(
        "Callable[..., object]",
        _require_attr(transformers_mod, "BitsAndBytesConfig"),
    )
    compute_dtype = torch.bfloat16 if spec.dtype == "auto" else _DTYPE_MAP[spec.dtype]
    from_pretrained_kwargs["quantization_config"] = bnb_cls(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=compute_dtype,
    )
    _set_default_device_map(spec, from_pretrained_kwargs, resolved_device)
    return _QuantLoadPlan(
        skip_to_device=True,
        dequantized=False,
        quant_note=None,
        quant_method="nf4",
        is_gptq_or_awq=False,
    )


def _configure_quant_load(  # noqa: PLR0913
    transformers_mod: object,
    spec: HFModelSpec,
    cfg: object,
    from_pretrained_kwargs: dict[str, object],
    *,
    resolved_device: str,
    load_kwargs: dict[str, bool],
    dequantize_weight_only: bool,
) -> _QuantLoadPlan:
    torch_dtype: torch.dtype | Literal["auto"] = (
        "auto" if spec.dtype == "auto" else _DTYPE_MAP[spec.dtype]
    )
    from_pretrained_kwargs["torch_dtype"] = torch_dtype

    if spec.gguf_file is not None:
        _import_optional("gguf", "Loading GGUF checkpoints", install_hint=_QUANT_EXT_INSTALL_HINT)
        from_pretrained_kwargs["gguf_file"] = spec.gguf_file
        if spec.dtype == "auto":
            from_pretrained_kwargs["torch_dtype"] = torch.bfloat16
        if spec.device_map is not None:
            from_pretrained_kwargs["device_map"] = spec.device_map
        return _QuantLoadPlan(
            skip_to_device="device_map" in from_pretrained_kwargs,
            dequantized=False,
            quant_note=None,
            quant_method="gguf",
            is_gptq_or_awq=False,
        )

    from_pretrained_kwargs["use_safetensors"] = load_kwargs["use_safetensors"]
    quant_method = _detect_quant_method(cfg)

    if _effective_quantize_mode(spec) == "nf4":
        return _configure_nf4(
            transformers_mod,
            spec,
            quant_method,
            from_pretrained_kwargs,
            resolved_device=resolved_device,
        )

    if quant_method == "compressed-tensors":
        return _configure_compressed_tensors(
            transformers_mod,
            spec,
            getattr(cfg, "quantization_config", None),
            from_pretrained_kwargs,
            resolved_device=resolved_device,
            dequantize_weight_only=dequantize_weight_only,
        )

    if quant_method in {"gptq", "awq"}:
        from_pretrained_kwargs["torch_dtype"] = "auto"
        from_pretrained_kwargs["device_map"] = (
            spec.device_map if spec.device_map is not None else "auto"
        )
        return _QuantLoadPlan(
            skip_to_device=True,
            dequantized=False,
            quant_note=None,
            quant_method=quant_method,
            is_gptq_or_awq=True,
        )

    if quant_method is not None:
        _set_default_device_map(spec, from_pretrained_kwargs, resolved_device)
        return _QuantLoadPlan(
            skip_to_device=True,
            dequantized=False,
            quant_note=None,
            quant_method=quant_method,
            is_gptq_or_awq=False,
        )

    if spec.device_map is not None:
        from_pretrained_kwargs["device_map"] = spec.device_map
    return _QuantLoadPlan(
        skip_to_device="device_map" in from_pretrained_kwargs,
        dequantized=False,
        quant_note=None,
        quant_method=None,
        is_gptq_or_awq=False,
    )


def _resolve_hf_model_class(
    transformers_mod: object,
    spec: HFModelSpec,
    task: TaskMode,
    *,
    cfg: object | None = None,
) -> object:
    if task == "causal-lm":
        return _require_attr(transformers_mod, "AutoModelForCausalLM")
    if task == "vision":
        return _require_attr(transformers_mod, "AutoModel")

    resolved_cfg = _load_hf_config(transformers_mod, spec) if cfg is None else cfg
    architectures = getattr(resolved_cfg, "architectures", None) or ()
    is_causal = any(
        isinstance(arch, str) and (arch.endswith(("ForCausalLM", "LMHeadModel")))
        for arch in architectures
    )
    if not is_causal and getattr(resolved_cfg, "vocab_size", None) is not None:
        is_causal = getattr(resolved_cfg, "image_size", None) is None
    attr_name = "AutoModelForCausalLM" if is_causal else "AutoModel"
    return _require_attr(transformers_mod, attr_name)


def load_hf_model(
    spec: HFModelSpec,
    *,
    task: TaskMode = "auto",
    device: str = "auto",
    dequantize_weight_only: bool = True,
) -> nn.Module:
    """Load a Hugging Face, PEFT LoRA, NF4, AWQ, GPTQ, FP8, or GGUF model safely.

    Strictly enforces :func:`manifolddiff.io.safe_loader.hf_load_kwargs` (CWE-502 protection)
    and ``PurePosixPath`` GGUF filename validation while lazily importing optional dependencies
    so the core package remains 100% CPU/macOS portable.
    """
    load_kwargs = _validate_hf_policy(spec)
    resolved_device = _resolve_device(device)
    transformers_mod = _import_optional("transformers", "Loading Hugging Face models")
    cfg = _load_hf_config(transformers_mod, spec)

    from_pretrained_kwargs: dict[str, object] = {
        "revision": spec.revision,
        "trust_remote_code": load_kwargs["trust_remote_code"],
    }
    plan = _configure_quant_load(
        transformers_mod,
        spec,
        cfg,
        from_pretrained_kwargs,
        resolved_device=resolved_device,
        load_kwargs=load_kwargs,
        dequantize_weight_only=dequantize_weight_only,
    )

    model_cls = _resolve_hf_model_class(transformers_mod, spec, task, cfg=cfg)
    from_pretrained = cast("Callable[..., nn.Module]", _require_attr(model_cls, "from_pretrained"))
    try:
        model = from_pretrained(spec.repo_or_path, **from_pretrained_kwargs)
    except (ImportError, ValueError) as exc:
        err_lower = str(exc).lower()
        if plan.is_gptq_or_awq and (
            isinstance(exc, ImportError)
            or any(tok in err_lower for tok in ("gptq", "awq", "marlin", "exllama"))
        ):
            label = (plan.quant_method or "GPTQ/AWQ").upper()
            msg = f"Loading {label} model {spec.repo_or_path!r} failed: {exc}. {_GPTQ_INSTALL_HINT}"
            raise ImportError(msg) from exc
        raise

    if not plan.skip_to_device:
        model = model.to(resolved_device)

    if spec.lora_adapter is not None:
        peft_mod = _import_optional("peft", "Loading PEFT LoRA adapters")
        peft_cls = _require_attr(peft_mod, "PeftModel")
        peft_loader = cast("Callable[..., nn.Module]", _require_attr(peft_cls, "from_pretrained"))
        model = peft_loader(
            model,
            spec.lora_adapter,
            is_trainable=False,
            use_safetensors=load_kwargs["use_safetensors"],
            trust_remote_code=load_kwargs["trust_remote_code"],
        )

    if plan.dequantized:
        setattr(model, "_manifolddiff_dequantized", True)  # noqa: B010
        if plan.quant_note is not None:
            setattr(model, "_manifolddiff_quant_note", plan.quant_note)  # noqa: B010

    model.eval()
    return model


class _TapModule(nn.Module):
    """Identity tap module registered under a canonical layer name for hook capture."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class _NamespaceModule(nn.Module):
    """Lightweight container used to mirror dotted canonical layer names without mutating models."""


def _extract_tensor_output(output: object, layer_name: str) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple):
        items = cast("tuple[object, ...]", output)
        if items and isinstance(items[0], torch.Tensor):
            return items[0]
        msg = f"Layer {layer_name!r} produced tuple without a leading Tensor output."
        raise TypeError(msg)
    last_hidden: object = getattr(output, "last_hidden_state", None)
    if isinstance(last_hidden, torch.Tensor):
        return last_hidden
    msg = (
        f"Layer {layer_name!r} produced unsupported output type {type(output).__name__}; "
        "expected Tensor, tuple[Tensor, ...], or ModelOutput with last_hidden_state."
    )
    raise TypeError(msg)


def _forward_signature_flags(model: nn.Module) -> tuple[bool, bool, bool]:
    target: nn.Module = model
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        try:
            base_candidate = get_base()
        except Exception:  # noqa: BLE001
            base_candidate = None
        if isinstance(base_candidate, nn.Module):
            target = base_candidate
    try:
        params = inspect.signature(target.forward).parameters
    except (TypeError, ValueError):
        return False, False, False
    return (
        "inputs_embeds" in params,
        "pixel_values" in params,
        "use_cache" in params,
    )


def _resolve_layer_target(named_inner: dict[str, nn.Module], layer_name: str) -> str:
    """Resolve an explicit or auto-discovered layer path, handling PEFT ``base_model`` wrappers."""
    if layer_name in named_inner:
        return layer_name
    for prefix in ("base_model.model.", "base_model."):
        prefixed = f"{prefix}{layer_name}"
        if prefixed in named_inner:
            return prefixed
        if layer_name.startswith(prefix):
            stripped = layer_name.removeprefix(prefix)
            if stripped in named_inner:
                return stripped
    msg = f"Target layer {layer_name!r} not found in model."
    raise KeyError(msg)


_FINAL_NORM_PATHS: Final[tuple[tuple[str, ...], ...]] = (
    ("model", "norm"),
    ("model", "decoder", "final_layer_norm"),
    ("transformer", "ln_f"),
    ("transformer", "norm_f"),
    ("gpt_neox", "final_layer_norm"),
    ("norm",),
    ("ln_f",),
    ("final_norm",),
    ("final_layer_norm",),
)


def _get_nested_module(root: object, path: tuple[str, ...]) -> nn.Module | None:
    current: object = root
    for attr in path:
        current = getattr(current, attr, None)
        if current is None:
            return None
    return current if isinstance(current, nn.Module) else None


def _resolve_final_norm(model: nn.Module) -> nn.Module | None:
    """Resolve the model's final RMSNorm/LayerNorm module for Logit-Lens pullback projection."""
    candidates: list[object] = [model]
    base_model = getattr(model, "base_model", None)
    if base_model is not None:
        candidates.append(base_model)
        inner = getattr(base_model, "model", None)
        if inner is not None:
            candidates.append(inner)

    for candidate in candidates:
        for path in _FINAL_NORM_PATHS:
            norm = _get_nested_module(candidate, path)
            if norm is not None:
                return norm
    return None


class _HFContinuousAdapter(nn.Module):
    """Non-mutating continuous-input adapter bridging HF models into ``diff_modules``.

    When ``apply_final_norm=True`` (the default in statistical / Logit-Lens mode), intermediate
    block hidden states (e.g. ``model.layers.*``) are projected through the resolved final
    RMSNorm/LayerNorm before tapping so unnormalized residual scales do not saturate the softmax.
    A re-entrancy guard prevents invoking the norm from overwriting its own tap hook when the
    final norm module is also listed in ``layer_names`` (and avoids double-normalizing it).
    """

    def __init__(  # noqa: PLR0913
        self,
        model: nn.Module,
        *,
        layer_map: Sequence[tuple[str, str]],
        modality: Modality,
        reduce_last_token: bool,
        prefix_embeds: torch.Tensor | None = None,
        sample_prefixes: Sequence[torch.Tensor] | None = None,
        apply_final_norm: bool = False,
        final_norm: nn.Module | None = None,
    ) -> None:
        super().__init__()
        # Store wrapped model in a plain list so PyTorch does not duplicate its submodules
        # under our canonical tap namespace.
        self._wrapped_models: list[nn.Module] = [model]
        self._modality: Modality = modality
        self._reduce_last_token = reduce_last_token
        self._prefix_embeds = prefix_embeds
        self._sample_prefixes: list[torch.Tensor] | None = (
            list(sample_prefixes) if sample_prefixes is not None else None
        )
        self._active_sample_idx: int | None = None
        self._apply_final_norm = apply_final_norm
        resolved_norm: nn.Module | None = (
            final_norm
            if final_norm is not None
            else (_resolve_final_norm(model) if apply_final_norm else None)
        )
        # Keep norm in a plain list (matching _wrapped_models) so nn.Module.__setattr__
        # does not register it in named_modules(), parameters(), or state_dict().
        self._final_norm_ref: list[nn.Module] = [resolved_norm] if resolved_norm is not None else []
        self._in_logit_lens_norm = False
        self._accepts_inputs_embeds, self._accepts_pixel_values, self._accepts_use_cache = (
            _forward_signature_flags(model)
        )
        first_float_param = next(
            (p for p in model.parameters() if p.is_floating_point()),
            None,
        )
        self._target_device: torch.device | None = (
            first_float_param.device if first_float_param is not None else None
        )
        self._target_dtype: torch.dtype | None = (
            first_float_param.dtype if first_float_param is not None else None
        )

        named_inner = dict(cast("Iterable[tuple[str, nn.Module]]", model.named_modules()))
        self._targets: list[tuple[str, nn.Module, _TapModule]] = []
        for canonical_name, target_name in layer_map:
            resolved_target = _resolve_layer_target(named_inner, target_name)
            tap = _TapModule()
            self._register_tap(canonical_name, tap)
            self._targets.append((resolved_target, named_inner[resolved_target], tap))

    def _register_tap(self, canonical_name: str, tap: _TapModule) -> None:
        parts = canonical_name.split(".")
        parent: nn.Module = self
        for part in parts[:-1]:
            existing = parent._modules.get(part)  # noqa: SLF001
            if existing is None:
                ns = _NamespaceModule()
                parent.add_module(part, ns)
                parent = ns
            else:
                parent = existing
        parent.add_module(parts[-1], tap)

    def train(self, mode: bool = True) -> Self:  # noqa: FBT001, FBT002
        """Propagate train/eval mode to both tap modules and the wrapped HF model."""
        super().train(mode)
        self._wrapped_models[0].train(mode)
        return self

    @contextmanager
    def sample_context(self, sample_idx: int) -> Generator[None]:
        """Bind the per-sample prefix embedding for ``sample_idx`` during forward calls."""
        if self._sample_prefixes is not None and not (0 <= sample_idx < len(self._sample_prefixes)):
            msg = (
                f"sample_idx {sample_idx} out of range for {len(self._sample_prefixes)} "
                "sample prefixes."
            )
            raise IndexError(msg)
        prev_idx = self._active_sample_idx
        self._active_sample_idx = sample_idx
        try:
            yield
        finally:
            self._active_sample_idx = prev_idx

    def _run_underlying(self, x: torch.Tensor) -> object:
        model = self._wrapped_models[0]
        if x.is_floating_point() and (
            (self._target_dtype is not None and x.dtype != self._target_dtype)
            or (self._target_device is not None and x.device != self._target_device)
        ):
            x = x.to(
                device=self._target_device or x.device,
                dtype=self._target_dtype or x.dtype,
            )
        if self._modality == "causal-lm":
            last_tok = x.unsqueeze(1) if x.ndim == 2 else x  # noqa: PLR2004
            prefix_src: torch.Tensor | None = None
            if self._sample_prefixes is not None and self._active_sample_idx is not None:
                prefix_src = self._sample_prefixes[self._active_sample_idx]
            elif self._prefix_embeds is not None:
                prefix_src = self._prefix_embeds
            if prefix_src is not None and prefix_src.numel() > 0 and x.ndim == 2:  # noqa: PLR2004
                prefix = prefix_src.detach().to(device=x.device, dtype=x.dtype)
                if prefix.ndim == 2:  # noqa: PLR2004
                    prefix = prefix.unsqueeze(0)
                prefix = prefix.expand(int(x.shape[0]), -1, -1)
                embeds = torch.cat((prefix, last_tok), dim=1)
            else:
                embeds = last_tok
            if self._accepts_inputs_embeds:
                kwargs: dict[str, object] = {"inputs_embeds": embeds}
                if self._accepts_use_cache:
                    kwargs["use_cache"] = False
                return model(**kwargs)
            return model(embeds)

        if self._accepts_pixel_values:
            return model(pixel_values=x)
        return model(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run a continuous forward pass while routing hooked layer outputs through tap modules."""
        handles: list[RemovableHandle] = []
        last_captured: list[torch.Tensor] = []

        def _make_tap_hook(
            target_name: str,
            tap_mod: _TapModule,
        ) -> Callable[[nn.Module, tuple[object, ...], object], None]:
            def _hook(mod: nn.Module, _inp: tuple[object, ...], output: object) -> None:
                if self._in_logit_lens_norm:
                    return
                tensor = _extract_tensor_output(output, target_name)
                if self._reduce_last_token and tensor.ndim == 3:  # noqa: PLR2004
                    tensor = tensor[:, -1, :]
                final_norm = self._final_norm_ref[0] if self._final_norm_ref else None
                if self._apply_final_norm and final_norm is not None and mod is not final_norm:
                    self._in_logit_lens_norm = True
                    try:
                        tensor = final_norm(tensor)
                    finally:
                        self._in_logit_lens_norm = False
                tapped = tap_mod(tensor)
                last_captured.append(tapped)

            return _hook

        try:
            for target_name, target_mod, tap_mod in self._targets:
                handles.append(
                    target_mod.register_forward_hook(_make_tap_hook(target_name, tap_mod))
                )
            raw_out = self._run_underlying(x)
        finally:
            for handle in handles:
                handle.remove()

        if last_captured:
            return last_captured[-1]
        return _extract_tensor_output(raw_out, "root")


def _has_quantized_modules(model: nn.Module) -> bool:
    if bool(getattr(model, "is_loaded_in_4bit", False)) or bool(
        getattr(model, "is_loaded_in_8bit", False)
    ):
        return True
    if bool(getattr(model, "_manifolddiff_dequantized", False)):
        return False
    for mod in model.modules():
        cls_name = type(mod).__name__.lower()
        if any(marker in cls_name for marker in _QUANTIZED_MODULE_MARKERS):
            return True
        if (
            getattr(mod, "qweight", None) is not None
            or getattr(mod, "weight_packed", None) is not None
        ):
            return True
        weight = getattr(mod, "weight", None)
        if isinstance(weight, torch.Tensor) and (
            not weight.is_floating_point() or "float8" in str(weight.dtype)
        ):
            return True
    return False


def _infer_model_device_dtype(model: nn.Module) -> tuple[torch.device, torch.dtype]:
    for param in model.parameters():
        if param.is_floating_point():
            return param.device, param.dtype
    for buf in model.buffers():
        if buf.is_floating_point():
            return buf.device, buf.dtype
    return torch.device("cpu"), torch.float32


def _infer_hidden_dim(model: nn.Module, lm_head: torch.Tensor | None) -> int | None:
    if lm_head is not None:
        return int(lm_head.shape[1])
    getter = getattr(model, "get_input_embeddings", None)
    if callable(getter):
        try:
            emb = getter()
        except NotImplementedError:
            emb = None
        if emb is not None:
            weight = _extract_2d_weight(emb)
            if weight is not None:
                return int(weight.shape[1])
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    return None


def _infer_image_shape(model_a: nn.Module, model_b: nn.Module) -> tuple[int, int, int]:
    channels = _DEFAULT_NUM_CHANNELS
    height = _DEFAULT_IMAGE_SIZE
    width = _DEFAULT_IMAGE_SIZE
    for model in (model_a, model_b):
        cfg = getattr(model, "config", None)
        if cfg is None:
            continue
        cfg_ch = getattr(cfg, "num_channels", None)
        if isinstance(cfg_ch, int) and cfg_ch > 0:
            channels = cfg_ch
        img_size = getattr(cfg, "image_size", None)
        if isinstance(img_size, int) and img_size > 0:
            height = img_size
            width = img_size
            break
        if isinstance(img_size, (tuple, list)):
            dims = cast("Sequence[object]", img_size)
            if len(dims) == 2 and isinstance(dims[0], int) and isinstance(dims[1], int):  # noqa: PLR2004
                height, width = dims[0], dims[1]
                break
    return channels, height, width


def _is_causal_lm_model(model: nn.Module, lm_head: torch.Tensor | None) -> bool:
    if lm_head is not None:
        return True
    if callable(getattr(model, "get_input_embeddings", None)):
        return True
    cfg = getattr(model, "config", None)
    return getattr(cfg, "vocab_size", None) is not None and getattr(cfg, "image_size", None) is None


def _strip_peft_prefix(name: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if name.startswith(prefix):
            return name.removeprefix(prefix)
    return name


def _align_layers_from_a(
    layers_a: Sequence[str],
    model_b: nn.Module,
    layer_names: Sequence[str] | None,
    max_layers: int,
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    if layer_names is not None:
        if not layer_names:
            msg = "layer_names, when provided, must contain at least one layer name."
            raise ValueError(msg)
        canonical = list(layer_names)
        pairs = [(name, name) for name in canonical]
        return canonical, pairs, pairs

    layers_b = discover_layers(model_b, max_layers=max_layers)
    list_a = list(layers_a)
    if list_a == layers_b:
        pairs = [(name, name) for name in list_a]
        return list_a, pairs, pairs

    stripped_a = [_strip_peft_prefix(name) for name in list_a]
    stripped_b = [_strip_peft_prefix(name) for name in layers_b]
    if stripped_a == stripped_b:
        map_a = list(zip(stripped_a, list_a, strict=True))
        map_b = list(zip(stripped_a, layers_b, strict=True))
        return stripped_a, map_a, map_b

    n_aligned = min(len(list_a), len(layers_b))
    sub_a = _even_subsample(list_a, n_aligned)
    sub_b = _even_subsample(layers_b, n_aligned)
    canonical = [
        f"stage_{idx} ({a.replace('.', '/')} vs {b.replace('.', '/')})"
        for idx, (a, b) in enumerate(zip(sub_a, sub_b, strict=True))
    ]
    map_a = list(zip(canonical, sub_a, strict=True))
    map_b = list(zip(canonical, sub_b, strict=True))
    return canonical, map_a, map_b


def _align_layers(
    model_a: nn.Module,
    model_b: nn.Module,
    layer_names: Sequence[str] | None,
    max_layers: int,
) -> tuple[list[str], list[tuple[str, str]], list[tuple[str, str]]]:
    if layer_names is not None:
        if not layer_names:
            msg = "layer_names, when provided, must contain at least one layer name."
            raise ValueError(msg)
        canonical = list(layer_names)
        pairs = [(name, name) for name in canonical]
        return canonical, pairs, pairs

    layers_a = discover_layers(model_a, max_layers=max_layers)
    return _align_layers_from_a(layers_a, model_b, layer_names=None, max_layers=max_layers)


def _invoke_model_loader(
    loader: Callable[..., nn.Module],
    spec: HFModelSpec,
    *,
    task: TaskMode,
) -> nn.Module:
    if loader is load_hf_model:
        return load_hf_model(spec, task=task)
    try:
        params = inspect.signature(loader).parameters
    except (TypeError, ValueError):
        return loader(spec)
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    if has_var_kw or "task" in params:
        return loader(spec, task=task)
    return loader(spec)


def _format_model_id(spec: HFModelSpec) -> str:
    label = spec.repo_or_path
    if spec.gguf_file is not None:
        label = f"{label}:{PurePosixPath(spec.gguf_file).stem}"
    if spec.lora_adapter:
        label = f"{label}+lora:{spec.lora_adapter}"
    if _effective_quantize_mode(spec) == "nf4":
        label = f"{label}[nf4]"
    return label


def _default_study_id(spec_a: HFModelSpec, spec_b: HFModelSpec) -> str:
    id_a = (
        f"{spec_a.repo_or_path}:{PurePosixPath(spec_a.gguf_file).stem}"
        if spec_a.gguf_file is not None
        else spec_a.repo_or_path
    )
    id_b = (
        f"{spec_b.repo_or_path}:{PurePosixPath(spec_b.gguf_file).stem}"
        if spec_b.gguf_file is not None
        else spec_b.repo_or_path
    )
    part_a = _SLUG_SAFE_RE.sub("-", id_a.strip("/")).strip("-")
    part_b = _SLUG_SAFE_RE.sub("-", id_b.strip("/")).strip("-")
    raw = f"hf-{part_a}-vs-{part_b}"
    if len(raw) > 120:  # noqa: PLR2004
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        return f"{raw[:111]}-{digest}"
    return raw


def _append_quant_notes(report: DiffReport, notes: Sequence[str]) -> DiffReport:
    if not notes:
        return report
    joined = "; ".join(notes)
    updated_desc = f"{report.description} [{joined}]" if report.description else joined
    return report.model_copy(update={"description": updated_desc})


def _collect_quant_note(model: nn.Module, label: str, out: list[str]) -> None:
    note = getattr(model, "_manifolddiff_quant_note", None)
    if isinstance(note, str) and note.strip():
        out.append(f"{label}: {note.strip()}")


def _resolve_engine_mode(
    engine: AdapterEngineMode,
    lm_head_a: torch.Tensor | None,
    lm_head_b: torch.Tensor | None,
) -> EngineMode:
    if engine == "auto":
        return "statistical" if (lm_head_a is not None and lm_head_b is not None) else "continuous"
    if engine == "statistical":
        if lm_head_a is None or lm_head_b is None:
            msg = (
                "engine='statistical' requires both models to expose an lm_head unembedding weight."
            )
            raise ValueError(msg)
        return "statistical"
    if engine == "continuous":
        return "continuous"
    msg = f"Unsupported engine {engine!r}; choose 'auto', 'continuous', or 'statistical'."
    raise ValueError(msg)


def _build_calibration_inputs(  # noqa: PLR0913
    model_a: nn.Module,
    model_b: nn.Module,
    *,
    modality: Modality,
    lm_head_a: torch.Tensor | None,
    lm_head_b: torch.Tensor | None,
    samples: int,
    seq_len: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if modality == "causal-lm":
        d_in_a = _infer_hidden_dim(model_a, lm_head_a)
        d_in_b = _infer_hidden_dim(model_b, lm_head_b)
        if d_in_a is None:
            msg = "Unable to infer embedding hidden dimension for model_a."
            raise ValueError(msg)
        if d_in_b is not None and d_in_a != d_in_b:
            msg = f"Embedding dimension mismatch between model_a ({d_in_a}) and model_b ({d_in_b})."
            raise ValueError(msg)
        scale = 1.0 / math.sqrt(float(d_in_a))
        inputs = (torch.randn((samples, d_in_a), generator=gen, dtype=torch.float32) * scale).to(
            device=device,
            dtype=dtype,
        )
        prefix: torch.Tensor | None = None
        if seq_len > 1:
            prefix = (
                torch.randn((1, seq_len - 1, d_in_a), generator=gen, dtype=torch.float32) * scale
            ).to(device=device, dtype=dtype)
        return inputs, prefix

    channels, height, width = _infer_image_shape(model_a, model_b)
    images = torch.randn(
        (samples, channels, height, width),
        generator=gen,
        dtype=torch.float32,
    ).to(device=device, dtype=dtype)
    return images, None


def _prepare_lm_head_tensor(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Keep lm_head on ``device`` in its native float dtype without full-matrix fp32 copies."""
    if tensor.device == device and tensor.is_floating_point():
        return tensor.detach()
    target_dtype = tensor.dtype if tensor.is_floating_point() else torch.float32
    return tensor.detach().to(device=device, dtype=target_dtype)


def _release_model_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _cache_file_paths(cache_path: Path) -> tuple[Path, Path, Path]:
    npz_path = cache_path if cache_path.suffix == ".npz" else Path(f"{cache_path}.npz")
    meta_path = npz_path.with_name(f"{npz_path.stem}.meta.json")
    inputs_path = npz_path.with_name(f"{npz_path.stem}.inputs.npz")
    return npz_path, meta_path, inputs_path


def _tensor_to_numpy(tensor: torch.Tensor) -> NDArray[np.generic]:
    cpu_t = tensor.detach().cpu().contiguous()
    if cpu_t.dtype == torch.bfloat16:
        cpu_t = cpu_t.to(torch.float32)
    return cast("NDArray[np.generic]", cpu_t.numpy())


def _remap_extracted_geometry(
    geo: ExtractedGeometry,
    map_aligned: Sequence[tuple[str, str]],
) -> ExtractedGeometry:
    """Remap an extracted geometry's layer keys according to ``(canonical, source)`` pairs."""
    return ExtractedGeometry(
        device=geo.device,
        dtype=geo.dtype,
        chart_fingerprint=geo.chart_fingerprint,
        pullbacks={canon: geo.pullbacks[src] for canon, src in map_aligned},
        activations={
            canon: geo.activations[src] for canon, src in map_aligned if src in geo.activations
        },
        ad_backends={canon: geo.ad_backends[src] for canon, src in map_aligned},
        model_id=geo.model_id,
        model_revision=geo.model_revision,
    )


def _save_cached_inputs(  # noqa: PLR0913
    inputs_path: Path,
    inputs: torch.Tensor,
    sample_prefixes: Sequence[torch.Tensor] | None,
    prefix_embeds: torch.Tensor | None,
    *,
    modality: Modality,
    chart_extra: str | None,
) -> None:
    inputs_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, NDArray[np.generic]] = {"inputs": _tensor_to_numpy(inputs)}
    if prefix_embeds is not None:
        arrays["prefix_embeds"] = _tensor_to_numpy(prefix_embeds)
    if sample_prefixes is not None:
        for idx, pref in enumerate(sample_prefixes):
            arrays[f"sample_prefix_{idx}"] = _tensor_to_numpy(pref)
    arrays["modality_flag"] = np.array([1 if modality == "causal-lm" else 0], dtype=np.int64)
    has_extra = 1 if chart_extra is not None else 0
    arrays["has_chart_extra"] = np.array([has_extra], dtype=np.int64)
    if chart_extra is not None:
        arrays["chart_extra_bytes"] = np.frombuffer(chart_extra.encode("utf-8"), dtype=np.uint8)
    dtype_meta = {
        "inputs_dtype": str(inputs.dtype),
        "prefix_embeds_dtype": str(prefix_embeds.dtype) if prefix_embeds is not None else None,
        "sample_prefix_dtypes": (
            [str(pref.dtype) for pref in sample_prefixes] if sample_prefixes is not None else None
        ),
    }
    arrays["dtype_meta_bytes"] = np.frombuffer(
        json.dumps(dtype_meta).encode("utf-8"),
        dtype=np.uint8,
    )
    _savez(inputs_path, **arrays)


def _load_cached_inputs(
    inputs_path: Path,
) -> tuple[torch.Tensor, list[torch.Tensor] | None, torch.Tensor | None, Modality, str | None]:
    with np.load(inputs_path, allow_pickle=False) as archive:
        files = set(archive.files)
        inputs = _from_numpy(np.array(archive["inputs"], copy=True))
        prefix_embeds = (
            _from_numpy(np.array(archive["prefix_embeds"], copy=True))
            if "prefix_embeds" in files
            else None
        )
        prefix_names = sorted(
            (name for name in files if name.startswith("sample_prefix_")),
            key=lambda s: int(s.removeprefix("sample_prefix_")),
        )
        sample_prefixes = (
            [_from_numpy(np.array(archive[name], copy=True)) for name in prefix_names]
            if prefix_names
            else None
        )
        mod_flag = int(np.array(archive["modality_flag"], copy=True).item())
        modality: Modality = "causal-lm" if mod_flag == 1 else "vision"
        chart_extra: str | None = None
        if "chart_extra_bytes" in files:
            raw_bytes = np.array(archive["chart_extra_bytes"], copy=True).tobytes()
            chart_extra = raw_bytes.decode("utf-8")
        if "dtype_meta_bytes" in files:
            raw_dtype = np.array(archive["dtype_meta_bytes"], copy=True).tobytes()
            dtype_meta = cast("dict[str, object]", json.loads(raw_dtype.decode("utf-8")))
            inputs_dtype = dtype_meta.get("inputs_dtype")
            if isinstance(inputs_dtype, str):
                inputs = restore_tensor_dtype(inputs, inputs_dtype)
            prefix_dtype = dtype_meta.get("prefix_embeds_dtype")
            if prefix_embeds is not None and isinstance(prefix_dtype, str):
                prefix_embeds = restore_tensor_dtype(prefix_embeds, prefix_dtype)
            raw_pref_dtypes = dtype_meta.get("sample_prefix_dtypes")
            if sample_prefixes is not None and isinstance(raw_pref_dtypes, list):
                pref_dtypes = cast("list[object]", raw_pref_dtypes)
                if len(pref_dtypes) != len(sample_prefixes):
                    msg = f"Corrupt sample_prefix_dtypes length in {inputs_path}."
                    raise ValueError(msg)
                sample_prefixes = [
                    restore_tensor_dtype(pref, d_name) if isinstance(d_name, str) else pref
                    for pref, d_name in zip(sample_prefixes, pref_dtypes, strict=True)
                ]
    return inputs, sample_prefixes, prefix_embeds, modality, chart_extra


def _resolve_prompt_texts(prompts_file: Path | str | None, samples: int) -> list[str]:
    if prompts_file is not None:
        loaded = load_prompts_file(Path(prompts_file), max_samples=samples)
        if len(loaded) < samples:
            msg = f"Prompt file {prompts_file} provided {len(loaded)} prompts; need >= {samples}."
            raise ValueError(msg)
        return loaded[:samples]
    default_pool = DEFAULT_CALIBRATION_PROMPTS
    return [default_pool[idx % len(default_pool)] for idx in range(samples)]


def _prompt_chart_extra(prompt_texts: Sequence[str], seq_len: int) -> str:
    return hashlib.sha256(
        json.dumps({"prompts": list(prompt_texts), "seq_len": seq_len}).encode("utf-8")
    ).hexdigest()


def _build_prompt_calibration_inputs(  # noqa: PLR0913
    model: nn.Module,
    spec: HFModelSpec,
    *,
    prompts_file: Path | str | None,
    samples: int,
    seq_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[torch.Tensor], str]:
    prompt_texts = _resolve_prompt_texts(prompts_file, samples)
    getter = getattr(model, "get_input_embeddings", None)
    if not callable(getter):
        msg = "Model does not expose get_input_embeddings() required for prompt calibration."
        raise TypeError(msg)
    emb_module = cast("Callable[[torch.Tensor], torch.Tensor]", getter())
    if emb_module is None:
        msg = "Model get_input_embeddings() returned None."
        raise TypeError(msg)

    transformers_mod = _import_optional("transformers", "Tokenizing calibration prompts")
    auto_tok = _require_attr(transformers_mod, "AutoTokenizer")
    from_pretrained = cast("Callable[..., object]", _require_attr(auto_tok, "from_pretrained"))
    tok_kwargs: dict[str, object] = {
        "revision": spec.revision,
        "trust_remote_code": spec.policy.trust_remote_code,
    }
    if spec.gguf_file is not None:
        tok_kwargs["gguf_file"] = spec.gguf_file
    tokenizer = cast(
        "Callable[..., object]",
        from_pretrained(spec.repo_or_path, **tok_kwargs),
    )

    emb_param = next(
        (p for p in getattr(emb_module, "parameters", tuple)() if p.is_floating_point()),
        None,
    )
    emb_device = emb_param.device if emb_param is not None else device

    sample_prefixes: list[torch.Tensor] = []
    last_tokens: list[torch.Tensor] = []
    for prompt in prompt_texts:
        encoded = cast(
            "dict[str, torch.Tensor]",
            tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=seq_len,
                add_special_tokens=True,
            ),
        )
        token_ids = encoded["input_ids"]
        if token_ids.numel() < 1:
            msg = f"Tokenizer produced empty input_ids for prompt: {prompt[:40]!r}."
            raise ValueError(msg)
        with torch.no_grad():
            embeds = emb_module(token_ids.to(emb_device)).squeeze(0).detach().to(device="cpu")
        sample_prefixes.append(embeds[:-1].contiguous())
        last_tokens.append(embeds[-1].contiguous())

    inputs = torch.stack(last_tokens, dim=0).to(device=device, dtype=dtype)
    chart_extra = _prompt_chart_extra(prompt_texts, seq_len)
    return inputs, sample_prefixes, chart_extra


@dataclass(slots=True)
class _CalibrationBundle:
    inputs: torch.Tensor
    prefix_embeds: torch.Tensor | None
    sample_prefixes: list[torch.Tensor] | None
    modality: Modality
    chart_extra: str | None


def _build_single_model_calibration(  # noqa: PLR0913
    model_a: nn.Module,
    spec_a: HFModelSpec,
    *,
    modality: Modality,
    lm_head_a: torch.Tensor | None,
    samples: int,
    seq_len: int,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    prompts_file: Path | str | None,
    use_real_prompts: bool,
) -> _CalibrationBundle:
    if modality == "causal-lm" and (prompts_file is not None or use_real_prompts):
        inputs, sample_prefixes, chart_extra = _build_prompt_calibration_inputs(
            model_a,
            spec_a,
            prompts_file=prompts_file,
            samples=samples,
            seq_len=seq_len,
            device=device,
            dtype=dtype,
        )
        return _CalibrationBundle(inputs, None, sample_prefixes, modality, chart_extra)

    inputs, prefix_embeds = _build_calibration_inputs(
        model_a,
        model_a,
        modality=modality,
        lm_head_a=lm_head_a,
        lm_head_b=lm_head_a,
        samples=samples,
        seq_len=seq_len,
        seed=seed,
        device=device,
        dtype=dtype,
    )
    return _CalibrationBundle(inputs, prefix_embeds, None, modality, None)


def _extract_single_adapter_geometry(  # noqa: PLR0913
    model: nn.Module,
    spec: HFModelSpec,
    layer_map: Sequence[tuple[str, str]],
    calibration: _CalibrationBundle,
    cfg: DiffConfig,
    *,
    lm_head: torch.Tensor | None,
    lm_head_bias: torch.Tensor | None,
    apply_final_norm: bool,
) -> ExtractedGeometry:
    device, dtype = _infer_model_device_dtype(model)
    reduce_last = cfg.engine == "statistical"
    use_final_norm = apply_final_norm and cfg.engine == "statistical"
    final_norm = _resolve_final_norm(model) if use_final_norm else None
    adapter = _HFContinuousAdapter(
        model,
        layer_map=layer_map,
        modality=calibration.modality,
        reduce_last_token=reduce_last,
        prefix_embeds=calibration.prefix_embeds,
        sample_prefixes=calibration.sample_prefixes,
        apply_final_norm=use_final_norm,
        final_norm=final_norm,
    )
    is_quant = _effective_quantize_mode(spec) == "nf4" or _has_quantized_modules(model)
    head_ready = (
        _prepare_lm_head_tensor(lm_head, device)
        if (cfg.engine == "statistical" and lm_head is not None)
        else None
    )
    bias_ready = (
        _prepare_lm_head_tensor(lm_head_bias, device)
        if (cfg.engine == "statistical" and lm_head_bias is not None)
        else None
    )
    sample_ctx_fn = adapter.sample_context if calibration.sample_prefixes is not None else None
    canonical = [name for name, _ in layer_map]
    inputs_for_model = calibration.inputs.to(device=device)
    return extract_model_geometry(
        adapter,
        inputs_for_model,
        canonical,
        config=cfg,
        lm_head=head_ready,
        lm_head_bias=bias_ready,
        is_quantized=is_quant,
        model_id=_format_model_id(spec),
        model_revision=spec.revision,
        sample_context_fn=sample_ctx_fn,
        device=device,
        dtype=dtype,
        chart_extra=calibration.chart_extra,
    )


def _infer_modality(
    model: nn.Module,
    resolved_engine: EngineMode,
    lm_head: torch.Tensor | None,
) -> Modality:
    has_pixel = _forward_signature_flags(model)[1]
    if resolved_engine == "continuous" and has_pixel:
        return "vision"
    if resolved_engine == "statistical" or _is_causal_lm_model(model, lm_head):
        return "causal-lm"
    return "vision"


def _make_diff_config(  # noqa: PLR0913
    spec_a: HFModelSpec,
    spec_b: HFModelSpec,
    *,
    resolved_engine: EngineMode,
    probes: int,
    seed: int,
    damping_eps: float,
    baselines: BaselineMode,
    seq_len: int,
    chunk_size: int,
    study_id: str | None,
    title: str | None,
    description: str,
) -> DiffConfig:
    return DiffConfig(
        engine=resolved_engine,
        probes=probes,
        seed=seed,
        damping_eps=damping_eps,
        baselines=baselines,
        seq_len=seq_len,
        chunk_size=chunk_size,
        study_id=study_id or _default_study_id(spec_a, spec_b),
        title=title or f"{_format_model_id(spec_a)} vs. {_format_model_id(spec_b)}",
        description=description,
        model_a_id=_format_model_id(spec_a),
        model_a_revision=spec_a.revision,
        model_b_id=_format_model_id(spec_b),
        model_b_revision=spec_b.revision,
    )


def _run_hf_diff_cached_a(  # noqa: PLR0913
    spec_a: HFModelSpec,
    spec_b: HFModelSpec,
    *,
    npz_path: Path,
    inputs_path: Path,
    loader: Callable[..., nn.Module],
    task_hint: TaskMode,
    engine: AdapterEngineMode,
    layer_names: Sequence[str] | None,
    max_layers: int,
    probes: int,
    samples: int,
    seq_len: int,
    seed: int,
    damping_eps: float,
    baselines: BaselineMode,
    study_id: str | None,
    title: str | None,
    description: str,
    apply_final_norm: bool,
    prompts_file: Path | str | None,
    use_real_prompts: bool,
) -> DiffReport:
    geo_a = load_extracted_geometry(npz_path)
    model_b = _invoke_model_loader(loader, spec_b, task=task_hint).eval()
    lm_head_b = extract_lm_head_weight(model_b)
    lm_head_bias_b = extract_lm_head_bias(model_b)
    resolved_engine = _resolve_engine_mode(engine, lm_head_b, lm_head_b)
    device_b, dtype_b = _infer_model_device_dtype(model_b)
    if inputs_path.is_file():
        inp_t, sample_prefixes, prefix_embeds, modality, chart_extra = _load_cached_inputs(
            inputs_path
        )
        if modality == "causal-lm" and (prompts_file is not None or use_real_prompts):
            expected_extra = _prompt_chart_extra(
                _resolve_prompt_texts(prompts_file, samples),
                seq_len,
            )
            if chart_extra != expected_extra:
                msg = f"Cached inputs in {inputs_path} do not match the requested prompts/seq_len."
                raise ValueError(msg)
        calibration = _CalibrationBundle(
            inp_t, prefix_embeds, sample_prefixes, modality, chart_extra
        )
    else:
        modality = _infer_modality(model_b, resolved_engine, lm_head_b)
        calibration = _build_single_model_calibration(
            model_b,
            spec_b,
            modality=modality,
            lm_head_a=lm_head_b,
            samples=samples,
            seq_len=seq_len,
            seed=seed,
            device=device_b,
            dtype=dtype_b,
            prompts_file=prompts_file,
            use_real_prompts=use_real_prompts,
        )
    layers_a = list(geo_a.pullbacks.keys())
    map_a = [(name, name) for name in layers_a]
    _, map_a_aligned, map_b = _align_layers_from_a(layers_a, model_b, layer_names, max_layers)
    if map_a_aligned != map_a:
        geo_a = _remap_extracted_geometry(geo_a, map_a_aligned)
    chunk_size = min(4096, int(lm_head_b.shape[0])) if lm_head_b is not None else 4096
    cfg = _make_diff_config(
        spec_a,
        spec_b,
        resolved_engine=resolved_engine,
        probes=probes,
        seed=seed,
        damping_eps=damping_eps,
        baselines=baselines,
        seq_len=seq_len,
        chunk_size=chunk_size,
        study_id=study_id,
        title=title,
        description=description,
    )
    geo_b = _extract_single_adapter_geometry(
        model_b,
        spec_b,
        map_b,
        calibration,
        cfg,
        lm_head=lm_head_b,
        lm_head_bias=lm_head_bias_b,
        apply_final_norm=apply_final_norm,
    )
    quant_notes: list[str] = []
    _collect_quant_note(model_b, "model_b", quant_notes)
    return _append_quant_notes(compare_extracted_geometries(geo_a, geo_b, config=cfg), quant_notes)


def _validate_diff_hf_args(samples: int, probes: int, seq_len: int, damping_eps: float) -> None:
    if samples < 2:  # noqa: PLR2004
        msg = f"samples must be >= 2, got {samples}."
        raise ValueError(msg)
    if probes < 1:
        msg = f"probes must be >= 1, got {probes}."
        raise ValueError(msg)
    if seq_len < 1:
        msg = f"seq_len must be >= 1, got {seq_len}."
        raise ValueError(msg)
    if damping_eps <= 0.0:
        msg = f"damping_eps must be > 0, got {damping_eps}."
        raise ValueError(msg)


def _run_hf_diff_sequential(  # noqa: PLR0913
    spec_a: HFModelSpec,
    spec_b: HFModelSpec,
    *,
    loader: Callable[..., nn.Module],
    task_hint: TaskMode,
    engine: AdapterEngineMode,
    layer_names: Sequence[str] | None,
    max_layers: int,
    probes: int,
    samples: int,
    seq_len: int,
    seed: int,
    damping_eps: float,
    baselines: BaselineMode,
    study_id: str | None,
    title: str | None,
    description: str,
    apply_final_norm: bool,
    prompts_file: Path | str | None,
    use_real_prompts: bool,
    cache_paths: tuple[Path, Path, Path] | None,
) -> DiffReport:
    model_a = _invoke_model_loader(loader, spec_a, task=task_hint).eval()
    lm_head_a = extract_lm_head_weight(model_a)
    lm_head_bias_a = extract_lm_head_bias(model_a)
    resolved_engine = _resolve_engine_mode(engine, lm_head_a, lm_head_a)
    modality = _infer_modality(model_a, resolved_engine, lm_head_a)
    device_a, dtype_a = _infer_model_device_dtype(model_a)
    calibration = _build_single_model_calibration(
        model_a,
        spec_a,
        modality=modality,
        lm_head_a=lm_head_a,
        samples=samples,
        seq_len=seq_len,
        seed=seed,
        device=device_a,
        dtype=dtype_a,
        prompts_file=prompts_file,
        use_real_prompts=use_real_prompts,
    )
    layers_a = (
        list(layer_names)
        if layer_names is not None
        else discover_layers(model_a, max_layers=max_layers)
    )
    map_a = [(name, name) for name in layers_a]
    chunk_size = min(4096, int(lm_head_a.shape[0])) if lm_head_a is not None else 4096
    cfg = _make_diff_config(
        spec_a,
        spec_b,
        resolved_engine=resolved_engine,
        probes=probes,
        seed=seed,
        damping_eps=damping_eps,
        baselines=baselines,
        seq_len=seq_len,
        chunk_size=chunk_size,
        study_id=study_id,
        title=title,
        description=description,
    )
    geo_a = _extract_single_adapter_geometry(
        model_a,
        spec_a,
        map_a,
        calibration,
        cfg,
        lm_head=lm_head_a,
        lm_head_bias=lm_head_bias_a,
        apply_final_norm=apply_final_norm,
    )
    if cache_paths is not None:
        npz_path, _meta_path, inputs_path = cache_paths
        save_extracted_geometry(geo_a, npz_path)
        _save_cached_inputs(
            inputs_path,
            calibration.inputs,
            calibration.sample_prefixes,
            calibration.prefix_embeds,
            modality=calibration.modality,
            chart_extra=calibration.chart_extra,
        )
    quant_notes: list[str] = []
    _collect_quant_note(model_a, "model_a", quant_notes)
    del lm_head_a, lm_head_bias_a, model_a
    _release_model_memory()

    model_b = _invoke_model_loader(loader, spec_b, task=task_hint).eval()
    lm_head_b = extract_lm_head_weight(model_b)
    lm_head_bias_b = extract_lm_head_bias(model_b)
    if resolved_engine == "statistical" and lm_head_b is None:
        msg = "engine='statistical' requires both models to expose an lm_head unembedding weight."
        raise ValueError(msg)
    canonical_layers, map_a_aligned, map_b = _align_layers_from_a(
        layers_a, model_b, layer_names, max_layers
    )
    if map_a_aligned != map_a:
        geo_a = _remap_extracted_geometry(geo_a, map_a_aligned)
    _ = canonical_layers
    geo_b = _extract_single_adapter_geometry(
        model_b,
        spec_b,
        map_b,
        calibration,
        cfg,
        lm_head=lm_head_b,
        lm_head_bias=lm_head_bias_b,
        apply_final_norm=apply_final_norm,
    )
    _collect_quant_note(model_b, "model_b", quant_notes)
    del lm_head_b, lm_head_bias_b, model_b
    _release_model_memory()
    return _append_quant_notes(compare_extracted_geometries(geo_a, geo_b, config=cfg), quant_notes)


def diff_hf_models(  # noqa: PLR0913
    spec_a: HFModelSpec,
    spec_b: HFModelSpec,
    *,
    engine: AdapterEngineMode = "auto",
    layer_names: Sequence[str] | None = None,
    max_layers: int = 8,
    probes: int = 16,
    samples: int = 16,
    seq_len: int = 64,
    seed: int = 42,
    damping_eps: float = 1e-5,
    baselines: BaselineMode = "all",
    study_id: str | None = None,
    title: str | None = None,
    description: str = "",
    apply_final_norm: bool = True,
    sequential: bool = False,
    prompts_file: Path | str | None = None,
    cache_model_a: Path | str | None = None,
    model_loader: Callable[..., nn.Module] | None = None,
) -> DiffReport:
    """Load two Hugging Face models and compute a Schema v1.0 intrinsic geometry DiffReport."""
    _validate_diff_hf_args(samples, probes, seq_len, damping_eps)
    loader = load_hf_model if model_loader is None else model_loader
    if model_loader is not None:
        _validate_hf_policy(spec_a)
        _validate_hf_policy(spec_b)

    task_hint: TaskMode = "causal-lm" if engine == "statistical" else "auto"
    use_real_prompts = model_loader is None
    cache_paths = _cache_file_paths(Path(cache_model_a)) if cache_model_a is not None else None
    if cache_paths is not None and all(path.is_file() for path in cache_paths):
        return _run_hf_diff_cached_a(
            spec_a,
            spec_b,
            npz_path=cache_paths[0],
            inputs_path=cache_paths[2],
            loader=loader,
            task_hint=task_hint,
            engine=engine,
            layer_names=layer_names,
            max_layers=max_layers,
            probes=probes,
            samples=samples,
            seq_len=seq_len,
            seed=seed,
            damping_eps=damping_eps,
            baselines=baselines,
            study_id=study_id,
            title=title,
            description=description,
            apply_final_norm=apply_final_norm,
            prompts_file=prompts_file,
            use_real_prompts=use_real_prompts,
        )

    if sequential:
        return _run_hf_diff_sequential(
            spec_a,
            spec_b,
            loader=loader,
            task_hint=task_hint,
            engine=engine,
            layer_names=layer_names,
            max_layers=max_layers,
            probes=probes,
            samples=samples,
            seq_len=seq_len,
            seed=seed,
            damping_eps=damping_eps,
            baselines=baselines,
            study_id=study_id,
            title=title,
            description=description,
            apply_final_norm=apply_final_norm,
            prompts_file=prompts_file,
            use_real_prompts=use_real_prompts,
            cache_paths=cache_paths,
        )

    model_a = _invoke_model_loader(loader, spec_a, task=task_hint).eval()
    model_b = _invoke_model_loader(loader, spec_b, task=task_hint).eval()
    lm_head_a = extract_lm_head_weight(model_a)
    lm_head_b = extract_lm_head_weight(model_b)
    lm_head_bias_a = extract_lm_head_bias(model_a)
    lm_head_bias_b = extract_lm_head_bias(model_b)
    resolved_engine = _resolve_engine_mode(engine, lm_head_a, lm_head_b)

    is_vision_pair = _forward_signature_flags(model_a)[1] or _forward_signature_flags(model_b)[1]
    modality: Modality = (
        "vision"
        if (resolved_engine == "continuous" and is_vision_pair)
        else _infer_modality(model_a, resolved_engine, lm_head_a)
    )
    device, dtype = _infer_model_device_dtype(model_a)
    if modality == "causal-lm" and (prompts_file is not None or use_real_prompts):
        inputs, sample_prefixes, chart_extra = _build_prompt_calibration_inputs(
            model_a,
            spec_a,
            prompts_file=prompts_file,
            samples=samples,
            seq_len=seq_len,
            device=device,
            dtype=dtype,
        )
        calibration = _CalibrationBundle(inputs, None, sample_prefixes, modality, chart_extra)
    else:
        inputs, prefix_embeds = _build_calibration_inputs(
            model_a,
            model_b,
            modality=modality,
            lm_head_a=lm_head_a,
            lm_head_b=lm_head_b,
            samples=samples,
            seq_len=seq_len,
            seed=seed,
            device=device,
            dtype=dtype,
        )
        calibration = _CalibrationBundle(inputs, prefix_embeds, None, modality, None)

    _, map_a, map_b = _align_layers(model_a, model_b, layer_names, max_layers)
    chunk_size = (
        min(4096, int(lm_head_a.shape[0]))
        if (resolved_engine == "statistical" and lm_head_a is not None)
        else 4096
    )
    cfg = _make_diff_config(
        spec_a,
        spec_b,
        resolved_engine=resolved_engine,
        probes=probes,
        seed=seed,
        damping_eps=damping_eps,
        baselines=baselines,
        seq_len=seq_len,
        chunk_size=chunk_size,
        study_id=study_id,
        title=title,
        description=description,
    )
    geo_a = _extract_single_adapter_geometry(
        model_a,
        spec_a,
        map_a,
        calibration,
        cfg,
        lm_head=lm_head_a,
        lm_head_bias=lm_head_bias_a,
        apply_final_norm=apply_final_norm,
    )
    if cache_paths is not None:
        save_extracted_geometry(geo_a, cache_paths[0])
        _save_cached_inputs(
            cache_paths[2],
            calibration.inputs,
            calibration.sample_prefixes,
            calibration.prefix_embeds,
            modality=calibration.modality,
            chart_extra=calibration.chart_extra,
        )
    geo_b = _extract_single_adapter_geometry(
        model_b,
        spec_b,
        map_b,
        calibration,
        cfg,
        lm_head=lm_head_b,
        lm_head_bias=lm_head_bias_b,
        apply_final_norm=apply_final_norm,
    )
    quant_notes: list[str] = []
    _collect_quant_note(model_a, "model_a", quant_notes)
    _collect_quant_note(model_b, "model_b", quant_notes)
    return _append_quant_notes(compare_extracted_geometries(geo_a, geo_b, config=cfg), quant_notes)
