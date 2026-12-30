"""Tests for Hugging Face / PEFT / NF4 adapter and CLI integration."""

from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import nn
from torch.autograd import forward_ad
from typer.testing import CliRunner

from manifolddiff import (
    HFModelSpec,
    diff_hf_models,
    load_extracted_geometry,
    save_extracted_geometry,
)
from manifolddiff.api import ExtractedGeometry
from manifolddiff.cli import app
from manifolddiff.hf_adapter import (
    _format_model_id,  # pyright: ignore[reportPrivateUsage]
    _has_quantized_modules,  # pyright: ignore[reportPrivateUsage]
    _HFContinuousAdapter,  # pyright: ignore[reportPrivateUsage]
    _load_cached_inputs,  # pyright: ignore[reportPrivateUsage]
    _save_cached_inputs,  # pyright: ignore[reportPrivateUsage]
    _validate_gguf_filename,  # pyright: ignore[reportPrivateUsage]
    discover_layers,
    extract_lm_head_bias,
    extract_lm_head_weight,
    load_hf_model,
)
from manifolddiff.io.safe_loader import SafeLoadPolicy, UnsafeCheckpointError

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from manifolddiff.io.schema import DiffReport

_make_dual = cast(
    "Callable[[torch.Tensor, torch.Tensor], torch.Tensor]",
    getattr(forward_ad, "make_dual"),  # noqa: B009
)
_unpack_dual = cast(
    "Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor | None]]",
    getattr(forward_ad, "unpack_dual"),  # noqa: B009
)

_runner = CliRunner()


class _FakeTransformerBlock(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 2)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model * 2, d_model)
        with torch.no_grad():
            self.fc1.weight.normal_(0.0, 0.25, generator=gen)
            self.fc1.bias.zero_()
            self.fc2.weight.normal_(0.0, 0.25, generator=gen)
            self.fc2.bias.zero_()

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, None]:
        out = hidden_states + 0.3 * self.fc2(self.act(self.fc1(self.norm(hidden_states))))
        return (out, None)


class _FakeQwenBackbone(nn.Module):
    def __init__(self, d_model: int, num_layers: int, seed: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_FakeTransformerBlock(d_model, seed + idx) for idx in range(num_layers)]
        )

    def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
        h = inputs_embeds
        for layer in self.layers:
            h, _ = layer(h)
        return h


class _FakeCausalLM(nn.Module):
    """Duck-typed HF CausalLM exposing model.layers.*, inputs_embeds, and get_output_embeddings."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        d_model: int = 16,
        vocab_size: int = 64,
        num_layers: int = 6,
        seed: int = 1,
        use_get_output_embeddings: bool = True,
        is_loaded_in_4bit: bool = False,
    ) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 500)
        self.config = SimpleNamespace(
            hidden_size=d_model,
            vocab_size=vocab_size,
            architectures=["Qwen2ForCausalLM"],
        )
        self.model = _FakeQwenBackbone(d_model, num_layers, seed)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        with torch.no_grad():
            self.lm_head.weight.normal_(0.0, 0.2, generator=gen)
        self._use_getter = use_get_output_embeddings
        self.is_loaded_in_4bit = is_loaded_in_4bit

    def get_output_embeddings(self) -> nn.Module | None:
        return self.lm_head if self._use_getter else None

    def forward(
        self,
        inputs_embeds: torch.Tensor | None = None,
        *,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = use_cache
        if inputs_embeds is None:
            msg = "inputs_embeds is required"
            raise ValueError(msg)
        hidden = self.model(inputs_embeds)
        return SimpleNamespace(logits=self.lm_head(hidden), last_hidden_state=hidden)


class _FakeViTLayer(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.proj.weight.normal_(0.0, 0.25, generator=gen)
            self.proj.bias.zero_()

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor]:
        return (x + 0.2 * torch.tanh(self.proj(x)),)


class _FakeViTEncoder(nn.Module):
    def __init__(self, num_layers: int, seed: int) -> None:
        super().__init__()
        self.layer = nn.ModuleList([_FakeViTLayer(12, seed + idx) for idx in range(num_layers)])


class _FakeViTModel(nn.Module):
    """Duck-typed HF ViT/DINOv2 exposing encoder.layer.* and taking pixel_values."""

    def __init__(self, image_size: int = 16, num_layers: int = 6, seed: int = 10) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=image_size, num_channels=3)
        self.patch_embed = nn.Conv2d(3, 12, kernel_size=4, stride=4)
        self.encoder = _FakeViTEncoder(num_layers, seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)
        for blk in self.encoder.layer:
            out = cast("tuple[torch.Tensor]", blk(h))
            h = out[0]
        return SimpleNamespace(last_hidden_state=h)


class _FakeConvNeXtEncoder(nn.Module):
    def __init__(self, num_stages: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        stages: list[nn.Module] = []
        for _ in range(num_stages):
            dw = nn.Conv2d(8, 8, kernel_size=3, padding=1, groups=8)
            pw = nn.Conv2d(8, 8, kernel_size=1)
            with torch.no_grad():
                dw.weight.normal_(0.0, 0.25, generator=gen)
                pw.weight.normal_(0.0, 0.25, generator=gen)
            stages.append(nn.Sequential(dw, nn.GELU(), pw))
        self.stages = nn.ModuleList(stages)


class _FakeConvNeXtModel(nn.Module):
    """Duck-typed HF ConvNeXt exposing encoder.stages.* and taking pixel_values."""

    def __init__(self, image_size: int = 16, num_stages: int = 4, seed: int = 20) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=image_size, num_channels=3)
        self.stem = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.encoder = _FakeConvNeXtEncoder(num_stages, seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.stem(pixel_values)
        for stage in self.encoder.stages:
            delta = cast("torch.Tensor", stage(h))
            h = h + 0.2 * delta
        return SimpleNamespace(last_hidden_state=h)


def test_hf_model_spec_defaults_and_validation() -> None:
    spec = HFModelSpec(repo_or_path="Qwen/Qwen2.5-3B")
    assert spec.revision == "main"
    assert spec.lora_adapter is None
    assert spec.quantize_nf4 is False
    assert spec.dtype == "bfloat16"
    assert spec.policy == SafeLoadPolicy()

    with pytest.raises(ValueError, match="repo_or_path"):
        HFModelSpec(repo_or_path="   ")
    with pytest.raises(ValueError, match="revision"):
        HFModelSpec(repo_or_path="org/model", revision="")
    with pytest.raises(ValueError, match="lora_adapter"):
        HFModelSpec(repo_or_path="org/model", lora_adapter="  ")


def test_discover_layers_canonical_patterns_subsampling_and_fallback() -> None:
    # 1. model.layers.* with numerical ordering and even subsampling (24 -> 4)
    lm_deep = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=24, seed=1)
    discovered = discover_layers(lm_deep, max_layers=4)
    assert len(discovered) == 4
    assert discovered[0] == "model.layers.0"
    assert discovered[-1] == "model.layers.23"
    assert discovered == ["model.layers.0", "model.layers.8", "model.layers.15", "model.layers.23"]

    # 2. transformer.h.*
    gpt = nn.Module()
    transformer = nn.Module()
    transformer.h = nn.ModuleList([nn.Linear(4, 4) for _ in range(5)])
    gpt.transformer = transformer
    assert discover_layers(gpt, max_layers=12) == [f"transformer.h.{i}" for i in range(5)]

    # 3. encoder.layer.* and encoder.stages.*
    vit = _FakeViTModel(num_layers=6)
    assert discover_layers(vit, max_layers=3) == [
        "encoder.layer.0",
        "encoder.layer.2",
        "encoder.layer.5",
    ]
    conv = _FakeConvNeXtModel(num_stages=4)
    assert discover_layers(conv, max_layers=8) == [f"encoder.stages.{i}" for i in range(4)]

    # 4. blocks.*
    blk_net = nn.Module()
    blk_net.blocks = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
    assert discover_layers(blk_net, max_layers=12) == ["blocks.0", "blocks.1", "blocks.2"]

    # 5. Fallback to nn.Linear / nn.Conv2d (excluding lm_head when other layers exist)
    mlp = nn.Module()
    mlp.fc1 = nn.Linear(4, 8)
    mlp.fc2 = nn.Linear(8, 8)
    mlp.lm_head = nn.Linear(8, 16)
    assert discover_layers(mlp, max_layers=12) == ["fc1", "fc2"]

    # 6. Validation errors
    with pytest.raises(ValueError, match="max_layers"):
        discover_layers(lm_deep, max_layers=0)
    with pytest.raises(ValueError, match="discover"):
        discover_layers(nn.Module(), max_layers=4)


def test_extract_lm_head_weight_non_mutating_and_variants() -> None:
    lm_via_getter = _FakeCausalLM(d_model=12, vocab_size=40, use_get_output_embeddings=True)
    w_before = lm_via_getter.lm_head.weight.detach().clone()
    extracted = extract_lm_head_weight(lm_via_getter)
    assert extracted is not None
    assert extracted.shape == (40, 12)
    assert torch.equal(extracted, w_before)
    assert torch.equal(lm_via_getter.lm_head.weight, w_before)

    lm_via_attr = _FakeCausalLM(d_model=12, vocab_size=40, use_get_output_embeddings=False)
    extracted_attr = extract_lm_head_weight(lm_via_attr)
    assert extracted_attr is not None
    assert extracted_attr.shape == (40, 12)

    vit = _FakeViTModel()
    assert extract_lm_head_weight(vit) is None


def test_load_hf_model_enforces_policy_and_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unsafe_spec = HFModelSpec(
        repo_or_path="org/model",
        policy=SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=False),
    )
    with pytest.raises(UnsafeCheckpointError, match="use_safetensors"):
        load_hf_model(unsafe_spec)

    real_import = importlib.import_module

    def _missing_transformers(name: str, package: str | None = None) -> object:
        if name == "transformers":
            raise ModuleNotFoundError(name)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _missing_transformers)
    with pytest.raises(ImportError, match="uv sync --extra hf --extra quant"):
        load_hf_model(HFModelSpec(repo_or_path="org/model"))


def test_load_hf_model_passes_safe_kwargs_peft_and_nf4(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module
    recorded_calls: list[dict[str, object]] = []
    fake_lm = _FakeCausalLM(d_model=8, vocab_size=16, num_layers=2)

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> SimpleNamespace:
            recorded_calls.append({"fn": "AutoConfig", "repo": repo, "kwargs": kwargs})
            return SimpleNamespace(architectures=["Qwen2ForCausalLM"], vocab_size=16)

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> nn.Module:
            recorded_calls.append({"fn": "AutoModelForCausalLM", "repo": repo, "kwargs": kwargs})
            return fake_lm

    class _FakeBnBConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(base: nn.Module, adapter_id: str, **kwargs: object) -> nn.Module:
            recorded_calls.append({"fn": "PeftModel", "adapter_id": adapter_id, "kwargs": kwargs})
            return base

    fake_transformers = SimpleNamespace(
        AutoConfig=_FakeAutoConfig,
        AutoModelForCausalLM=_FakeAutoModelForCausalLM,
        AutoModel=_FakeAutoModelForCausalLM,
        BitsAndBytesConfig=_FakeBnBConfig,
    )
    fake_peft = SimpleNamespace(PeftModel=_FakePeftModel)
    fake_bnb = SimpleNamespace(__version__="0.44.0")
    fake_registry: dict[str, object] = {
        "transformers": fake_transformers,
        "peft": fake_peft,
        "bitsandbytes": fake_bnb,
    }

    def _fake_import_all(name: str, package: str | None = None) -> object:
        if name in fake_registry:
            return fake_registry[name]
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import_all)

    spec_warn = HFModelSpec(
        repo_or_path="Qwen/Qwen2.5-3B",
        revision="rev1",
        lora_adapter="org/qwen-lora",
        quantize_nf4=True,
        dtype="float32",
        policy=SafeLoadPolicy(trust_remote_code=True),
    )
    with pytest.warns(UserWarning, match="trust_remote_code"):
        loaded = load_hf_model(spec_warn, task="auto", device="cpu")

    assert loaded is fake_lm
    causal_call = next(c for c in recorded_calls if c["fn"] == "AutoModelForCausalLM")
    assert isinstance(causal_call["kwargs"], dict)
    causal_kwargs = cast("dict[str, object]", causal_call["kwargs"])
    assert causal_kwargs["use_safetensors"] is True
    assert causal_kwargs["trust_remote_code"] is True
    assert causal_kwargs["revision"] == "rev1"
    quant_cfg = causal_kwargs["quantization_config"]
    assert isinstance(quant_cfg, _FakeBnBConfig)
    assert quant_cfg.kwargs["bnb_4bit_quant_type"] == "nf4"
    peft_call = next(c for c in recorded_calls if c["fn"] == "PeftModel")
    assert peft_call["adapter_id"] == "org/qwen-lora"
    peft_kwargs = cast("dict[str, object]", peft_call["kwargs"])
    assert peft_kwargs["use_safetensors"] is True


def test_diff_hf_models_statistical_and_nf4_central_fd_routing() -> None:
    model_a = _FakeCausalLM(d_model=16, vocab_size=64, num_layers=6, seed=10)
    model_b = _FakeCausalLM(d_model=16, vocab_size=64, num_layers=6, seed=99)

    def _loader(spec: HFModelSpec) -> nn.Module:
        return model_a if spec.repo_or_path == "Qwen/Base" else model_b

    spec_a = HFModelSpec(repo_or_path="Qwen/Base", dtype="float32")
    spec_b = HFModelSpec(repo_or_path="Qwen/NF4", quantize_nf4=True, dtype="float32")

    report = diff_hf_models(
        spec_a,
        spec_b,
        engine="auto",
        max_layers=3,
        probes=4,
        samples=4,
        seq_len=4,
        seed=42,
        model_loader=_loader,
    )
    assert report.provenance.engine == "statistical"
    assert report.provenance.ad_backend == "central_fd"
    assert len(report.layers) == 3
    assert [layer.layer_name for layer in report.layers] == [
        "model.layers.0",
        "model.layers.2",
        "model.layers.5",
    ]
    assert all(layer.ad_backend == "central_fd" for layer in report.layers)
    assert report.max_msa_distance() > 0.0

    # Identical models with non-quantized specs route to exact_dual_jvp and give ~0 distance
    spec_same = HFModelSpec(repo_or_path="Qwen/Base", dtype="float32")
    same_report = diff_hf_models(
        spec_a,
        spec_same,
        engine="auto",
        max_layers=2,
        probes=4,
        samples=4,
        seq_len=3,
        seed=42,
        model_loader=_loader,
    )
    assert same_report.provenance.engine == "statistical"
    assert same_report.provenance.ad_backend == "exact_dual_jvp"
    for layer in same_report.layers:
        assert layer.msa_distance == pytest.approx(0.0, abs=1e-5)


def test_diff_hf_models_vision_heterogeneous_continuous_auto() -> None:
    vit = _FakeViTModel(image_size=16, num_layers=6, seed=11)
    conv = _FakeConvNeXtModel(image_size=16, num_stages=4, seed=22)

    def _loader(spec: HFModelSpec) -> nn.Module:
        return vit if "dinov2" in spec.repo_or_path else conv

    report = diff_hf_models(
        HFModelSpec(repo_or_path="facebook/dinov2-base", dtype="float32"),
        HFModelSpec(repo_or_path="facebook/convnext-base-224", dtype="float32"),
        engine="auto",
        max_layers=4,
        probes=4,
        samples=4,
        seed=7,
        study_id="vision-vit-vs-convnext",
        model_loader=_loader,
    )
    assert report.study_id == "vision-vit-vs-convnext"
    assert report.provenance.engine == "continuous"
    assert len(report.layers) == 4
    assert report.max_msa_distance() > 0.0


def test_diff_hf_models_rejects_unsafe_policy_even_with_custom_loader() -> None:
    lm = _FakeCausalLM(d_model=8, vocab_size=16, num_layers=2)
    unsafe = HFModelSpec(
        repo_or_path="org/unsafe",
        policy=SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=False),
    )

    def _return_lm(_spec: HFModelSpec) -> nn.Module:
        return lm

    with pytest.raises(UnsafeCheckpointError, match="use_safetensors"):
        diff_hf_models(
            unsafe,
            HFModelSpec(repo_or_path="org/safe"),
            probes=2,
            samples=2,
            model_loader=_return_lm,
        )


def test_cli_diff_hf_models_flags_and_error_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Missing model_b when only model_a is given fails cleanly with exit code 1
    res_one = _runner.invoke(app, ["diff", "org/model-a"])
    assert res_one.exit_code == 1

    # 2. Missing transformers extra produces clear actionable error & exit code 1
    def _raise_import_error(*_args: object, **_kwargs: object) -> object:
        msg = (
            "Loading Hugging Face models requires optional extras: uv sync --extra hf --extra quant"
        )
        raise ImportError(msg)

    monkeypatch.setattr("manifolddiff.cli.diff_hf_models", _raise_import_error)
    res_missing = _runner.invoke(
        app,
        [
            "diff",
            "Qwen/Qwen2.5-3B",
            "Qwen/Qwen2.5-3B-Instruct",
            "--engine",
            "statistical",
            "--quantize-b",
            "nf4",
            "--lora-b",
            "org/lora",
            "--layers",
            "model.layers.0,model.layers.1",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert res_missing.exit_code == 1
    assert "uv sync --extra hf --extra quant" in " ".join(res_missing.output.split())

    # 3. Real CLI invocation with patched diff_hf_models writing Parquet + HTML
    lm_a = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=1)
    lm_b = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=2)
    captured_specs: list[tuple[HFModelSpec, HFModelSpec, list[str] | None]] = []

    def _run_with_fake_loader(  # noqa: PLR0913
        spec_a: HFModelSpec,
        spec_b: HFModelSpec,
        *,
        engine: str = "auto",
        layer_names: list[str] | None = None,
        probes: int = 8,
        samples: int = 16,
        seed: int = 42,
        damping_eps: float = 1e-5,
        baselines: str = "all",
        apply_final_norm: bool = True,
        sequential: bool = False,
        prompts_file: Path | None = None,
        cache_model_a: Path | None = None,
    ) -> DiffReport:
        captured_specs.append((spec_a, spec_b, layer_names))
        resolved = (
            "continuous"
            if engine == "continuous"
            else "statistical"
            if engine == "statistical"
            else "auto"
        )
        resolved_baselines = (
            "none" if baselines == "none" else "cka" if baselines == "cka" else "all"
        )

        def _pick_lm(spec: HFModelSpec) -> nn.Module:
            return lm_a if spec.repo_or_path == "Qwen/A" else lm_b

        return diff_hf_models(
            spec_a,
            spec_b,
            engine=resolved,
            layer_names=layer_names,
            probes=probes,
            samples=samples,
            seed=seed,
            damping_eps=damping_eps,
            baselines=resolved_baselines,
            apply_final_norm=apply_final_norm,
            sequential=sequential,
            prompts_file=prompts_file,
            cache_model_a=cache_model_a,
            model_loader=_pick_lm,
        )

    monkeypatch.setattr("manifolddiff.cli.diff_hf_models", _run_with_fake_loader)
    out_dir = tmp_path / "hf-cli-out"
    res_ok = _runner.invoke(
        app,
        [
            "diff",
            "Qwen/A",
            "Qwen/B",
            "--engine",
            "auto",
            "--quantize-b",
            "nf4",
            "--lora-b",
            "org/lora-b",
            "--layers",
            "model.layers.0,model.layers.1",
            "--allow-unsafe-pickle",
            "--trust-remote-code",
            "--probes",
            "2",
            "--samples",
            "2",
            "--out",
            str(out_dir),
            "--html",
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert (out_dir / "layers.parquet").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "report.html").is_file()
    assert len(captured_specs) == 1
    spec_a_seen, spec_b_seen, layers_seen = captured_specs[0]
    assert spec_a_seen.repo_or_path == "Qwen/A"
    assert spec_a_seen.policy.allow_unsafe_pickle is True
    assert spec_a_seen.policy.trust_remote_code is True
    assert spec_a_seen.policy.use_safetensors is False
    assert spec_b_seen.quantize_nf4 is True
    assert spec_b_seen.lora_adapter == "org/lora-b"
    assert layers_seen == ["model.layers.0", "model.layers.1"]


def test_hf_adapter_extracts_lm_head_bias_and_resolves_peft_layers() -> None:
    base = _FakeCausalLM(d_model=10, vocab_size=32, num_layers=3, seed=5)
    base.lm_head = nn.Linear(10, 32, bias=True)
    with torch.no_grad():
        base.lm_head.bias.fill_(0.25)

    extracted_bias = extract_lm_head_bias(base)
    assert extracted_bias is not None
    assert extracted_bias.shape == (32,)
    assert torch.allclose(extracted_bias, torch.full((32,), 0.25))

    # Wrap model_b in a PeftModel-like base_model.model hierarchy
    class _FakePeftWrapper(nn.Module):
        def __init__(self, inner: _FakeCausalLM) -> None:
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = inner

        def get_base_model(self) -> nn.Module:
            return cast("nn.Module", self.base_model.model)

        def forward(
            self,
            inputs_embeds: torch.Tensor | None = None,
            *,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            inner = cast("_FakeCausalLM", self.base_model.model)
            return inner(inputs_embeds=inputs_embeds, use_cache=use_cache)

    inner_b = _FakeCausalLM(d_model=10, vocab_size=32, num_layers=3, seed=9)
    inner_b.lm_head = nn.Linear(10, 32, bias=True)
    peft_like = _FakePeftWrapper(inner_b)

    def _loader(spec: HFModelSpec) -> nn.Module:
        return peft_like if spec.lora_adapter else base

    # Explicit --layers without base_model.model. prefix must resolve cleanly
    rep_explicit = diff_hf_models(
        HFModelSpec(repo_or_path="Qwen/Base", dtype="float32"),
        HFModelSpec(repo_or_path="Qwen/Base", lora_adapter="org/lora", dtype="float32"),
        engine="statistical",
        layer_names=["model.layers.0", "model.layers.2"],
        probes=4,
        samples=3,
        seq_len=600,  # > 512 verifies seq_len forwarding to AD dispatcher -> central_fd
        seed=42,
        model_loader=_loader,
    )
    assert [layer.layer_name for layer in rep_explicit.layers] == [
        "model.layers.0",
        "model.layers.2",
    ]
    assert rep_explicit.provenance.ad_backend == "central_fd"

    # Auto-discovery aligns base_model.model.* cleanly without stage_0 mismatches
    rep_auto = diff_hf_models(
        HFModelSpec(repo_or_path="Qwen/Base", dtype="float32"),
        HFModelSpec(repo_or_path="Qwen/Base", lora_adapter="org/lora", dtype="float32"),
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=8,
        seed=42,
        model_loader=_loader,
    )
    assert [layer.layer_name for layer in rep_auto.layers] == ["model.layers.0", "model.layers.2"]


def test_statistical_mode_applies_final_norm_and_blocks_reentrant_hook() -> None:
    class _ScaledBlock(nn.Module):
        def __init__(self, d_model: int, seed: int) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(seed)
            self.proj = nn.Linear(d_model, d_model, bias=False)
            with torch.no_grad():
                self.proj.weight.normal_(0.0, 0.25, generator=gen)

        def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
            return (100.0 * (h + 0.3 * torch.tanh(self.proj(h))), None)

    class _NormedBackbone(nn.Module):
        def __init__(self, d_model: int, seed: int) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(seed + 100)
            self.layers = nn.ModuleList([_ScaledBlock(d_model, seed)])
            self.post_shift = nn.Parameter(
                torch.randn(1, 1, d_model, generator=gen) * 50.0, requires_grad=False
            )
            self.norm = nn.RMSNorm(d_model)

        def forward(self, inputs_embeds: torch.Tensor) -> torch.Tensor:
            h, _ = self.layers[0](inputs_embeds)
            return self.norm(h + self.post_shift)

    class _NormedCausalLM(nn.Module):
        def __init__(self, d_model: int = 16, vocab_size: int = 64, seed: int = 7) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(seed + 500)
            self.config = SimpleNamespace(
                hidden_size=d_model,
                vocab_size=vocab_size,
                architectures=["Qwen2ForCausalLM"],
            )
            self.model = _NormedBackbone(d_model, seed)
            self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.normal_(0.0, 0.5, generator=gen)

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

        def forward(
            self,
            inputs_embeds: torch.Tensor | None = None,
            *,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            _ = use_cache
            assert inputs_embeds is not None
            hidden = self.model(inputs_embeds)
            return SimpleNamespace(logits=self.lm_head(hidden), last_hidden_state=hidden)

    lm_a = _NormedCausalLM(seed=7)
    lm_b = _NormedCausalLM(seed=19)

    def _loader(spec: HFModelSpec) -> nn.Module:
        return lm_a if spec.repo_or_path == "Qwen/NormA" else lm_b

    # 1. Verify diff_hf_models applies final RMSNorm by default so saturated 100*h stays
    # well-conditioned (non-degenerate, cond_a < 1e4) while model.norm is not double-normed.
    report = diff_hf_models(
        HFModelSpec(repo_or_path="Qwen/NormA", dtype="float32"),
        HFModelSpec(repo_or_path="Qwen/NormB", dtype="float32"),
        engine="statistical",
        layer_names=["model.layers.0", "model.norm"],
        probes=4,
        samples=4,
        seq_len=4,
        seed=42,
        apply_final_norm=True,
        model_loader=_loader,
    )
    by_name = {layer.layer_name: layer for layer in report.layers}
    assert by_name["model.layers.0"].degenerate_flag is False
    assert by_name["model.layers.0"].cond_a < 1e4
    assert by_name["model.norm"].degenerate_flag is False
    assert by_name["model.norm"].cond_a < 1e4

    # 2. Verify adapter hook re-entrancy guard: model.layers.0 applying model.norm must NOT
    # invoke or overwrite model.norm's tap module.
    adapter = _HFContinuousAdapter(
        lm_a,
        layer_map=[("model.layers.0", "model.layers.0"), ("model.norm", "model.norm")],
        modality="causal-lm",
        reduce_last_token=True,
        apply_final_norm=True,
        final_norm=lm_a.model.norm,
    )
    registered_names = {
        name for name, _mod in cast("Iterable[tuple[str, nn.Module]]", adapter.named_modules())
    }
    assert "_final_norm" not in registered_names
    assert "_final_norm_ref" not in registered_names
    assert list(adapter.parameters()) == []
    assert list(adapter.state_dict().keys()) == []
    norm_tap = adapter.get_submodule("model.norm")
    layer0_tap = adapter.get_submodule("model.layers.0")
    norm_calls: list[torch.Tensor] = []
    layer0_calls: list[torch.Tensor] = []
    h_norm = norm_tap.register_forward_hook(
        lambda _m, _inp, out: norm_calls.append(cast("torch.Tensor", out).detach().clone())
    )
    h_l0 = layer0_tap.register_forward_hook(
        lambda _m, _inp, out: layer0_calls.append(cast("torch.Tensor", out).detach().clone())
    )
    try:
        x = torch.randn(2, 16, generator=torch.Generator().manual_seed(99))
        with torch.no_grad():
            _ = adapter(x)
            raw_l0, _ = lm_a.model.layers[0](x.unsqueeze(1))
            expected_l0 = lm_a.model.norm(raw_l0[:, -1, :])
            expected_norm = lm_a.model.norm(raw_l0[:, -1, :] + lm_a.model.post_shift[:, -1, :])
    finally:
        h_norm.remove()
        h_l0.remove()

    assert len(layer0_calls) == 1
    assert torch.allclose(layer0_calls[0], expected_l0, atol=1e-5)
    assert len(norm_calls) == 1
    assert torch.allclose(norm_calls[0], expected_norm, atol=1e-5)


def test_per_sample_variable_length_prefixes_perturb_last_token_only() -> None:
    d_model = 8
    gen = torch.Generator().manual_seed(2026)

    class _SpyCausalLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(d_model, d_model)
            self.recorded_embeds: list[tuple[torch.Tensor, torch.Tensor | None]] = []

        def forward(
            self,
            inputs_embeds: torch.Tensor | None = None,
            *,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            _ = use_cache
            assert inputs_embeds is not None
            primal, tangent = _unpack_dual(inputs_embeds)
            self.recorded_embeds.append(
                (
                    primal.detach().clone(),
                    None if tangent is None else tangent.detach().clone(),
                )
            )
            h = self.proj(inputs_embeds)
            return SimpleNamespace(last_hidden_state=h)

    spy = _SpyCausalLM()
    prefixes = [
        torch.randn(2, d_model, generator=gen),
        torch.randn(5, d_model, generator=gen),
        torch.empty(0, d_model),
    ]
    adapter = _HFContinuousAdapter(
        spy,
        layer_map=[("proj", "proj")],
        modality="causal-lm",
        reduce_last_token=True,
        sample_prefixes=prefixes,
    )

    last_tokens = torch.randn(3, d_model, generator=gen)
    delta = torch.randn(1, d_model, generator=gen) * 0.05

    with pytest.raises(IndexError, match="sample_idx"), adapter.sample_context(3):
        pass

    for idx, prefix in enumerate(prefixes):
        spy.recorded_embeds.clear()
        x = last_tokens[idx : idx + 1]
        with adapter.sample_context(idx):
            # 1. Forward-mode dual perturbation: prefix carries zero tangent; last token matches.
            with forward_ad.dual_level():
                dual_in = _make_dual(x, delta)
                _ = adapter(dual_in)
            primal_dual, tan_dual = spy.recorded_embeds[-1]
            assert primal_dual.shape == (1, prefix.shape[0] + 1, d_model)
            assert torch.allclose(primal_dual[:, -1, :], x)
            assert tan_dual is not None
            assert torch.allclose(tan_dual[:, -1, :], delta)
            if prefix.shape[0] > 0:
                assert torch.equal(primal_dual[:, :-1, :], prefix.unsqueeze(0))
                assert torch.equal(tan_dual[:, :-1, :], torch.zeros_like(prefix.unsqueeze(0)))

            # 2. Finite-difference perturbation: prefix stays bit-identical across +/- delta.
            with torch.no_grad():
                _ = adapter(x + delta)
                _ = adapter(x - delta)
            pos_primal, _ = spy.recorded_embeds[-2]
            neg_primal, _ = spy.recorded_embeds[-1]
            if prefix.shape[0] > 0:
                assert torch.equal(pos_primal[:, :-1, :], prefix.unsqueeze(0))
                assert torch.equal(neg_primal[:, :-1, :], prefix.unsqueeze(0))
            assert torch.allclose(pos_primal[:, -1, :] - neg_primal[:, -1, :], 2.0 * delta)


def test_diff_hf_models_sequential_and_cache_reuse(tmp_path: Path) -> None:
    model_a = _FakeCausalLM(d_model=12, vocab_size=48, num_layers=4, seed=3)
    model_b = _FakeCausalLM(d_model=12, vocab_size=48, num_layers=4, seed=8)
    load_calls: list[str] = []

    def _loader(spec: HFModelSpec) -> nn.Module:
        load_calls.append(spec.repo_or_path)
        return model_a if spec.repo_or_path == "Qwen/A" else model_b

    spec_a = HFModelSpec(repo_or_path="Qwen/A", dtype="float32")
    spec_b = HFModelSpec(repo_or_path="Qwen/B", dtype="float32")

    ref = diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=11,
        model_loader=_loader,
    )
    cache_file = tmp_path / "qwen_a.npz"
    load_calls.clear()
    seq_first = diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=11,
        sequential=True,
        cache_model_a=cache_file,
        model_loader=_loader,
    )
    assert load_calls == ["Qwen/A", "Qwen/B"]
    assert cache_file.is_file()

    load_calls.clear()
    seq_cached = diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=11,
        sequential=True,
        cache_model_a=cache_file,
        model_loader=_loader,
    )
    assert load_calls == ["Qwen/B"]
    for layer_ref, layer_first, layer_cached in zip(
        ref.layers, seq_first.layers, seq_cached.layers, strict=True
    ):
        assert layer_first.msa_distance == pytest.approx(layer_ref.msa_distance, abs=1e-10)
        assert layer_cached.msa_distance == pytest.approx(layer_ref.msa_distance, abs=1e-10)


def test_cli_new_v030_flags_forwarded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lm_a = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=1)
    lm_b = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=2)
    seen_kwargs: dict[str, object] = {}

    def _pick(spec: HFModelSpec) -> nn.Module:
        return lm_a if spec.repo_or_path == "Qwen/A" else lm_b

    def _fake_diff(
        spec_a: HFModelSpec,
        spec_b: HFModelSpec,
        **kwargs: object,
    ) -> DiffReport:
        seen_kwargs.update(kwargs)
        return diff_hf_models(
            spec_a,
            spec_b,
            engine="statistical",
            probes=2,
            samples=2,
            model_loader=_pick,
        )

    prompts_path = tmp_path / "p.txt"
    prompts_path.write_text("Prompt one.\n\nPrompt two.\n", encoding="utf-8")
    cache_path = tmp_path / "a.npz"
    monkeypatch.setattr("manifolddiff.cli.diff_hf_models", _fake_diff)
    res = _runner.invoke(
        app,
        [
            "diff",
            "Qwen/A",
            "Qwen/B",
            "--sequential",
            "--prompts-file",
            str(prompts_path),
            "--cache-model-a",
            str(cache_path),
            "--no-apply-final-norm",
            "--probes",
            "2",
            "--samples",
            "2",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert seen_kwargs["sequential"] is True
    assert seen_kwargs["prompts_file"] == prompts_path
    assert seen_kwargs["cache_model_a"] == cache_path
    assert seen_kwargs["apply_final_norm"] is False


def test_cache_model_a_remaps_peft_and_cross_arch_layers(tmp_path: Path) -> None:
    # 1. Cross-architecture cache reuse: ViT (6 encoder.layer.*) -> ConvNeXt (4 encoder.stages.*)
    vit = _FakeViTModel(image_size=16, num_layers=6, seed=11)
    conv = _FakeConvNeXtModel(image_size=16, num_stages=4, seed=22)
    load_calls: list[str] = []

    def _vision_loader(spec: HFModelSpec) -> nn.Module:
        load_calls.append(spec.repo_or_path)
        return vit if "dinov2" in spec.repo_or_path else conv

    spec_vit = HFModelSpec(repo_or_path="facebook/dinov2-base", dtype="float32")
    spec_conv = HFModelSpec(repo_or_path="facebook/convnext-base-224", dtype="float32")
    ref_cross = diff_hf_models(
        spec_vit,
        spec_conv,
        engine="auto",
        max_layers=4,
        probes=4,
        samples=3,
        seed=7,
        model_loader=_vision_loader,
    )
    vit_cache = tmp_path / "vit_a.npz"
    load_calls.clear()
    _ = diff_hf_models(
        spec_vit,
        spec_vit,
        engine="auto",
        max_layers=6,
        probes=4,
        samples=3,
        seed=7,
        sequential=True,
        cache_model_a=vit_cache,
        model_loader=_vision_loader,
    )
    assert vit_cache.is_file()

    load_calls.clear()
    cached_cross = diff_hf_models(
        spec_vit,
        spec_conv,
        engine="auto",
        max_layers=4,
        probes=4,
        samples=3,
        seed=7,
        sequential=True,
        cache_model_a=vit_cache,
        model_loader=_vision_loader,
    )
    assert load_calls == ["facebook/convnext-base-224"]
    assert [layer.layer_name for layer in cached_cross.layers] == [
        layer.layer_name for layer in ref_cross.layers
    ]
    for ref_layer, cached_layer in zip(ref_cross.layers, cached_cross.layers, strict=True):
        assert cached_layer.msa_distance == pytest.approx(ref_layer.msa_distance, abs=1e-10)

    # 2. PEFT base_model.model.* remapping with cached Model A and layer_names=None
    base = _FakeCausalLM(d_model=10, vocab_size=32, num_layers=3, seed=5)

    class _PeftLike(nn.Module):
        def __init__(self, inner: _FakeCausalLM) -> None:
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = inner

        def get_base_model(self) -> nn.Module:
            return cast("nn.Module", self.base_model.model)

        def forward(
            self,
            inputs_embeds: torch.Tensor | None = None,
            *,
            use_cache: bool = False,
        ) -> SimpleNamespace:
            return cast("_FakeCausalLM", self.base_model.model)(
                inputs_embeds=inputs_embeds, use_cache=use_cache
            )

    peft_b = _PeftLike(_FakeCausalLM(d_model=10, vocab_size=32, num_layers=3, seed=9))

    def _peft_loader(spec: HFModelSpec) -> nn.Module:
        load_calls.append(spec.repo_or_path)
        return peft_b if spec.lora_adapter else base

    spec_base = HFModelSpec(repo_or_path="Qwen/Base", dtype="float32")
    spec_peft = HFModelSpec(repo_or_path="Qwen/Base", lora_adapter="org/lora", dtype="float32")
    peft_cache = tmp_path / "base_a.npz"
    load_calls.clear()
    _ = diff_hf_models(
        spec_base,
        spec_base,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=13,
        sequential=True,
        cache_model_a=peft_cache,
        model_loader=_peft_loader,
    )
    load_calls.clear()
    cached_peft = diff_hf_models(
        spec_base,
        spec_peft,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=13,
        sequential=True,
        cache_model_a=peft_cache,
        model_loader=_peft_loader,
    )
    assert load_calls == ["Qwen/Base"]
    assert [layer.layer_name for layer in cached_peft.layers] == [
        "model.layers.0",
        "model.layers.2",
    ]


def test_cache_model_a_bfloat16_preserves_dtype_and_parity(tmp_path: Path) -> None:
    model_a = _FakeCausalLM(d_model=16, vocab_size=64, num_layers=3, seed=4).to(torch.bfloat16)
    model_b = _FakeCausalLM(
        d_model=16,
        vocab_size=64,
        num_layers=3,
        seed=9,
        is_loaded_in_4bit=True,
    ).to(torch.bfloat16)
    load_calls: list[str] = []

    def _loader(spec: HFModelSpec) -> nn.Module:
        load_calls.append(spec.repo_or_path)
        return model_a if spec.repo_or_path == "Qwen/BF16-A" else model_b

    spec_a = HFModelSpec(repo_or_path="Qwen/BF16-A", dtype="bfloat16")
    spec_b = HFModelSpec(repo_or_path="Qwen/BF16-B", quantize_nf4=True, dtype="bfloat16")

    fresh = diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=21,
        model_loader=_loader,
    )
    cache_file = tmp_path / "bf16_a.npz"
    load_calls.clear()
    first = diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=21,
        sequential=True,
        cache_model_a=cache_file,
        model_loader=_loader,
    )
    assert load_calls == ["Qwen/BF16-A", "Qwen/BF16-B"]

    inputs_cache = tmp_path / "bf16_a.inputs.npz"
    reloaded_inputs, _, reloaded_prefix, _, _ = _load_cached_inputs(inputs_cache)
    assert reloaded_inputs.dtype == torch.bfloat16
    assert reloaded_prefix is not None
    assert reloaded_prefix.dtype == torch.bfloat16

    load_calls.clear()
    cached = diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        max_layers=2,
        probes=4,
        samples=3,
        seq_len=4,
        seed=21,
        sequential=True,
        cache_model_a=cache_file,
        model_loader=_loader,
    )
    assert load_calls == ["Qwen/BF16-B"]
    assert cached.provenance.dtype == "torch.bfloat16"
    assert cached.provenance.ad_backend == "central_fd"
    for layer_fresh, layer_first, layer_cached in zip(
        fresh.layers, first.layers, cached.layers, strict=True
    ):
        assert layer_first.msa_distance == pytest.approx(layer_fresh.msa_distance, abs=1e-10)
        assert layer_cached.msa_distance == pytest.approx(layer_fresh.msa_distance, abs=1e-10)
        assert layer_cached.cond_a == pytest.approx(layer_fresh.cond_a, abs=1e-10)
        assert layer_cached.cond_b == pytest.approx(layer_fresh.cond_b, abs=1e-10)

    # Also verify save_extracted_geometry / load_extracted_geometry and sample_prefixes bf16.
    sample_pref_file = tmp_path / "pref.inputs.npz"
    _save_cached_inputs(
        sample_pref_file,
        torch.randn(2, 8, dtype=torch.bfloat16),
        [torch.randn(3, 8, dtype=torch.bfloat16), torch.randn(1, 8, dtype=torch.bfloat16)],
        None,
        modality="causal-lm",
        chart_extra=None,
    )
    inp_r, prefs_r, _, _, _ = _load_cached_inputs(sample_pref_file)
    assert inp_r.dtype == torch.bfloat16
    assert prefs_r is not None
    assert [p.dtype for p in prefs_r] == [torch.bfloat16, torch.bfloat16]

    bf16_geo = ExtractedGeometry(
        device="cuda:0",
        dtype="torch.bfloat16",
        chart_fingerprint="a" * 64,
        pullbacks={"l0": torch.eye(2, dtype=torch.float64).unsqueeze(0).repeat(2, 1, 1)},
        activations={"l0": torch.randn(2, 8, dtype=torch.bfloat16)},
        ad_backends={"l0": "central_fd"},
        model_id="bf16-a",
        model_revision="main",
    )
    saved_geo = save_extracted_geometry(bf16_geo, tmp_path / "geo_bf16.npz")
    loaded_geo = load_extracted_geometry(saved_geo)
    assert loaded_geo.activations["l0"].dtype == torch.bfloat16
    assert torch.equal(loaded_geo.activations["l0"], bf16_geo.activations["l0"])


@pytest.mark.parametrize(
    "bad_gguf",
    [
        "../evil.gguf",
        "/abs.gguf",
        "http://x.gguf",
        "sub\\evil.gguf",
        "bad\x00.gguf",
        "model.bin",
    ],
)
def test_gguf_file_traversal_and_conflict_validation(bad_gguf: str) -> None:
    with pytest.raises(ValueError, match=r"gguf|GGUF"):
        _validate_gguf_filename(bad_gguf)
    with pytest.raises(ValueError, match=r"gguf|GGUF"):
        HFModelSpec(repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF", gguf_file=bad_gguf)

    with pytest.raises(ValueError, match=r"NF4|nf4"):
        HFModelSpec(
            repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF",
            gguf_file="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            quantize_nf4=True,
        )
    with pytest.raises(ValueError, match=r"NF4|nf4"):
        HFModelSpec(
            repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF",
            gguf_file="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            quantize_mode="nf4",
        )
    with pytest.raises(ValueError, match="auto-prequant"):
        HFModelSpec(
            repo_or_path="org/model",
            quantize_nf4=True,
            quantize_mode="auto-prequant",
        )


def test_format_model_id_gguf_disambiguation_and_spec_fields() -> None:
    spec_q4 = HFModelSpec(
        repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF",
        gguf_file="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        dtype="auto",
        device_map="cpu",
    )
    spec_q2 = HFModelSpec(
        repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF",
        gguf_file="Q2_K/Qwen2.5-7B-Instruct-Q2_K.gguf",
        quantize_mode="auto-prequant",
    )
    spec_q8 = HFModelSpec(
        repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF",
        gguf_file="Q8_0/Qwen2.5-7B-Instruct-Q8_0.gguf",
        quantize_mode="auto-prequant",
    )
    assert spec_q4.dtype == "auto"
    assert spec_q4.device_map == "cpu"
    assert spec_q4.quantize_mode == "none"
    assert spec_q2.quantize_mode == "auto-prequant"
    id_q4 = _format_model_id(spec_q4)
    id_q2 = _format_model_id(spec_q2)
    assert id_q4 != id_q2
    assert id_q4 == "bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q4_K_M"
    assert id_q2 == "bartowski/Qwen2.5-7B-Instruct-GGUF:Qwen2.5-7B-Instruct-Q2_K"

    def _pick_lm(_s: HFModelSpec) -> nn.Module:
        return lm

    # Same repo with distinct gguf_file produces distinct study_id even when >120 chars
    lm = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=1)
    rep = diff_hf_models(
        spec_q4,
        spec_q2,
        engine="statistical",
        probes=2,
        samples=2,
        seq_len=2,
        model_loader=_pick_lm,
    )
    rep_q8 = diff_hf_models(
        spec_q4,
        spec_q8,
        engine="statistical",
        probes=2,
        samples=2,
        seq_len=2,
        model_loader=_pick_lm,
    )
    assert rep.provenance.model_a_id == id_q4
    assert rep.provenance.model_b_id == id_q2
    assert rep.provenance.ad_backend == "exact_dual_jvp"
    assert len(rep.study_id) <= 120
    assert len(rep_q8.study_id) <= 120
    assert rep.study_id != rep_q8.study_id


def test_load_hf_model_gguf_omits_safetensors_and_forces_bf16_on_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module
    recorded: list[dict[str, object]] = []

    class _RecordingLM(_FakeCausalLM):
        def __init__(self) -> None:
            super().__init__(d_model=8, vocab_size=16, num_layers=2)
            self.to_calls = 0

        def to(self, *_args: object, **_kwargs: object) -> _RecordingLM:
            self.to_calls += 1
            return self

    fake_lm = _RecordingLM()

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> SimpleNamespace:
            recorded.append({"fn": "AutoConfig", "repo": repo, "kwargs": kwargs})
            return SimpleNamespace(architectures=["Qwen2ForCausalLM"], vocab_size=16)

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> nn.Module:
            recorded.append({"fn": "AutoModelForCausalLM", "repo": repo, "kwargs": kwargs})
            return fake_lm

    fake_registry: dict[str, object] = {
        "transformers": SimpleNamespace(
            AutoConfig=_FakeAutoConfig,
            AutoModelForCausalLM=_FakeAutoModelForCausalLM,
            AutoModel=_FakeAutoModelForCausalLM,
        ),
        "gguf": SimpleNamespace(__version__="0.14.0"),
    }

    def _fake_import_reg(name: str, package: str | None = None) -> object:
        return fake_registry[name] if name in fake_registry else real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import_reg)

    spec = HFModelSpec(
        repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF",
        gguf_file="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        dtype="auto",
        device_map="auto",
    )
    loaded = load_hf_model(spec, task="auto", device="cpu")
    assert loaded is fake_lm
    assert fake_lm.to_calls == 0

    cfg_call = next(c for c in recorded if c["fn"] == "AutoConfig")
    cfg_kwargs = cast("dict[str, object]", cfg_call["kwargs"])
    assert cfg_kwargs["gguf_file"] == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"

    model_call = next(c for c in recorded if c["fn"] == "AutoModelForCausalLM")
    model_kwargs = cast("dict[str, object]", model_call["kwargs"])
    assert model_kwargs["gguf_file"] == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    assert "use_safetensors" not in model_kwargs
    assert model_kwargs["torch_dtype"] is torch.bfloat16
    assert model_kwargs["device_map"] == "auto"


def test_load_hf_model_compressed_tensors_fp8_ampere_and_w4a16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module
    recorded: list[dict[str, object]] = []
    quant_cfg_box: list[dict[str, object]] = []

    class _RecordingLM(_FakeCausalLM):
        def __init__(self) -> None:
            super().__init__(d_model=8, vocab_size=16, num_layers=2)
            self.to_calls = 0

        def to(self, *_args: object, **_kwargs: object) -> _RecordingLM:
            self.to_calls += 1
            return self

    fake_lm = _RecordingLM()

    class _FakeCTConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> SimpleNamespace:
            recorded.append({"fn": "AutoConfig", "repo": repo, "kwargs": kwargs})
            return SimpleNamespace(
                architectures=["Qwen2ForCausalLM"],
                vocab_size=16,
                quantization_config=quant_cfg_box[0],
            )

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> nn.Module:
            recorded.append({"fn": "AutoModelForCausalLM", "repo": repo, "kwargs": kwargs})
            return fake_lm

    fake_registry: dict[str, object] = {
        "transformers": SimpleNamespace(
            AutoConfig=_FakeAutoConfig,
            AutoModelForCausalLM=_FakeAutoModelForCausalLM,
            AutoModel=_FakeAutoModelForCausalLM,
            CompressedTensorsConfig=_FakeCTConfig,
        ),
        "compressed_tensors": SimpleNamespace(__version__="0.8.0"),
    }

    def _fake_import_reg(name: str, package: str | None = None) -> object:
        return fake_registry[name] if name in fake_registry else real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import_reg)

    def _ampere_cap(*_args: object) -> tuple[int, int]:
        return (8, 0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _ampere_cap)

    # 1. FP8 on Ampere (sm_80 < sm_89) warns and passes CompressedTensorsConfig(dequantize=True)
    quant_cfg_box.append(
        {
            "quant_method": "compressed-tensors",
            "format": "float-quantized",
            "config_groups": {
                "group_0": {
                    "weights": {"type": "float", "num_bits": 8},
                    "input_activations": {"type": "float", "num_bits": 8},
                }
            },
        }
    )
    spec_fp8 = HFModelSpec(repo_or_path="org/Qwen2.5-FP8", quantize_mode="auto-prequant")
    with pytest.warns(UserWarning, match=r"8\.9|Ampere|FP8"):
        loaded_fp8 = load_hf_model(spec_fp8, task="causal-lm", device="cuda")
    assert getattr(loaded_fp8, "_manifolddiff_dequantized", False) is True
    assert isinstance(getattr(loaded_fp8, "_manifolddiff_quant_note", None), str)
    assert fake_lm.to_calls == 0
    model_call = next(c for c in recorded if c["fn"] == "AutoModelForCausalLM")
    model_kwargs = cast("dict[str, object]", model_call["kwargs"])
    assert isinstance(model_kwargs["quantization_config"], _FakeCTConfig)
    assert model_kwargs["quantization_config"].kwargs["dequantize"] is True

    # 2. W4A16 weight-only with dequantize_weight_only=True dequantizes (enables exact_dual_jvp)
    recorded.clear()
    fake_lm = _RecordingLM()
    quant_cfg_box[0] = {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "weights": {"type": "int", "num_bits": 4},
                "input_activations": None,
            }
        },
    }
    spec_w4 = HFModelSpec(repo_or_path="org/Qwen2.5-W4A16", quantize_mode="auto-prequant")
    loaded_w4 = load_hf_model(spec_w4, task="causal-lm", device="cpu", dequantize_weight_only=True)
    assert getattr(loaded_w4, "_manifolddiff_dequantized", False) is True
    w4_call = next(c for c in recorded if c["fn"] == "AutoModelForCausalLM")
    w4_kwargs = cast("dict[str, object]", w4_call["kwargs"])
    assert isinstance(w4_kwargs["quantization_config"], _FakeCTConfig)
    assert w4_kwargs["quantization_config"].kwargs["dequantize"] is True
    assert _has_quantized_modules(loaded_w4) is False

    def _pick_w4(s: HFModelSpec) -> nn.Module:
        return base_lm if s.repo_or_path == "org/Base" else loaded_w4

    # Verify dequantized W4A16 runs exact_dual_jvp and propagates provenance note to description
    base_lm = _FakeCausalLM(d_model=8, vocab_size=16, num_layers=2, seed=1)
    rep = diff_hf_models(
        HFModelSpec(repo_or_path="org/Base", dtype="float32"),
        spec_w4,
        engine="statistical",
        probes=2,
        samples=2,
        seq_len=2,
        model_loader=_pick_w4,
    )
    assert rep.provenance.ad_backend == "exact_dual_jvp"
    assert "dequantize" in rep.description.lower()

    # 3. W4A16 with dequantize_weight_only=False skips CompressedTensorsConfig(dequantize=True)
    recorded.clear()
    fake_lm = _RecordingLM()
    loaded_packed = load_hf_model(
        spec_w4, task="causal-lm", device="cuda", dequantize_weight_only=False
    )
    assert getattr(loaded_packed, "_manifolddiff_dequantized", False) is False
    packed_call = next(c for c in recorded if c["fn"] == "AutoModelForCausalLM")
    packed_kwargs = cast("dict[str, object]", packed_call["kwargs"])
    assert "quantization_config" not in packed_kwargs
    assert packed_kwargs["device_map"] == "auto"


@pytest.mark.parametrize("quant_method", ["gptq", "awq"])
def test_load_hf_model_gptq_and_awq_auto_dtype_device_map_and_hint(
    monkeypatch: pytest.MonkeyPatch,
    quant_method: str,
) -> None:
    real_import = importlib.import_module
    recorded: list[dict[str, object]] = []
    should_fail = False

    class _RecordingLM(_FakeCausalLM):
        def __init__(self) -> None:
            super().__init__(d_model=8, vocab_size=16, num_layers=2)
            self.to_calls = 0

        def to(self, *_args: object, **_kwargs: object) -> _RecordingLM:
            self.to_calls += 1
            return self

    fake_lm = _RecordingLM()

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(_repo: str, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                architectures=["Qwen2ForCausalLM"],
                vocab_size=16,
                quantization_config={"quant_method": quant_method},
            )

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> nn.Module:
            recorded.append({"repo": repo, "kwargs": kwargs})
            if should_fail:
                missing_msg = f"{quant_method} backend not installed"
                raise ImportError(missing_msg)
            return fake_lm

    fake_registry: dict[str, object] = {
        "transformers": SimpleNamespace(
            AutoConfig=_FakeAutoConfig,
            AutoModelForCausalLM=_FakeAutoModelForCausalLM,
            AutoModel=_FakeAutoModelForCausalLM,
        ),
    }

    def _fake_import_reg(name: str, package: str | None = None) -> object:
        return fake_registry[name] if name in fake_registry else real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import_reg)

    spec = HFModelSpec(repo_or_path=f"org/model-{quant_method}")
    loaded = load_hf_model(spec, task="causal-lm", device="cpu")
    assert loaded is fake_lm
    assert fake_lm.to_calls == 0
    kwargs = cast("dict[str, object]", recorded[0]["kwargs"])
    assert kwargs["torch_dtype"] == "auto"
    assert kwargs["device_map"] == "auto"

    should_fail = True
    with pytest.raises(ImportError, match="gptqmodel --no-build-isolation"):
        load_hf_model(spec, task="causal-lm", device="cpu")


def test_has_quantized_modules_expanded_and_lm_head_dtype_guard() -> None:
    plain = nn.Sequential(nn.Linear(4, 4))
    assert _has_quantized_modules(plain) is False

    for cls_name in (
        "Linear4bit",
        "Linear8bitLt",
        "QuantLinear",
        "WQLinear_GEMM",
        "ExLlamaV2QuantLinear",
        "MarlinQuantLinear",
        "AWQLinear",
        "GPTQLinear",
        "FP8Linear",
        "CompressedLinear",
        "GGMLLinear",
    ):
        quant_cls = type(cls_name, (nn.Module,), {})
        container = nn.Sequential(quant_cls())
        assert _has_quantized_modules(container) is True, cls_name

    # Module carrying packed quantized weight buffer/parameter
    packed = nn.Module()
    packed.register_buffer("weight_packed", torch.zeros(4, 4, dtype=torch.int32))
    assert _has_quantized_modules(packed) is True

    # extract_lm_head_weight must reject non-floating-point weights
    class _PackedHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("weight", torch.zeros(16, 8, dtype=torch.int32))

    class _PackedLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lm_head = _PackedHead()

        def get_output_embeddings(self) -> nn.Module:
            return self.lm_head

    with pytest.raises(TypeError, match=r"floating-point|dtype"):
        extract_lm_head_weight(_PackedLM())


def test_cli_forwards_gguf_dtype_and_auto_prequant(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lm = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=1)
    captured: list[tuple[HFModelSpec, HFModelSpec, dict[str, object]]] = []

    def _pick_lm(_s: HFModelSpec) -> nn.Module:
        return lm

    def _fake_diff(spec_a: HFModelSpec, spec_b: HFModelSpec, **kwargs: object) -> DiffReport:
        captured.append((spec_a, spec_b, kwargs))
        return diff_hf_models(
            spec_a,
            spec_b,
            engine="statistical",
            probes=2,
            samples=2,
            model_loader=_pick_lm,
        )

    monkeypatch.setattr("manifolddiff.cli.diff_hf_models", _fake_diff)
    res = _runner.invoke(
        app,
        [
            "diff",
            "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "bartowski/Qwen2.5-7B-Instruct-GGUF",
            "--gguf-file-a",
            "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            "--gguf-file-b",
            "Qwen2.5-7B-Instruct-Q2_K.gguf",
            "--dtype",
            "auto",
            "--quantize-b",
            "auto-prequant",
            "--sequential",
            "--probes",
            "2",
            "--samples",
            "2",
            "--out",
            str(tmp_path / "out"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(captured) == 1
    spec_a, spec_b, kwargs = captured[0]
    assert spec_a.gguf_file == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    assert spec_b.gguf_file == "Qwen2.5-7B-Instruct-Q2_K.gguf"
    assert spec_a.dtype == "auto"
    assert spec_b.dtype == "auto"
    assert spec_b.quantize_mode == "auto-prequant"
    assert kwargs["sequential"] is True


def test_local_gguf_symlink_escape_rejected(tmp_path: Path) -> None:
    model_dir = tmp_path / "repo"
    model_dir.mkdir()
    outside = tmp_path / "outside.gguf"
    outside.write_bytes(b"GGUF")
    link = model_dir / "escape.gguf"
    link.symlink_to(outside)

    spec = HFModelSpec(repo_or_path=str(model_dir), gguf_file="escape.gguf")
    with pytest.raises(UnsafeCheckpointError, match="escaping directory"):
        load_hf_model(spec)


def test_load_hf_model_preserves_dequant_metadata_across_peft_wrap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module
    base_lm = _FakeCausalLM(d_model=8, vocab_size=16, num_layers=2, seed=3)

    class _FakePeftWrap(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.base_model = nn.Module()
            self.base_model.model = inner

        def get_base_model(self) -> nn.Module:
            return cast("nn.Module", self.base_model.model)

    class _FakeCTConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(_repo: str, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                architectures=["Qwen2ForCausalLM"],
                vocab_size=16,
                quantization_config={
                    "quant_method": "compressed-tensors",
                    "format": "pack-quantized",
                    "config_groups": {
                        "group_0": {
                            "weights": {"type": "int", "num_bits": 4},
                            "input_activations": None,
                        }
                    },
                },
            )

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(_repo: str, **_kwargs: object) -> nn.Module:
            return base_lm

    class _FakePeftModel:
        @staticmethod
        def from_pretrained(inner: nn.Module, _adapter: str, **_kwargs: object) -> nn.Module:
            return _FakePeftWrap(inner)

    fake_registry: dict[str, object] = {
        "transformers": SimpleNamespace(
            AutoConfig=_FakeAutoConfig,
            AutoModelForCausalLM=_FakeAutoModelForCausalLM,
            AutoModel=_FakeAutoModelForCausalLM,
            CompressedTensorsConfig=_FakeCTConfig,
        ),
        "compressed_tensors": SimpleNamespace(__version__="0.8.0"),
        "peft": SimpleNamespace(PeftModel=_FakePeftModel),
    }

    def _fake_import_reg(name: str, package: str | None = None) -> object:
        return fake_registry[name] if name in fake_registry else real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import_reg)

    spec = HFModelSpec(
        repo_or_path="org/Qwen2.5-W4A16",
        lora_adapter="org/qwen-lora",
        quantize_mode="auto-prequant",
    )
    wrapped = load_hf_model(spec, task="causal-lm", device="cpu", dequantize_weight_only=True)
    assert isinstance(wrapped, _FakePeftWrap)
    assert getattr(wrapped, "_manifolddiff_dequantized", False) is True
    note = getattr(wrapped, "_manifolddiff_quant_note", None)
    assert isinstance(note, str)
    assert "dequantize" in note.lower()


def test_load_hf_model_cuda_indexed_device_sets_device_map_auto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_import = importlib.import_module
    base_lm = _FakeCausalLM(d_model=8, vocab_size=16, num_layers=2, seed=7)
    captured_kwargs: list[dict[str, object]] = []
    active_quant_cfg: dict[str, object] = {}

    class _FakeAutoConfig:
        @staticmethod
        def from_pretrained(_repo: str, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                architectures=["Qwen2ForCausalLM"],
                vocab_size=16,
                quantization_config=dict(active_quant_cfg),
            )

    class _FakeAutoModelForCausalLM:
        @staticmethod
        def from_pretrained(_repo: str, **kwargs: object) -> nn.Module:
            captured_kwargs.append(dict(kwargs))
            return base_lm

    class _FakeBitsAndBytesConfig:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs

    fake_registry: dict[str, object] = {
        "transformers": SimpleNamespace(
            AutoConfig=_FakeAutoConfig,
            AutoModelForCausalLM=_FakeAutoModelForCausalLM,
            AutoModel=_FakeAutoModelForCausalLM,
            BitsAndBytesConfig=_FakeBitsAndBytesConfig,
        ),
        "compressed_tensors": SimpleNamespace(__version__="0.8.0"),
        "bitsandbytes": SimpleNamespace(__version__="0.45.0"),
    }

    def _fake_import(name: str, package: str | None = None) -> object:
        return fake_registry[name] if name in fake_registry else real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    # 1. compressed-tensors path (_configure_compressed_tensors) with explicit device="cuda:0"
    active_quant_cfg.clear()
    active_quant_cfg.update(
        {
            "quant_method": "compressed-tensors",
            "format": "int-quantized",
            "config_groups": {
                "group_0": {
                    "weights": {"type": "int", "num_bits": 8},
                    "input_activations": {"type": "int", "num_bits": 8},
                }
            },
        }
    )
    spec_ct = HFModelSpec(repo_or_path="org/Qwen2.5-W8A8", quantize_mode="auto-prequant")
    load_hf_model(spec_ct, task="causal-lm", device="cuda:0")
    assert captured_kwargs[-1]["device_map"] == "auto"

    load_hf_model(spec_ct, task="causal-lm", device="cpu")
    assert "device_map" not in captured_kwargs[-1]

    # 2. NF4 path (_configure_nf4 -> _set_default_device_map) with explicit device="cuda:0"
    active_quant_cfg.clear()
    spec_nf4 = HFModelSpec(repo_or_path="org/Qwen2.5-BF16", quantize_nf4=True)
    load_hf_model(spec_nf4, task="causal-lm", device="cuda:0")
    assert captured_kwargs[-1]["device_map"] == "auto"

    load_hf_model(spec_nf4, task="causal-lm", device="cpu")
    assert "device_map" not in captured_kwargs[-1]

    # 3. Generic prequantized path (quant_method="fp8" -> _set_default_device_map) on "cuda:1"
    active_quant_cfg.clear()
    active_quant_cfg.update({"quant_method": "fp8"})
    spec_fp8 = HFModelSpec(repo_or_path="org/Qwen2.5-FP8", quantize_mode="auto-prequant")
    load_hf_model(spec_fp8, task="causal-lm", device="cuda:1")
    assert captured_kwargs[-1]["device_map"] == "auto"


def test_has_quantized_modules_detects_int8_and_float8_weights() -> None:
    lin_bf16 = nn.Linear(4, 4).to(torch.bfloat16)
    assert _has_quantized_modules(lin_bf16) is False

    lin_int8 = nn.Linear(4, 4, bias=False)
    lin_int8.weight = nn.Parameter(torch.zeros(4, 4, dtype=torch.int8), requires_grad=False)
    assert _has_quantized_modules(lin_int8) is True

    fp8_dtype = getattr(torch, "float8_e4m3fn", None)
    if fp8_dtype is not None:
        lin_fp8 = nn.Linear(4, 4, bias=False)
        lin_fp8.weight = nn.Parameter(torch.zeros(4, 4, dtype=fp8_dtype), requires_grad=False)
        assert _has_quantized_modules(lin_fp8) is True


def test_cache_model_a_requires_all_three_cache_files(tmp_path: Path) -> None:
    lm_a = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=11)
    lm_b = _FakeCausalLM(d_model=8, vocab_size=32, num_layers=2, seed=12)
    loaded_repos: list[str] = []

    def _loader(spec: HFModelSpec) -> nn.Module:
        loaded_repos.append(spec.repo_or_path)
        return lm_a if spec.repo_or_path == "org/model-a" else lm_b

    spec_a = HFModelSpec(repo_or_path="org/model-a")
    spec_b = HFModelSpec(repo_or_path="org/model-b")
    cache_npz = tmp_path / "anchor_a.npz"

    diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        probes=2,
        samples=2,
        sequential=True,
        cache_model_a=cache_npz,
        model_loader=_loader,
    )
    assert loaded_repos == ["org/model-a", "org/model-b"]
    inputs_npz = tmp_path / "anchor_a.inputs.npz"
    meta_json = tmp_path / "anchor_a.meta.json"
    assert cache_npz.is_file()
    assert meta_json.is_file()
    assert inputs_npz.is_file()

    # Cache hit skips model_a when all 3 files exist.
    loaded_repos.clear()
    diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        probes=2,
        samples=2,
        sequential=True,
        cache_model_a=cache_npz,
        model_loader=_loader,
    )
    assert loaded_repos == ["org/model-b"]

    # Deleting .inputs.npz must force a cache miss and reload model_a.
    inputs_npz.unlink()
    loaded_repos.clear()
    diff_hf_models(
        spec_a,
        spec_b,
        engine="statistical",
        probes=2,
        samples=2,
        sequential=True,
        cache_model_a=cache_npz,
        model_loader=_loader,
    )
    assert loaded_repos == ["org/model-a", "org/model-b"]
    assert inputs_npz.is_file()


def test_build_prompt_calibration_inputs_forwards_gguf_file_to_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from manifolddiff.hf_adapter import (  # noqa: PLC0415
        _build_prompt_calibration_inputs,  # pyright: ignore[reportPrivateUsage]
    )

    real_import = importlib.import_module
    tok_calls: list[tuple[str, dict[str, object]]] = []

    class _FakeTokenizer:
        def __call__(self, _text: str, **_kwargs: object) -> dict[str, torch.Tensor]:
            return {"input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.long)}

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(repo: str, **kwargs: object) -> _FakeTokenizer:
            tok_calls.append((repo, dict(kwargs)))
            return _FakeTokenizer()

    fake_transformers = SimpleNamespace(AutoTokenizer=_FakeAutoTokenizer)

    def _fake_import(name: str, package: str | None = None) -> object:
        return fake_transformers if name == "transformers" else real_import(name, package)

    class _EmbLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 8)

        def get_input_embeddings(self) -> nn.Embedding:
            return self.emb

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    lm = _EmbLM()

    gguf_spec = HFModelSpec(
        repo_or_path="bartowski/Qwen2.5-7B-Instruct-GGUF",
        gguf_file="Qwen2.5-7B-Instruct-Q4_K_M.gguf",
    )
    _build_prompt_calibration_inputs(
        lm,
        gguf_spec,
        prompts_file=None,
        samples=2,
        seq_len=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert len(tok_calls) == 1
    assert tok_calls[0][0] == "bartowski/Qwen2.5-7B-Instruct-GGUF"
    assert tok_calls[0][1]["gguf_file"] == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"

    plain_spec = HFModelSpec(repo_or_path="Qwen/Qwen2.5-7B-Instruct")
    _build_prompt_calibration_inputs(
        lm,
        plain_spec,
        prompts_file=None,
        samples=2,
        seq_len=16,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    assert "gguf_file" not in tok_calls[1][1]
