from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from torch import nn
from typer.testing import CliRunner

from manifolddiff import (
    DEFAULT_CALIBRATION_PROMPTS,
    compare_extracted_geometries,
    extract_model_geometry,
    load_extracted_geometry,
    load_prompts_file,
    save_extracted_geometry,
)
from manifolddiff.api import DiffConfig, diff_modules
from manifolddiff.cli import app
from manifolddiff.io import build_atlas_bundle, read_report_parquet, write_report_parquet

if TYPE_CHECKING:
    from pathlib import Path

_runner = CliRunner()


def _make_mlp(seed: int, in_dim: int = 8, hidden_dim: int = 16) -> nn.Sequential:
    gen = torch.Generator().manual_seed(seed)
    layer1 = nn.Linear(in_dim, hidden_dim)
    layer2 = nn.Linear(hidden_dim, hidden_dim)
    with torch.no_grad():
        layer1.weight.normal_(0.0, 0.5, generator=gen)
        layer1.bias.zero_()
        layer2.weight.normal_(0.0, 0.5, generator=gen)
        layer2.bias.zero_()
    return nn.Sequential(layer1, nn.Tanh(), layer2, nn.Tanh())


def test_diff_modules_continuous_identical_and_distorted(tmp_path: Path) -> None:
    gen = torch.Generator().manual_seed(7)
    model_a = _make_mlp(seed=1)
    model_same = _make_mlp(seed=1)
    model_diff = _make_mlp(seed=99)
    inputs = torch.randn(10, 8, generator=gen)

    cfg = DiffConfig(
        engine="continuous",
        probes=6,
        seed=42,
        study_id="mlp-continuous",
        title="MLP Continuous Test",
        bootstrap_resamples=100,
    )

    same_report = diff_modules(
        model_a,
        model_same,
        inputs,
        layer_names=["0", "2"],
        config=cfg,
    )
    assert len(same_report.layers) == 2
    assert len(same_report.samples) == 20
    for rec in same_report.layers:
        assert rec.msa_distance == pytest.approx(0.0, abs=1e-6)
        assert rec.msa_similarity == pytest.approx(1.0, abs=1e-6)
        assert rec.cka_linear == pytest.approx(1.0, abs=1e-5)

    diff_report = diff_modules(
        model_a,
        model_diff,
        inputs,
        layer_names=["0", "2"],
        config=cfg,
    )
    assert diff_report.max_msa_distance() > 0.1
    layers_path, samples_path, summary_path = write_report_parquet(diff_report, tmp_path / "rep")
    assert summary_path.exists()
    reloaded = read_report_parquet(layers_path, samples_path)
    assert reloaded.study_id == "mlp-continuous"
    assert len(reloaded.layers) == 2

    manifest = build_atlas_bundle([tmp_path / "rep"], tmp_path / "atlas")
    assert manifest.study_count == 1


def test_diff_modules_statistical_fisher_rao_with_quantized_dispatch() -> None:
    gen = torch.Generator().manual_seed(11)
    model_a = _make_mlp(seed=3, in_dim=6, hidden_dim=10)
    model_b = _make_mlp(seed=4, in_dim=6, hidden_dim=10)
    lm_head_a = torch.randn(64, 10, generator=gen)
    lm_head_b = torch.randn(64, 10, generator=gen)
    inputs = torch.randn(6, 6, generator=gen)

    cfg = DiffConfig(
        engine="statistical",
        probes=4,
        seed=123,
        study_id="stat-quant-test",
        chunk_size=32,
        bootstrap_resamples=50,
    )

    report = diff_modules(
        model_a,
        model_b,
        inputs,
        layer_names=["2"],
        config=cfg,
        lm_head_a=lm_head_a,
        lm_head_b=lm_head_b,
        is_quantized_b=True,
    )
    assert len(report.layers) == 1
    assert report.layers[0].ad_backend == "central_fd"
    assert 0.0 < report.layers[0].msa_distance <= 1.0
    assert report.provenance.engine == "statistical"


def test_cli_diff_demo_study_and_ci_gate(tmp_path: Path) -> None:
    out_dir = tmp_path / "demo-report"
    result = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--probes",
            "4",
            "--samples",
            "8",
            "--out",
            str(out_dir),
            "--html",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "layers.parquet").exists()
    assert (out_dir / "samples.parquet").exists()
    assert (out_dir / "summary.json").exists()
    assert (out_dir / "report.html").exists()

    gate_fail = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--probes",
            "4",
            "--samples",
            "8",
            "--out",
            str(tmp_path / "gate-fail"),
            "--fail-on-msa-distance",
            "0.01",
        ],
    )
    assert gate_fail.exit_code == 2

    ssm_res = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rnn-vs-ssm",
            "--probes",
            "4",
            "--samples",
            "6",
            "--out",
            str(tmp_path / "rnn-ssm"),
        ],
    )
    assert ssm_res.exit_code == 0, ssm_res.output
    assert (tmp_path / "rnn-ssm" / "layers.parquet").exists()


def test_cli_default_probes_demos_baselines_and_json_inspect(tmp_path: Path) -> None:
    # 1. Default --probes omitted must work on both rich-vs-lazy (d_in=6) and rnn-vs-ssm (d_in=4)
    rich_dir = tmp_path / "default-rich"
    res_rich = _runner.invoke(
        app,
        ["diff", "--demo-study", "rich-vs-lazy", "--samples", "6", "--out", str(rich_dir)],
    )
    assert res_rich.exit_code == 0, res_rich.output
    assert (rich_dir / "summary.json").is_file()

    ssm_dir = tmp_path / "default-ssm"
    res_ssm = _runner.invoke(
        app,
        ["diff", "--demo-study", "rnn-vs-ssm", "--samples", "6", "--out", str(ssm_dir)],
    )
    assert res_ssm.exit_code == 0, res_ssm.output

    # 2. Invalid --probes for demo study exits cleanly with code 1 (no unhandled traceback)
    res_bad_probes = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rnn-vs-ssm",
            "--probes",
            "8",
            "--out",
            str(tmp_path / "bad-probes"),
        ],
    )
    assert res_bad_probes.exit_code == 1
    assert "ManifoldDiff failed" in res_bad_probes.output

    # 3. --baselines cka and --baselines none (FR-017)
    cka_dir = tmp_path / "baselines-cka"
    res_cka = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--baselines",
            "cka",
            "--samples",
            "6",
            "--out",
            str(cka_dir),
        ],
    )
    assert res_cka.exit_code == 0, res_cka.output
    rep_cka = read_report_parquet(cka_dir / "layers.parquet")
    assert all(layer.cka_rbf == 0.0 and layer.rsa_spearman == 0.0 for layer in rep_cka.layers)
    assert all(layer.cka_linear > 0.0 for layer in rep_cka.layers)

    none_dir = tmp_path / "baselines-none"
    res_none = _runner.invoke(
        app,
        [
            "diff",
            "--demo-study",
            "rich-vs-lazy",
            "--baselines",
            "none",
            "--samples",
            "6",
            "--out",
            str(none_dir),
        ],
    )
    assert res_none.exit_code == 0, res_none.output
    rep_none = read_report_parquet(none_dir / "layers.parquet")
    assert all(
        layer.cka_linear == 0.0
        and layer.divergence_gap == 0.0
        and layer.airm_distance == 0.0
        and layer.bures_w_distance == 0.0
        for layer in rep_none.layers
    )

    # 4. manifolddiff inspect supports both summary.json and full exported JSON (FR-018)
    res_inspect_summary = _runner.invoke(app, ["inspect", str(rich_dir / "summary.json"), "--json"])
    assert res_inspect_summary.exit_code == 0, res_inspect_summary.output
    assert "paper-repro-rich-vs-lazy" in res_inspect_summary.stdout

    full_json = tmp_path / "full_report.json"
    res_export_json = _runner.invoke(
        app,
        ["export", str(rich_dir / "layers.parquet"), "--format", "json", "--out", str(full_json)],
    )
    assert res_export_json.exit_code == 0, res_export_json.output

    res_inspect_full = _runner.invoke(app, ["inspect", str(full_json), "--top", "1"])
    assert res_inspect_full.exit_code == 0, res_inspect_full.output

    html_from_json = tmp_path / "from_json.html"
    res_export_html = _runner.invoke(
        app,
        [
            "export",
            str(rich_dir / "summary.json"),
            "--format",
            "html",
            "--out",
            str(html_from_json),
        ],
    )
    assert res_export_html.exit_code == 0, res_export_html.output
    assert html_from_json.is_file()

    # 5. Extra unknown top-level field in summary.json is strictly rejected
    extra_json = tmp_path / "extra_summary.json"
    summary_payload = json.loads((rich_dir / "summary.json").read_text(encoding="utf-8"))
    summary_payload["unexpected_key"] = True
    extra_json.write_text(json.dumps(summary_payload), encoding="utf-8")
    res_extra_json = _runner.invoke(app, ["inspect", str(extra_json)])
    assert res_extra_json.exit_code == 1
    assert "Failed to read report" in res_extra_json.output


def test_sequential_extraction_and_npz_cache_match_diff_modules(tmp_path: Path) -> None:
    class _HeterogeneousNet(nn.Module):
        def __init__(self, seed: int) -> None:
            super().__init__()
            gen = torch.Generator().manual_seed(seed)
            self.stem = nn.Linear(8, 20)
            self.act = nn.Tanh()
            self.head = nn.Linear(20, 7)
            with torch.no_grad():
                self.stem.weight.normal_(0.0, 0.4, generator=gen)
                self.stem.bias.zero_()
                self.head.weight.normal_(0.0, 0.4, generator=gen)
                self.head.bias.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.act(self.stem(x))
            return self.head(h)

    gen = torch.Generator().manual_seed(17)
    model_a = _HeterogeneousNet(seed=1)
    model_b = _HeterogeneousNet(seed=2)
    inputs = torch.randn(5, 8, generator=gen, dtype=torch.float64)
    model_a = model_a.to(torch.float64)
    model_b = model_b.to(torch.float64)

    cfg = DiffConfig(
        engine="continuous",
        probes=4,
        seed=42,
        study_id="seq-npz-hetero",
        title="Sequential NPZ Heterogeneous Test",
        bootstrap_resamples=40,
        model_a_id="hetero-a",
        model_b_id="hetero-b",
    )
    layers = ["stem", "head"]

    ref_report = diff_modules(model_a, model_b, inputs, layer_names=layers, config=cfg)

    geo_a = extract_model_geometry(
        model_a,
        inputs,
        layer_names=layers,
        config=cfg,
        model_id="hetero-a",
        model_revision="rev-a",
        device="cuda:0",
    )
    geo_b = extract_model_geometry(
        model_b,
        inputs,
        layer_names=layers,
        config=cfg,
        model_id="hetero-b",
        model_revision="rev-b",
    )
    assert geo_a.device == "cuda:0"
    assert geo_a.pullbacks["stem"].device.type == "cpu"
    assert geo_a.activations["stem"].shape == (5, 20)
    assert geo_a.activations["head"].shape == (5, 7)

    cache_path = tmp_path / "cache" / "model_a.npz"
    saved_npz = save_extracted_geometry(geo_a, cache_path)
    assert saved_npz.is_file()
    assert saved_npz.with_name("model_a.meta.json").is_file()
    with np.load(saved_npz, allow_pickle=False) as npz_data:
        assert len(npz_data.files) == 4

    loaded_a = load_extracted_geometry(saved_npz)
    assert loaded_a.device == "cuda:0"
    assert loaded_a.dtype == geo_a.dtype
    assert loaded_a.chart_fingerprint == geo_a.chart_fingerprint
    assert loaded_a.model_id == "hetero-a"
    assert loaded_a.model_revision == "rev-a"

    seq_report = compare_extracted_geometries(loaded_a, geo_b, config=cfg)
    assert seq_report.provenance.device == "cuda:0"
    assert seq_report.provenance.model_a_id == "hetero-a"
    assert seq_report.provenance.model_a_revision == "rev-a"
    assert len(seq_report.layers) == len(ref_report.layers)
    for ref_layer, seq_layer in zip(ref_report.layers, seq_report.layers, strict=True):
        assert seq_layer.layer_name == ref_layer.layer_name
        assert seq_layer.msa_distance == pytest.approx(ref_layer.msa_distance, abs=1e-10)
        assert seq_layer.msa_similarity == pytest.approx(ref_layer.msa_similarity, abs=1e-10)
        assert seq_layer.hilbert_distance == pytest.approx(ref_layer.hilbert_distance, abs=1e-10)
        assert seq_layer.cka_linear == pytest.approx(ref_layer.cka_linear, abs=1e-10)
        assert seq_layer.cka_rbf == pytest.approx(ref_layer.cka_rbf, abs=1e-10)
        assert seq_layer.rsa_spearman == pytest.approx(ref_layer.rsa_spearman, abs=1e-10)
        assert seq_layer.divergence_gap == pytest.approx(ref_layer.divergence_gap, abs=1e-10)
        assert seq_layer.airm_distance == pytest.approx(ref_layer.airm_distance, abs=1e-10)
        assert seq_layer.log_euclid_distance == pytest.approx(
            ref_layer.log_euclid_distance, abs=1e-10
        )
        assert seq_layer.bures_w_distance == pytest.approx(ref_layer.bures_w_distance, abs=1e-10)
        assert seq_layer.cond_a == pytest.approx(ref_layer.cond_a, abs=1e-10)
        assert seq_layer.cond_b == pytest.approx(ref_layer.cond_b, abs=1e-10)

    # Mismatched chart_fingerprint must fail closed.
    bad_geo_b = replace(geo_b, chart_fingerprint="0" * 64)
    with pytest.raises(ValueError, match="chart_fingerprint"):
        compare_extracted_geometries(loaded_a, bad_geo_b, config=cfg)


def test_calibration_prompts_invariants_and_loader(tmp_path: Path) -> None:
    assert len(DEFAULT_CALIBRATION_PROMPTS) == 32
    forbidden_tokens = ("<|im_start|>", "<|im_end|>", "<|begin_of_text|>", "<|eot_id|>", "[INST]")
    for prompt in DEFAULT_CALIBRATION_PROMPTS:
        assert len(prompt.split()) >= 80
        assert not any(tok in prompt for tok in forbidden_tokens)

    txt_file = tmp_path / "prompts.txt"
    txt_file.write_text("First prompt text.\n\nSecond prompt text.\n\nThird prompt.\n", "utf-8")
    assert load_prompts_file(txt_file, max_samples=2) == [
        "First prompt text.",
        "Second prompt text.",
    ]

    jsonl_file = tmp_path / "prompts.jsonl"
    jsonl_file.write_text(
        '{"prompt": "Alpha"}\n{"text": "Beta"}\n"Gamma"\n',
        encoding="utf-8",
    )
    assert load_prompts_file(jsonl_file, max_samples=2) == ["Alpha", "Beta"]
    assert load_prompts_file(jsonl_file, max_samples=5) == ["Alpha", "Beta", "Gamma"]
