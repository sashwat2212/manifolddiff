"""Tests for Phase 2 E2E Spot batch runner, 2-layer kill-switch, and Triton benchmark."""

from __future__ import annotations

import hashlib
import http.server
import importlib
import json
import math
import os
import signal
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from manifolddiff.hf_adapter import HFModelSpec
from manifolddiff.io.parquet_io import read_report_parquet
from manifolddiff.io.schema import AtlasManifest
from scripts.e2e.benchmark_triton import main as benchmark_main
from scripts.e2e.benchmark_triton import run_benchmark
from scripts.e2e.build_leaderboard import (
    build_leaderboard,
    compute_correlations,
    compute_pearson,
    compute_spearman,
    update_sha256sums_with_file,
)
from scripts.e2e.e2e_killswitch import (
    E2EKillSwitchConfig,
    TerminationResult,
    terminate_e2e_node,
    upload_dir_to_hf,
    upload_dir_to_r2,
    zero_resource_audit_checklist,
)
from scripts.e2e.eval_downstream import (
    DEFAULT_EVAL_BIN,
    EvalScores,
    compute_wikitext2_ppl,
    model_accepts_use_cache,
    parse_lm_eval_results,
    run_lm_eval,
    scrub_eval_env,
)
from scripts.e2e.run_atlas_batch import (
    CONVNEXT_MODEL_ID,
    DINOV2_FALLBACK_ID,
    DINOV3_MODEL_ID,
    FLAGSHIP_STUDY_IDS,
    QWEN_BASE_MODEL_ID,
    QWEN_INSTRUCT_MODEL_ID,
    PreemptionError,
    resolve_vision_pair,
    run_batch,
    verify_sha256sums,
)
from scripts.e2e.run_atlas_batch import main as batch_main
from scripts.e2e.run_v030_quant_study import (
    DEFAULT_MAX_RUNTIME_S,
    QWEN7B_INSTRUCT_ID,
    V030_STUDY_IDS,
    V030_STUDY_SPECS,
    RuntimeWatchdog,
    _eval_and_write_live_record,  # pyright: ignore[reportPrivateUsage]
    _run_smoke_item_triton_and_bench,  # pyright: ignore[reportPrivateUsage]
    prune_hf_cache_for_repo,
    resolve_lm_eval_backend_and_args,
    run_fd_ulp_sweep,
    run_v030_batch,
)
from scripts.e2e.run_v030_quant_study import main as v030_main

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

type MockServerFactory = Callable[[list[int]], tuple[str, _MockE2EServerState]]


class _MockE2EServerState:
    def __init__(self, status_sequence: list[int]) -> None:
        self.status_sequence = list(status_sequence)
        self.requests: list[dict[str, str | None]] = []
        self.lock = threading.Lock()


def _start_mock_e2e_server(
    status_sequence: list[int],
) -> tuple[http.server.HTTPServer, _MockE2EServerState, threading.Thread]:
    state = _MockE2EServerState(status_sequence)

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_DELETE(self) -> None:
            with state.lock:
                attempt_idx = len(state.requests)
                state.requests.append(
                    {
                        "method": "DELETE",
                        "path": self.path,
                        "authorization": self.headers.get("Authorization"),
                    }
                )
                code = (
                    state.status_sequence[attempt_idx]
                    if attempt_idx < len(state.status_sequence)
                    else state.status_sequence[-1]
                )
            body = json.dumps({"status": code, "attempt": attempt_idx + 1}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            _ = (format, args)

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, state, thread


def _verify_sha256sums(sums_file: Path, base_dir: Path) -> int:
    lines = [line for line in sums_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines
    for line in lines:
        expected_hex, rel_path = line.split("  ", maxsplit=1)
        target = base_dir / rel_path
        assert target.is_file(), f"Missing checksum target: {target}"
        actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hex == expected_hex
    return len(lines)


@pytest.fixture
def mock_e2e_factory() -> Iterator[MockServerFactory]:
    servers: list[tuple[http.server.HTTPServer, threading.Thread]] = []

    def _factory(status_sequence: list[int]) -> tuple[str, _MockE2EServerState]:
        server, state, thread = _start_mock_e2e_server(status_sequence)
        servers.append((server, thread))
        host, port = server.server_address[:2]
        return f"http://{host}:{port}/myaccount/api/v1", state

    yield _factory

    for server, thread in servers:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def test_killswitch_retries_after_500_and_succeeds(mock_e2e_factory: MockServerFactory) -> None:
    base_url, state = mock_e2e_factory([500, 200])
    cfg = E2EKillSwitchConfig(
        api_key="key-test-123",
        auth_token="tok-fixture-456",  # noqa: S106
        project_id="proj-42",
        node_id="node-99",
        api_base_url=base_url,
        timeout_s=5.0,
    )

    result = terminate_e2e_node(
        cfg,
        max_retries=3,
        backoff_s=0.01,
        dry_run=False,
        allow_poweroff_fallback=False,
    )

    assert result.api_terminated is True
    assert result.attempts == 2
    assert result.status_code == 200
    assert result.poweroff_fallback_triggered is False
    assert len(state.requests) == 2
    expected_path = "/myaccount/api/v1/nodes/node-99/?apikey=key-test-123&project_id=proj-42"
    for req in state.requests:
        assert req["method"] == "DELETE"
        assert req["authorization"] == "Bearer tok-fixture-456"
        assert req["path"] == expected_path


def test_killswitch_handles_total_failure_without_poweroff(
    mock_e2e_factory: MockServerFactory,
) -> None:
    base_url, state = mock_e2e_factory([503, 502, 500])
    cfg = E2EKillSwitchConfig(
        api_key="key-fail",
        auth_token="tok-fail",  # noqa: S106
        project_id="proj-1",
        node_id="node-7",
        api_base_url=base_url,
        timeout_s=5.0,
    )

    result = terminate_e2e_node(
        cfg,
        max_retries=3,
        backoff_s=0.01,
        dry_run=False,
        allow_poweroff_fallback=False,
    )

    assert result.api_terminated is False
    assert result.attempts == 3
    assert result.status_code == 500
    assert result.poweroff_fallback_triggered is False
    assert len(state.requests) == 3


def test_killswitch_dry_run_has_zero_side_effects(mock_e2e_factory: MockServerFactory) -> None:
    base_url, state = mock_e2e_factory([500])
    cfg = E2EKillSwitchConfig(
        api_key="key-dry",
        auth_token="tok-dry",  # noqa: S106
        project_id="proj-dry",
        node_id="node-dry",
        api_base_url=base_url,
    )

    result = terminate_e2e_node(
        cfg,
        max_retries=3,
        backoff_s=0.01,
        dry_run=True,
        allow_poweroff_fallback=True,
    )

    assert result.api_terminated is False
    assert result.attempts == 0
    assert result.status_code is None
    assert result.poweroff_fallback_triggered is False
    assert state.requests == []


def test_killswitch_config_from_env_and_dry_run_uploaders(tmp_path: Path) -> None:
    env = {
        "E2E_API_KEY": "k1",
        "E2E_AUTH_TOKEN": "t1",
        "E2E_PROJECT_ID": "p1",
        "E2E_NODE_ID": "n1",
    }
    cfg = E2EKillSwitchConfig.from_env(env)
    assert cfg.api_key == "k1"
    assert cfg.auth_token == "t1"  # noqa: S105
    assert cfg.project_id == "p1"
    assert cfg.node_id == "n1"
    assert cfg.api_base_url == "https://api.e2enetworks.com/myaccount/api/v1"

    missing_env = {"E2E_API_KEY": "k1", "E2E_AUTH_TOKEN": "t1", "E2E_PROJECT_ID": "p1"}
    with pytest.raises(ValueError, match="E2E_NODE_ID"):
        E2EKillSwitchConfig.from_env(missing_env)

    sample_dir = tmp_path / "artifacts"
    (sample_dir / "nested").mkdir(parents=True)
    (sample_dir / "summary.json").write_text("{}", encoding="utf-8")
    (sample_dir / "nested" / "layers.parquet").write_bytes(b"PAR1")

    planned_keys = upload_dir_to_r2(sample_dir, "atlas/v1", dry_run=True)
    assert planned_keys == ["atlas/v1/nested/layers.parquet", "atlas/v1/summary.json"]

    hf_msg = upload_dir_to_hf(sample_dir, "sashwat/manifolddiff-atlas", dry_run=True)
    assert "sashwat/manifolddiff-atlas" in hf_msg
    assert "dry-run" in hf_msg.lower()

    checklist = zero_resource_audit_checklist()
    assert "0 active nodes" in checklist.lower()
    assert "0 orphaned block volumes" in checklist.lower()
    assert "0 reserved ips" in checklist.lower()
    assert "500" in checklist


def test_resolve_vision_pair_fallback_and_gated_selection() -> None:
    assert resolve_vision_pair(None) == (DINOV2_FALLBACK_ID, CONVNEXT_MODEL_ID)
    assert resolve_vision_pair("   ") == (DINOV2_FALLBACK_ID, CONVNEXT_MODEL_ID)
    assert resolve_vision_pair("hf_valid", access_checker=lambda _repo, _tok: True) == (
        DINOV3_MODEL_ID,
        CONVNEXT_MODEL_ID,
    )
    assert resolve_vision_pair("hf_denied", access_checker=lambda _repo, _tok: False) == (
        DINOV2_FALLBACK_ID,
        CONVNEXT_MODEL_ID,
    )


def test_batch_checkpoint_and_resume_skips_completed_studies(tmp_path: Path) -> None:
    out_dir = tmp_path / "resume_run"
    first_study = "paper-repro-rich-vs-lazy"
    second_study = "paper-repro-rnn-vs-ssm"

    # Run only the first study to create its atomic .completed.json checkpoint.
    summary_1 = run_batch(
        out_dir=out_dir,
        study_ids=[first_study],
        dry_run=True,
        seed=42,
        allow_poweroff_fallback=False,
    )
    assert summary_1.completed_studies == [first_study]
    assert summary_1.skipped_studies == []

    marker_path = out_dir / "reports" / first_study / ".completed.json"
    assert marker_path.is_file()
    layers_path = out_dir / "reports" / first_study / "layers.parquet"
    mtime_before = layers_path.stat().st_mtime_ns

    time.sleep(0.02)

    # Resume with both studies: first must be skipped untouched, second executed.
    summary_2 = run_batch(
        out_dir=out_dir,
        study_ids=[first_study, second_study],
        dry_run=True,
        seed=42,
        allow_poweroff_fallback=False,
    )
    assert summary_2.skipped_studies == [first_study]
    assert summary_2.completed_studies == [second_study]
    assert layers_path.stat().st_mtime_ns == mtime_before
    assert (out_dir / "reports" / second_study / ".completed.json").is_file()


def test_run_atlas_batch_dry_run_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "full_dry_run"
    exit_code = batch_main(["--dry-run", "--out", str(out_dir), "--seed", "42"])
    assert exit_code == 0

    atlas_dir = out_dir / "atlas"
    manifest_file = atlas_dir / "manifest.json"
    assert manifest_file.is_file()
    manifest = AtlasManifest.model_validate_json(manifest_file.read_text(encoding="utf-8"))
    assert manifest.study_count == len(FLAGSHIP_STUDY_IDS)
    assert {entry.study_id for entry in manifest.studies} == set(FLAGSHIP_STUDY_IDS)

    for study_id in FLAGSHIP_STUDY_IDS:
        report_dir = out_dir / "reports" / study_id
        assert (report_dir / ".completed.json").is_file()
        report = read_report_parquet(report_dir / "layers.parquet")
        assert report.study_id == study_id
        assert len(report.layers) >= 1

        study_atlas = atlas_dir / study_id
        assert (study_atlas / "summary.json").is_file()
        assert (study_atlas / "mesh.bin").is_file()
        assert (study_atlas / "layers.parquet").is_file()
        assert (study_atlas / "samples.parquet").is_file()
        checked = _verify_sha256sums(study_atlas / "SHA256SUMS.txt", study_atlas)
        assert checked == 4

    root_checked = _verify_sha256sums(atlas_dir / "SHA256SUMS.txt", atlas_dir)
    assert root_checked >= len(FLAGSHIP_STUDY_IDS) * 5 + 1


def test_benchmark_triton_dry_run_parity_and_outputs(tmp_path: Path) -> None:
    result = run_benchmark(dry_run=True)
    assert result.parity_ok is True
    assert result.max_abs_diff_triton_vs_ref <= 1e-4
    assert result.max_abs_diff_ref_vs_naive <= 1e-4
    assert result.chunked_ms > 0.0
    assert result.naive_ms > 0.0

    json_out = tmp_path / "bench.json"
    md_out = tmp_path / "bench.md"
    exit_code = benchmark_main(["--dry-run", "--json-out", str(json_out), "--md-out", str(md_out)])
    assert exit_code == 0
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["parity_ok"] is True
    assert payload["vocab_size"] > 0
    md_text = md_out.read_text(encoding="utf-8")
    assert "Fisher-Rao" in md_text


class _LiveFakeBlock(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.norm = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        with torch.no_grad():
            self.q_proj.weight.normal_(0.0, 0.25, generator=gen)
            self.q_proj.bias.zero_()
            self.v_proj.weight.normal_(0.0, 0.25, generator=gen)
            self.v_proj.bias.zero_()

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, None]:
        n = self.norm(h)
        return (h + 0.3 * torch.tanh(self.q_proj(n) + self.v_proj(n)), None)


class _LiveFakeQwenBackbone(nn.Module):
    def __init__(self, d_model: int, seed: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_LiveFakeBlock(d_model, seed + i) for i in range(3)])


class _LiveFakeQwen(nn.Module):
    def __init__(self, *, d_model: int = 12, vocab: int = 48, seed: int = 1) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed + 100)
        self.config = SimpleNamespace(
            hidden_size=d_model,
            vocab_size=vocab,
            architectures=["Qwen2ForCausalLM"],
        )
        self.model = _LiveFakeQwenBackbone(d_model, seed)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)
        with torch.no_grad():
            self.lm_head.weight.normal_(0.0, 0.2, generator=gen)

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = use_cache
        h = inputs_embeds
        for layer in self.model.layers:
            out = cast("tuple[torch.Tensor, None]", layer(h))
            h = out[0]
        return SimpleNamespace(logits=self.lm_head(h), last_hidden_state=h)


class _LiveFakeViTEncoder(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        layers: list[nn.Module] = []
        for _ in range(3):
            lin = nn.Linear(8, 8)
            with torch.no_grad():
                lin.weight.normal_(0.0, 0.25, generator=gen)
                lin.bias.zero_()
            layers.append(lin)
        self.layer = nn.ModuleList(layers)


class _LiveFakeViT(nn.Module):
    def __init__(self, seed: int = 10) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=12, num_channels=3)
        self.stem = nn.Conv2d(3, 8, kernel_size=3, stride=3)
        self.encoder = _LiveFakeViTEncoder(seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.stem(pixel_values).flatten(2).transpose(1, 2)
        for blk in self.encoder.layer:
            proj = cast("torch.Tensor", blk(h))
            h = h + 0.2 * torch.tanh(proj)
        return SimpleNamespace(last_hidden_state=h)


class _LiveFakeConvNeXtEncoder(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        stages: list[nn.Module] = []
        for _ in range(3):
            conv = nn.Conv2d(8, 8, kernel_size=3, padding=1)
            with torch.no_grad():
                conv.weight.normal_(0.0, 0.25, generator=gen)
            stages.append(conv)
        self.stages = nn.ModuleList(stages)


class _LiveFakeConvNeXt(nn.Module):
    def __init__(self, seed: int = 20) -> None:
        super().__init__()
        self.config = SimpleNamespace(image_size=12, num_channels=3)
        self.stem = nn.Conv2d(3, 8, kernel_size=2, stride=2)
        self.encoder = _LiveFakeConvNeXtEncoder(seed)

    def forward(self, pixel_values: torch.Tensor) -> SimpleNamespace:
        h = self.stem(pixel_values)
        for stage in self.encoder.stages:
            proj = cast("torch.Tensor", stage(h))
            h = h + 0.2 * torch.tanh(proj)
        return SimpleNamespace(last_hidden_state=h)


def test_run_batch_live_mode_executes_real_hf_studies_and_atlas(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    loaded_specs: list[HFModelSpec] = []

    def _fake_model_loader(spec: HFModelSpec, *, task: str = "auto") -> nn.Module:
        _ = task
        loaded_specs.append(spec)
        if spec.repo_or_path in (DINOV2_FALLBACK_ID, DINOV3_MODEL_ID):
            return _LiveFakeViT(seed=10)
        if spec.repo_or_path == CONVNEXT_MODEL_ID:
            return _LiveFakeConvNeXt(seed=20)
        if spec.repo_or_path == QWEN_INSTRUCT_MODEL_ID:
            return _LiveFakeQwen(seed=77)
        if spec.repo_or_path == QWEN_BASE_MODEL_ID and spec.quantize_nf4:
            return _LiveFakeQwen(seed=55)
        return _LiveFakeQwen(seed=11)

    live_studies = (
        "vision-vit-vs-convnext",
        "qwen3b-base-vs-instruct",
        "qwen3b-bf16-vs-nf4",
        "qwen3b-lora-rank-sweep",
    )
    out_dir = tmp_path / "live_run"
    summary = run_batch(
        out_dir=out_dir,
        study_ids=live_studies,
        dry_run=False,
        seed=42,
        r2_prefix=None,
        allow_poweroff_fallback=False,
        model_loader=_fake_model_loader,
        probes=4,
        samples=4,
        max_layers=3,
        seq_len=3,
    )

    assert summary.dry_run is False
    assert summary.preempted is False
    assert summary.completed_studies == list(live_studies)
    assert summary.atlas_manifest_path is not None
    assert summary.atlas_manifest_path.is_file()
    assert summary.verified_checksum_count >= len(live_studies) * 5 + 1

    vision_report = read_report_parquet(
        out_dir / "reports" / "vision-vit-vs-convnext" / "layers.parquet"
    )
    assert vision_report.provenance.engine == "continuous"
    assert vision_report.max_msa_distance() > 0.0

    instruct_report = read_report_parquet(
        out_dir / "reports" / "qwen3b-base-vs-instruct" / "layers.parquet"
    )
    assert instruct_report.provenance.engine == "statistical"
    assert instruct_report.max_msa_distance() > 0.0

    nf4_report = read_report_parquet(out_dir / "reports" / "qwen3b-bf16-vs-nf4" / "layers.parquet")
    assert nf4_report.provenance.engine == "statistical"
    assert nf4_report.provenance.ad_backend == "central_fd"
    assert all(layer.ad_backend == "central_fd" for layer in nf4_report.layers)

    lora_report = read_report_parquet(
        out_dir / "reports" / "qwen3b-lora-rank-sweep" / "layers.parquet"
    )
    assert lora_report.provenance.engine == "statistical"
    assert lora_report.max_msa_distance() > 0.0
    assert any(spec.quantize_nf4 for spec in loaded_specs)


def test_upload_dir_to_hf_forwards_path_in_repo_and_ignore_patterns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded_uploads: list[dict[str, object]] = []

    class _FakeApi:
        def upload_folder(self, **kwargs: object) -> str:
            recorded_uploads.append(kwargs)
            return "commit-123"

    real_import = importlib.import_module

    def _fake_api(**_kw: object) -> _FakeApi:
        return _FakeApi()

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "huggingface_hub":
            return SimpleNamespace(HfApi=_fake_api)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)

    study_dir = tmp_path / "study"
    study_dir.mkdir()
    (study_dir / "layers.parquet").write_bytes(b"PAR1")
    (study_dir / ".completed.json").write_text("{}", encoding="utf-8")

    dry_msg = upload_dir_to_hf(
        study_dir,
        "org/dataset",
        path_in_repo="reports/study-1",
        ignore_patterns=[".completed.json"],
        dry_run=True,
    )
    assert "1 file(s)" in dry_msg
    assert "hf://datasets/org/dataset/reports/study-1" in dry_msg

    live_msg = upload_dir_to_hf(
        study_dir,
        "org/dataset",
        path_in_repo="reports/study-1",
        ignore_patterns=[".completed.json"],
        dry_run=False,
    )
    assert "1 file(s)" in live_msg
    assert len(recorded_uploads) == 1
    assert recorded_uploads[0]["path_in_repo"] == "reports/study-1"
    assert recorded_uploads[0]["ignore_patterns"] == [".completed.json"]


# ---------------------------------------------------------------------------
# Task 8: v0.3.0 Dual-Venv E2E 7B Runner, Secret-Scrubbed Eval & Leaderboard
# ---------------------------------------------------------------------------

_EXPECTED_LEADERBOARD_TOP_KEYS = {
    "schema_version",
    "generated_at_utc",
    "anchor_model",
    "gpu",
    "correlations",
    "entries",
}
_EXPECTED_CORRELATION_KEYS = {
    "ppl_vs_gsm8k_pearson",
    "ppl_vs_gsm8k_spearman",
    "d_sr_vs_gsm8k_pearson",
    "d_sr_vs_gsm8k_spearman",
}
_EXPECTED_ENTRY_KEYS = {
    "study_id",
    "variant",
    "family",
    "bits",
    "vram_gb",
    "wikitext2_ppl",
    "ppl_delta",
    "gsm8k_acc",
    "gsm8k_delta",
    "humaneval_pass1",
    "humaneval_delta",
    "mean_cka",
    "mean_msa_distance",
    "peak_msa_distance",
    "max_divergence_gap",
    "ad_backend",
    "degenerate_layers",
    "notes",
}


def test_scrub_eval_env_strips_all_secrets_and_preserves_safe_vars(tmp_path: Path) -> None:
    hf_cache_dir = str(tmp_path / "hf-cache")
    dirty = {
        "PATH": "/opt/venv-eval/bin:/usr/bin",
        "HOME": "/root",
        "CUDA_VISIBLE_DEVICES": "0",
        "HF_HOME": hf_cache_dir,
        "HF_ALLOW_CODE_EVAL": "1",
        "E2E_API_KEY": "secret-e2e-key",
        "E2E_AUTH_TOKEN": "secret-e2e-auth",
        "E2E_PROJECT_ID": "proj-secret",
        "E2E_NODE_ID": "node-secret",
        "E2E_CUSTOM_FLAG": "strip-me",
        "HF_TOKEN": "hf_secret_token",
        "HUGGING_FACE_HUB_TOKEN": "hf_hub_secret",
        "R2_ACCOUNT_ID": "acct-secret",
        "R2_ACCESS_KEY_ID": "r2-key",
        "R2_SECRET_ACCESS_KEY": "r2-secret",
        "R2_BUCKET": "my-bucket",
        "CLOUDFLARE_API_TOKEN": "cf-secret",
        "hf_token": "lowercase-secret",
        "r2_endpoint": "lowercase-r2",
    }

    cleaned = scrub_eval_env(dirty)

    assert cleaned["PATH"] == "/opt/venv-eval/bin:/usr/bin"
    assert cleaned["HOME"] == "/root"
    assert cleaned["CUDA_VISIBLE_DEVICES"] == "0"
    assert cleaned["HF_HOME"] == hf_cache_dir
    assert cleaned["HF_ALLOW_CODE_EVAL"] == "1"
    for key in (
        "E2E_API_KEY",
        "E2E_AUTH_TOKEN",
        "E2E_PROJECT_ID",
        "E2E_NODE_ID",
        "E2E_CUSTOM_FLAG",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "R2_ACCOUNT_ID",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
        "R2_BUCKET",
        "CLOUDFLARE_API_TOKEN",
        "hf_token",
        "r2_endpoint",
    ):
        assert key not in cleaned
    # Original mapping must never be mutated.
    assert "E2E_API_KEY" in dirty


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 16, d_model: int = 8) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(7)
        self.emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, vocab_size)
        with torch.no_grad():
            self.emb.weight.normal_(0.0, 1.0, generator=gen)
            self.proj.weight.normal_(0.0, 0.25, generator=gen)
            self.proj.bias.zero_()

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        return SimpleNamespace(logits=self.proj(self.emb(input_ids)))


class _TinyTokenizer:
    def __call__(
        self,
        text: str,
        *,
        return_tensors: str = "pt",
        add_special_tokens: bool = False,
    ) -> dict[str, torch.Tensor]:
        _ = (return_tensors, add_special_tokens)
        ids = [(ord(ch) % 16) for ch in text]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def test_compute_wikitext2_ppl_float64_sliding_window() -> None:
    model = _TinyCausalLM(vocab_size=16, d_model=8).eval()
    tokenizer = _TinyTokenizer()
    sample_texts = ["abcdefghij", "klmnopqrstuv"]
    joined = "\n\n".join(sample_texts)

    ppl_windowed = compute_wikitext2_ppl(
        model,
        tokenizer,
        max_length=10,
        stride=4,
        texts=sample_texts,
        device="cpu",
    )
    assert ppl_windowed > 1.0
    assert torch.isfinite(torch.tensor(ppl_windowed))

    # Full-window reference (single window covering the entire sequence) in float64.
    ids = tokenizer(joined)["input_ids"]
    with torch.no_grad():
        logits = model(ids).logits.to(torch.float64)
        shift_logits = logits[:, :-1, :].reshape(-1, 16)
        shift_labels = ids[:, 1:].reshape(-1)
        expected_nll = float(
            torch.nn.functional.cross_entropy(shift_logits, shift_labels, reduction="mean").item()
        )
    expected_ppl = float(torch.exp(torch.tensor(expected_nll, dtype=torch.float64)).item())

    ppl_full = compute_wikitext2_ppl(
        model,
        tokenizer,
        max_length=64,
        stride=16,
        texts=sample_texts,
        device="cpu",
    )
    assert ppl_full == pytest.approx(expected_ppl, rel=1e-10, abs=1e-10)
    # Float32 GEMM batch-shape rounding introduces ~1e-7 logit diff across window lengths.
    assert ppl_windowed == pytest.approx(expected_ppl, rel=1e-6, abs=1e-6)

    # In float64, sliding-window accumulation matches the full-sequence reference to ~1e-12.
    model_f64 = model.double()
    with torch.no_grad():
        logits_f64 = model_f64(ids).logits
        expected_nll_f64 = float(
            torch.nn.functional.cross_entropy(
                logits_f64[:, :-1, :].reshape(-1, 16),
                ids[:, 1:].reshape(-1),
                reduction="mean",
            ).item()
        )
    expected_ppl_f64 = float(torch.exp(torch.tensor(expected_nll_f64, dtype=torch.float64)).item())
    ppl_windowed_f64 = compute_wikitext2_ppl(
        model_f64,
        tokenizer,
        max_length=10,
        stride=4,
        texts=sample_texts,
        device="cpu",
    )
    assert ppl_windowed_f64 == pytest.approx(expected_ppl_f64, rel=1e-12, abs=1e-12)

    # Models accepting use_cache must receive use_cache=False on every sliding window.
    use_cache_flags: list[bool] = []

    class _CacheAwareCausalLM(nn.Module):
        def __init__(self, inner: _TinyCausalLM) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, *, use_cache: bool = True) -> SimpleNamespace:
            use_cache_flags.append(use_cache)
            return cast("SimpleNamespace", self.inner(input_ids=input_ids))

    cache_model = _CacheAwareCausalLM(model_f64).eval()
    ppl_cached_off = compute_wikitext2_ppl(
        cache_model,
        tokenizer,
        max_length=10,
        stride=4,
        texts=sample_texts,
        device="cpu",
    )
    assert ppl_cached_off == pytest.approx(ppl_windowed_f64, rel=1e-12, abs=1e-12)
    assert len(use_cache_flags) >= 2
    assert all(flag is False for flag in use_cache_flags)

    class _BaseModelKwargsWrapper(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def get_base_model(self) -> nn.Module:
            return self.inner

        def forward(self, *args: object, **kwargs: object) -> object:
            return self.inner(*args, **kwargs)

    wrapped_no_cache = _BaseModelKwargsWrapper(model_f64).eval()
    assert model_accepts_use_cache(wrapped_no_cache) is False
    ppl_wrapped = compute_wikitext2_ppl(
        wrapped_no_cache,
        tokenizer,
        max_length=10,
        stride=4,
        texts=sample_texts,
        device="cpu",
    )
    assert ppl_wrapped == pytest.approx(ppl_windowed_f64, rel=1e-12, abs=1e-12)

    class _PosOnlyUseCacheLM(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            use_cache: bool = True,  # noqa: FBT001, FBT002
            /,
            *,
            input_ids: torch.Tensor,
        ) -> object:
            _ = use_cache
            return self.inner(input_ids=input_ids)

    pos_only_model = _PosOnlyUseCacheLM(model_f64).eval()
    assert model_accepts_use_cache(pos_only_model) is False
    ppl_pos_only = compute_wikitext2_ppl(
        pos_only_model,
        tokenizer,
        max_length=10,
        stride=4,
        texts=sample_texts,
        device="cpu",
    )
    assert ppl_pos_only == pytest.approx(ppl_windowed_f64, rel=1e-12, abs=1e-12)


def test_run_lm_eval_uses_scrubbed_env_and_parses_results(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, object]] = []
    out_dir = tmp_path / "lm_eval_out"

    def _fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        captured.append({"cmd": cmd, "kwargs": kwargs})
        task_name = cmd[cmd.index("--tasks") + 1]
        task_out = Path(cmd[cmd.index("--output_path") + 1])
        task_out.mkdir(parents=True, exist_ok=True)
        if task_name == "gsm8k":
            payload = {"results": {"gsm8k": {"exact_match,strict-match": 0.875}}}
        else:
            payload = {"results": {"humaneval": {"pass@1,create_test": 0.75}}}
        (task_out / "results_2026-12-29.json").write_text(json.dumps(payload), encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr("scripts.e2e.eval_downstream.subprocess.run", _fake_run)

    raw_env = {
        "PATH": "/opt/venv-eval/bin:/usr/bin",
        "HF_ALLOW_CODE_EVAL": "1",
        "E2E_API_KEY": "must-strip",
        "E2E_AUTH_TOKEN": "must-strip",
        "E2E_PROJECT_ID": "must-strip",
        "E2E_NODE_ID": "must-strip",
        "HF_TOKEN": "must-strip",
        "HUGGING_FACE_HUB_TOKEN": "must-strip",
        "R2_SECRET_ACCESS_KEY": "must-strip",
        "CLOUDFLARE_API_TOKEN": "must-strip",
    }
    scores = run_lm_eval(
        model_args="pretrained=Qwen/Qwen2.5-7B-Instruct",
        output_dir=out_dir,
        tasks=("gsm8k", "humaneval"),
        eval_bin=DEFAULT_EVAL_BIN,
        limit=8,
        env=raw_env,
        dry_run=False,
    )

    assert len(captured) == 2
    secret_keys = (
        "E2E_API_KEY",
        "E2E_AUTH_TOKEN",
        "E2E_PROJECT_ID",
        "E2E_NODE_ID",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "R2_SECRET_ACCESS_KEY",
        "CLOUDFLARE_API_TOKEN",
    )

    # First call: gsm8k (5-shot, NO code-eval env or unsafe-code flag).
    gsm_cmd = cast("list[str]", captured[0]["cmd"])
    gsm_kwargs = cast("dict[str, object]", captured[0]["kwargs"])
    gsm_env = cast("dict[str, str]", gsm_kwargs["env"])
    assert gsm_cmd[0] == DEFAULT_EVAL_BIN
    assert gsm_cmd[gsm_cmd.index("--tasks") + 1] == "gsm8k"
    assert gsm_cmd[gsm_cmd.index("--num_fewshot") + 1] == "5"
    assert "--confirm_run_unsafe_code" not in gsm_cmd
    assert "HF_ALLOW_CODE_EVAL" not in gsm_env
    assert gsm_cmd[gsm_cmd.index("--limit") + 1] == "8"
    assert gsm_kwargs.get("shell", False) is False
    for secret_key in secret_keys:
        assert secret_key not in gsm_env

    # Second call: humaneval (0-shot, WITH code-eval env and unsafe-code flag).
    he_cmd = cast("list[str]", captured[1]["cmd"])
    he_kwargs = cast("dict[str, object]", captured[1]["kwargs"])
    he_env = cast("dict[str, str]", he_kwargs["env"])
    assert he_cmd[0] == DEFAULT_EVAL_BIN
    assert he_cmd[he_cmd.index("--tasks") + 1] == "humaneval"
    assert he_cmd[he_cmd.index("--num_fewshot") + 1] == "0"
    assert "--confirm_run_unsafe_code" in he_cmd
    assert he_env["HF_ALLOW_CODE_EVAL"] == "1"
    assert he_cmd[he_cmd.index("--limit") + 1] == "8"
    assert he_kwargs.get("shell", False) is False
    for secret_key in secret_keys:
        assert secret_key not in he_env

    assert scores.gsm8k_acc == pytest.approx(87.5)
    assert scores.humaneval_pass1 == pytest.approx(75.0)
    reparsed = parse_lm_eval_results(out_dir)
    assert reparsed == scores

    # Comma-joined tasks must fail closed so gsm8k/humaneval isolation cannot be bypassed.
    with pytest.raises(ValueError, match="without commas"):
        run_lm_eval(
            model_args="pretrained=Qwen/Qwen2.5-7B-Instruct",
            output_dir=out_dir,
            tasks=("gsm8k,humaneval",),
            dry_run=True,
        )


def test_run_lm_eval_rejects_invalid_tasks_and_parameters(tmp_path: Path) -> None:
    out_dir = tmp_path / "lm_eval_invalid"
    with pytest.raises(ValueError, match="Invalid lm_eval task name"):
        run_lm_eval(
            model_args="pretrained=Qwen/Qwen2.5-7B-Instruct",
            output_dir=out_dir,
            tasks=("../escape", "humaneval"),
            dry_run=True,
        )
    with pytest.raises(ValueError, match="num_fewshot_gsm8k"):
        run_lm_eval(
            model_args="pretrained=Qwen/Qwen2.5-7B-Instruct",
            output_dir=out_dir,
            tasks=("gsm8k",),
            num_fewshot_gsm8k=-1,
            dry_run=True,
        )
    with pytest.raises(ValueError, match="timeout_s"):
        run_lm_eval(
            model_args="pretrained=Qwen/Qwen2.5-7B-Instruct",
            output_dir=out_dir,
            tasks=("gsm8k",),
            timeout_s=0.0,
            dry_run=True,
        )


def _write_mock_study_summary(  # noqa: PLR0913
    atlas_dir: Path,
    study_id: str,
    *,
    mean_cka: float,
    mean_msa: float,
    peak_msa: float,
    max_gap: float,
    ad_backend: str = "central_fd",
    degenerate_flags: tuple[bool, ...] = (False, False),
) -> Path:
    study_dir = atlas_dir / study_id
    study_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "schema_version": "1.0.0",
        "study_id": study_id,
        "title": study_id,
        "description": "mock",
        "provenance": {"ad_backend": ad_backend},
        "metrics_summary": {
            "layer_count": len(degenerate_flags),
            "sample_count": 4,
            "max_msa_distance": peak_msa,
            "mean_msa_distance": mean_msa,
            "mean_msa_similarity": 1.0 - mean_msa,
            "mean_cka_linear": mean_cka,
            "max_divergence_gap": max_gap,
            "top_distorted_layer_names": ["layer0"],
        },
        "layers": [
            {"layer_idx": idx, "degenerate_flag": flag} for idx, flag in enumerate(degenerate_flags)
        ],
    }
    path = study_dir / "summary.json"
    path.write_text(json.dumps(summary), encoding="utf-8")
    return path


def test_build_leaderboard_correlations_schema_parity_and_sha256sums(tmp_path: Path) -> None:
    # Exact correlation math including ties and degenerate zero-variance vectors.
    assert compute_pearson([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) == pytest.approx(1.0)
    assert compute_pearson([1.0, 2.0, 3.0], [6.0, 4.0, 2.0]) == pytest.approx(-1.0)
    assert compute_pearson([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) is None
    assert compute_pearson([1.0], [2.0]) is None
    assert compute_spearman([1.0, 2.0, 2.0, 4.0], [10.0, 20.0, 20.0, 40.0]) == pytest.approx(1.0)
    assert compute_spearman([1.0, 2.0, 3.0, 4.0], [40.0, 20.0, 30.0, 10.0]) == pytest.approx(-0.8)

    atlas_dir = tmp_path / "atlas"
    evals_dir = tmp_path / "evals"
    evals_dir.mkdir(parents=True)
    atlas_dir.mkdir(parents=True)
    manifest_file = atlas_dir / "manifest.json"
    manifest_file.write_text("{}", encoding="utf-8")
    sums_file = atlas_dir / "SHA256SUMS.txt"
    sums_file.write_text(
        f"{hashlib.sha256(b'{}').hexdigest()}  manifest.json\n",
        encoding="utf-8",
    )

    _write_mock_study_summary(
        atlas_dir,
        "qwen7b-bf16-vs-w8a8",
        mean_cka=0.98,
        mean_msa=0.10,
        peak_msa=0.20,
        max_gap=0.15,
        degenerate_flags=(False, False),
    )
    _write_mock_study_summary(
        atlas_dir,
        "qwen7b-bf16-vs-nf4",
        mean_cka=0.90,
        mean_msa=0.40,
        peak_msa=0.60,
        max_gap=0.50,
        degenerate_flags=(True, False),
    )
    _write_mock_study_summary(
        atlas_dir,
        "qwen7b-bf16-vs-gguf-q2k",
        mean_cka=0.70,
        mean_msa=0.75,
        peak_msa=0.95,
        max_gap=0.80,
        degenerate_flags=(True, True),
    )
    _write_mock_study_summary(
        atlas_dir,
        "qwen7b-base-vs-instruct",
        mean_cka=0.92,
        mean_msa=0.25,
        peak_msa=0.45,
        max_gap=0.30,
        ad_backend="exact_dual_jvp",
        degenerate_flags=(False, False),
    )

    anchor_eval = {
        "variant": "bf16-anchor",
        "family": "quantization",
        "bits": 16.0,
        "vram_gb": 15.2,
        "wikitext2_ppl": 6.0,
        "gsm8k_acc": 90.0,
        "humaneval_pass1": 80.0,
        "notes": "BF16 anchor",
    }
    (evals_dir / "anchor.json").write_text(json.dumps(anchor_eval), encoding="utf-8")

    eval_payloads = {
        "qwen7b-bf16-vs-w8a8": {
            "study_id": "qwen7b-bf16-vs-w8a8",
            "variant": "w8a8",
            "family": "quantization",
            "bits": 8.0,
            "vram_gb": 8.2,
            "wikitext2_ppl": 6.1,
            "gsm8k_acc": 88.0,
            "humaneval_pass1": 78.0,
            "notes": "INT8 control",
        },
        "qwen7b-bf16-vs-nf4": {
            "study_id": "qwen7b-bf16-vs-nf4",
            "variant": "nf4-bnb",
            "family": "quantization",
            "bits": 4.0,
            "vram_gb": 5.4,
            "wikitext2_ppl": 6.5,
            "gsm8k_acc": 78.0,
            "humaneval_pass1": 70.0,
            "notes": "NF4 warp",
        },
        "qwen7b-bf16-vs-gguf-q2k": {
            "study_id": "qwen7b-bf16-vs-gguf-q2k",
            "variant": "gguf-q2k",
            "family": "quantization",
            "bits": 2.5,
            "vram_gb": 3.1,
            "wikitext2_ppl": 9.8,
            "gsm8k_acc": 35.0,
            "humaneval_pass1": 22.0,
            "notes": "2-bit collapse",
        },
        "qwen7b-base-vs-instruct": {
            "study_id": "qwen7b-base-vs-instruct",
            "variant": "base-vs-instruct",
            "family": "lineage",
            "bits": 16.0,
            "vram_gb": 15.2,
            "wikitext2_ppl": None,
            "gsm8k_acc": None,
            "humaneval_pass1": None,
            "notes": "lineage shift",
        },
    }
    for sid, rec in eval_payloads.items():
        (evals_dir / f"{sid}.json").write_text(json.dumps(rec), encoding="utf-8")

    out_path = atlas_dir / "leaderboard.json"
    dataset = build_leaderboard(
        atlas_dir=atlas_dir,
        evals_dir=evals_dir,
        out_path=out_path,
        anchor_model="Qwen/Qwen2.5-7B-Instruct",
        gpu="NVIDIA A100-SXM4-80GB",
        anchor_eval_path=evals_dir / "anchor.json",
    )

    assert out_path.is_file()
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(raw.keys()) == _EXPECTED_LEADERBOARD_TOP_KEYS
    assert set(raw["correlations"].keys()) == _EXPECTED_CORRELATION_KEYS
    assert raw["schema_version"] == "1.0.0"
    assert len(raw["entries"]) == 5
    for entry in raw["entries"]:
        assert set(entry.keys()) == _EXPECTED_ENTRY_KEYS

    corrs = cast("dict[str, float | None]", dataset["correlations"])
    assert corrs["d_sr_vs_gsm8k_spearman"] == pytest.approx(-1.0)
    assert corrs["ppl_vs_gsm8k_spearman"] == pytest.approx(-1.0)
    assert compute_correlations(raw["entries"]) == corrs

    nf4_row = next(e for e in raw["entries"] if e["study_id"] == "qwen7b-bf16-vs-nf4")
    assert nf4_row["ppl_delta"] == pytest.approx(0.5)
    assert nf4_row["gsm8k_delta"] == pytest.approx(-12.0)
    assert nf4_row["humaneval_delta"] == pytest.approx(-10.0)
    assert nf4_row["degenerate_layers"] == 1

    # SHA256SUMS.txt includes leaderboard.json idempotently and verifies cleanly.
    update_sha256sums_with_file(sums_file, out_path, atlas_dir)
    lines = [line for line in sums_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    lb_lines = [line for line in lines if line.endswith("  leaderboard.json")]
    assert len(lb_lines) == 1
    assert verify_sha256sums(sums_file, atlas_dir) == 2

    # Invalid study_id traversal fails closed.
    bad_eval = dict(eval_payloads["qwen7b-bf16-vs-nf4"], study_id="../escape")
    (evals_dir / "qwen7b-bf16-vs-nf4.json").write_text(json.dumps(bad_eval), encoding="utf-8")
    with pytest.raises(ValueError, match="study_id"):
        build_leaderboard(
            atlas_dir=atlas_dir,
            evals_dir=evals_dir,
            out_path=out_path,
            anchor_model="Qwen/Qwen2.5-7B-Instruct",
            gpu="NVIDIA A100-SXM4-80GB",
        )


def test_prune_hf_cache_for_repo_safe_pruning_and_traversal_guard(tmp_path: Path) -> None:
    hf_home = tmp_path / "hf_home"
    hub_dir = hf_home / "hub"
    target_dir = hub_dir / "models--org--model-a" / "snapshots" / "abc"
    keep_dir = hub_dir / "models--org--model-b" / "snapshots" / "def"
    outside_dir = tmp_path / "outside_secret"
    target_dir.mkdir(parents=True)
    keep_dir.mkdir(parents=True)
    outside_dir.mkdir(parents=True)
    (target_dir / "weights.safetensors").write_bytes(b"x" * 1024)
    (keep_dir / "weights.safetensors").write_bytes(b"y" * 512)
    (outside_dir / "keep.txt").write_text("do-not-delete", encoding="utf-8")

    # Symlink masquerading as a cached repo must never follow outside hub_dir.
    symlink_repo = hub_dir / "models--org--symlink-evil"
    symlink_repo.symlink_to(outside_dir)

    reclaimed = prune_hf_cache_for_repo("org/model-a", hf_home=hf_home)
    assert reclaimed == 1024
    assert not (hub_dir / "models--org--model-a").exists()
    assert (keep_dir / "weights.safetensors").is_file()

    reclaimed_symlink = prune_hf_cache_for_repo("org/symlink-evil", hf_home=hf_home)
    assert reclaimed_symlink == 0
    assert (outside_dir / "keep.txt").is_file()

    with pytest.raises(ValueError, match="Invalid Hugging Face repo_id"):
        prune_hf_cache_for_repo("../evil/repo", hf_home=hf_home)


def test_v030_atomic_resume_skips_completed_studies(tmp_path: Path) -> None:
    out_dir = tmp_path / "v030_resume"
    s1, s2, s3 = V030_STUDY_IDS[0], V030_STUDY_IDS[1], V030_STUDY_IDS[2]

    res1 = run_v030_batch(
        out_dir=out_dir,
        study_ids=[s1, s2],
        dry_run=True,
        seed=42,
        allow_poweroff_fallback=False,
    )
    assert res1.completed_studies == [s1, s2]
    assert res1.skipped_studies == []

    layers_s1 = out_dir / "reports" / s1 / "layers.parquet"
    mtime_s1 = layers_s1.stat().st_mtime_ns
    time.sleep(0.02)

    res2 = run_v030_batch(
        out_dir=out_dir,
        study_ids=[s1, s2, s3],
        dry_run=True,
        seed=42,
        allow_poweroff_fallback=False,
    )
    assert res2.skipped_studies == [s1, s2]
    assert res2.completed_studies == [s3]
    assert layers_s1.stat().st_mtime_ns == mtime_s1
    assert (out_dir / "reports" / s3 / ".completed.json").is_file()


def test_runtime_watchdog_fires_terminate_e2e_node_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []
    fired = threading.Event()

    def _fake_terminate(
        cfg: E2EKillSwitchConfig,
        *,
        dry_run: bool = False,
        allow_poweroff_fallback: bool = True,
    ) -> TerminationResult:
        calls.append(
            {
                "node_id": cfg.node_id,
                "dry_run": dry_run,
                "allow_poweroff_fallback": allow_poweroff_fallback,
            }
        )
        fired.set()
        return TerminationResult(
            api_terminated=True,
            attempts=1,
            status_code=200,
            poweroff_fallback_triggered=False,
            message="terminated",
        )

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.terminate_e2e_node", _fake_terminate)

    ks_cfg = E2EKillSwitchConfig(
        api_key="k",
        auth_token="t",  # noqa: S106
        project_id="p",
        node_id="watchdog-node",
    )
    with RuntimeWatchdog(max_runtime_s=0.05, kill_switch_cfg=ks_cfg, dry_run=False) as wd:
        assert fired.wait(timeout=2.0)
        # Subsequent manual trigger must be idempotent (single terminate call).
        wd.trigger_once()

    assert len(calls) == 1
    assert calls[0]["node_id"] == "watchdog-node"

    # Normal exit before expiry cancels the timer cleanly.
    calls.clear()
    with RuntimeWatchdog(max_runtime_s=5.0, kill_switch_cfg=ks_cfg, dry_run=False):
        pass
    time.sleep(0.05)
    assert calls == []


def test_v030_pinned_study_ids_and_smoke_check_dry_run(tmp_path: Path) -> None:
    expected_ids = (
        "qwen7b-bf16-vs-nf4",
        "qwen7b-bf16-vs-w8a8",
        "qwen7b-bf16-vs-fp8",
        "qwen7b-bf16-vs-w4a16",
        "qwen7b-bf16-vs-gptq-int4",
        "qwen7b-bf16-vs-gguf-q4km",
        "qwen7b-bf16-vs-gguf-q2k",
        "qwen7b-math-vs-r1-distill",
        "r1-distill-7b-bf16-vs-nf4",
        "qwen7b-instruct-vs-abliterated",
        "qwen7b-base-vs-instruct",
    )
    assert tuple(spec.study_id for spec in V030_STUDY_SPECS) == expected_ids
    assert set(V030_STUDY_IDS) == set(expected_ids)
    assert len(V030_STUDY_IDS) == 11

    by_id = {spec.study_id: spec for spec in V030_STUDY_SPECS}
    assert by_id["qwen7b-math-vs-r1-distill"].model_a.repo_or_path == "Qwen/Qwen2.5-Math-7B"
    assert (
        by_id["qwen7b-math-vs-r1-distill"].model_b.repo_or_path
        == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
    )
    assert by_id["qwen7b-bf16-vs-gguf-q4km"].model_b.gguf_file == "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    assert by_id["qwen7b-bf16-vs-gguf-q2k"].model_b.gguf_file == "Qwen2.5-7B-Instruct-Q2_K.gguf"
    assert by_id["qwen7b-bf16-vs-nf4"].model_b.quantize_nf4 is True

    out_dir = tmp_path / "smoke_dry"
    rc = v030_main(["--smoke-check", "--dry-run", "--out", str(out_dir)])
    assert rc == 0
    smoke_json = json.loads((out_dir / "smoke_check.json").read_text(encoding="utf-8"))
    assert len(smoke_json["checks"]) == 6
    assert smoke_json["overall_ok"] is True


def test_v030_quant_study_dry_run_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "v030_dry_run"
    rc = v030_main(["--dry-run", "--out", str(out_dir), "--seed", "42"])
    assert rc == 0

    atlas_dir = out_dir / "atlas"
    manifest = AtlasManifest.model_validate_json(
        (atlas_dir / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.study_count == 11
    assert {entry.study_id for entry in manifest.studies} == set(V030_STUDY_IDS)

    lb_path = atlas_dir / "leaderboard.json"
    assert lb_path.is_file()
    lb_payload = json.loads(lb_path.read_text(encoding="utf-8"))
    assert set(lb_payload.keys()) == _EXPECTED_LEADERBOARD_TOP_KEYS
    assert set(lb_payload["correlations"].keys()) == _EXPECTED_CORRELATION_KEYS
    assert len(lb_payload["entries"]) == 12  # 11 studies + BF16 anchor
    for entry in lb_payload["entries"]:
        assert set(entry.keys()) == _EXPECTED_ENTRY_KEYS

    for sid in V030_STUDY_IDS:
        assert (out_dir / "reports" / sid / ".completed.json").is_file()
        study_atlas = atlas_dir / sid
        assert verify_sha256sums(study_atlas / "SHA256SUMS.txt", study_atlas) == 4

    root_count = verify_sha256sums(atlas_dir / "SHA256SUMS.txt", atlas_dir)
    assert root_count >= 11 * 5 + 2  # 11 studies * 5 files + manifest.json + leaderboard.json
    sums_text = (atlas_dir / "SHA256SUMS.txt").read_text(encoding="utf-8")
    assert "  leaderboard.json" in sums_text


def test_resolve_lm_eval_backend_and_args_per_quant_format() -> None:
    by_id = {spec.study_id: spec for spec in V030_STUDY_SPECS}

    bf16_backend, bf16_args = resolve_lm_eval_backend_and_args(by_id["qwen7b-bf16-vs-nf4"].model_a)
    assert bf16_backend == "vllm"
    assert bf16_args == "pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=bfloat16"

    nf4_backend, nf4_args = resolve_lm_eval_backend_and_args(by_id["qwen7b-bf16-vs-nf4"].model_b)
    assert nf4_backend == "hf"
    assert nf4_args == (
        "pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=float32,"
        "load_in_4bit=True,bnb_4bit_quant_type=nf4,"
        "bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=float32"
    )

    nf4_auto_backend, nf4_auto_args = resolve_lm_eval_backend_and_args(
        HFModelSpec(repo_or_path=QWEN7B_INSTRUCT_ID, quantize_nf4=True, dtype="auto")
    )
    assert nf4_auto_backend == "hf"
    assert nf4_auto_args == (
        "pretrained=Qwen/Qwen2.5-7B-Instruct,dtype=bfloat16,"
        "load_in_4bit=True,bnb_4bit_quant_type=nf4,"
        "bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=bfloat16"
    )

    gguf_backend, gguf_args = resolve_lm_eval_backend_and_args(
        by_id["qwen7b-bf16-vs-gguf-q4km"].model_b,
        tokenizer_repo=by_id["qwen7b-bf16-vs-gguf-q4km"].model_a.repo_or_path,
    )
    assert gguf_backend == "hf"
    assert gguf_args == (
        "pretrained=bartowski/Qwen2.5-7B-Instruct-GGUF,dtype=bfloat16,"
        "gguf_file=Qwen2.5-7B-Instruct-Q4_K_M.gguf,"
        "tokenizer=Qwen/Qwen2.5-7B-Instruct"
    )

    gptq_backend, gptq_args = resolve_lm_eval_backend_and_args(
        by_id["qwen7b-bf16-vs-gptq-int4"].model_b
    )
    assert gptq_backend == "vllm"
    assert gptq_args == "pretrained=Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4,dtype=auto"


def _make_mock_diff_report(study_id: str, spec_a: HFModelSpec, spec_b: HFModelSpec) -> object:
    from manifolddiff.io.schema import (  # noqa: PLC0415
        DiffReport,
        LayerMetricsRecord,
        ProvenanceMetadata,
    )

    return DiffReport(
        study_id=study_id,
        title="mock",
        description="mock",
        provenance=ProvenanceMetadata(
            pytorch_version=torch.__version__,
            device="cpu",
            dtype="float32",
            seed=42,
            engine="statistical",
            ad_backend="central_fd",
            damping_eps=1e-5,
            probe_count=4,
            sample_count=4,
            model_a_id=spec_a.repo_or_path,
            model_b_id=spec_b.repo_or_path,
        ),
        layers=[
            LayerMetricsRecord(
                study_id=study_id,
                layer_idx=0,
                layer_name="layer0",
                msa_distance=0.2,
                msa_similarity=0.8,
                msa_ci_low=0.1,
                msa_ci_high=0.3,
                hilbert_distance=0.2,
                cka_linear=0.95,
                cka_rbf=0.94,
                rsa_spearman=0.9,
                divergence_gap=0.15,
                airm_distance=0.2,
                log_euclid_distance=0.2,
                bures_w_distance=0.2,
                cond_a=1.0,
                cond_b=1.2,
                logdet_a=0.0,
                logdet_b=0.1,
                eff_rank_a=2.0,
                eff_rank_b=2.0,
                top_gen_eigvals=[1.0, 0.5],
                ad_backend="central_fd",
                degenerate_flag=False,
            )
        ],
    )


def _install_live_eval_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    events: list[str],
    tok_calls: list[str],
    lm_eval_calls: list[dict[str, object]],
) -> None:
    real_import = importlib.import_module

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(repo: str, **_kw: object) -> object:
            tok_calls.append(repo)
            return _TinyTokenizer()

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "transformers":
            return SimpleNamespace(AutoTokenizer=_FakeAutoTokenizer)
        return real_import(name, package)

    def _fake_load_hf(spec: HFModelSpec, *, task: str = "causal-lm") -> nn.Module:
        _ = task
        events.append(f"load:{spec.repo_or_path}")
        return _TinyCausalLM().eval()

    def _fake_ppl(_model: nn.Module, _tok: object) -> float:
        events.append("wikitext2_ppl")
        return 6.25

    def _fake_lm_eval(**kwargs: object) -> EvalScores:
        lm_eval_calls.append(dict(kwargs))
        return EvalScores(gsm8k_acc=85.5, humaneval_pass1=76.0)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.gc.collect",
        lambda: (events.append("gc.collect"), 0)[1],
    )

    def _fake_device_name(_idx: int = 0) -> str:
        return "NVIDIA A100-SXM4-80GB"

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.torch.cuda.is_available", lambda: True)
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.torch.cuda.get_device_name",
        _fake_device_name,
    )
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.torch.cuda.empty_cache",
        lambda: events.append("cuda.empty_cache"),
    )
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.torch.cuda.reset_peak_memory_stats",
        lambda: events.append("cuda.reset_peak_memory_stats"),
    )
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.load_hf_model", _fake_load_hf)
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.compute_wikitext2_ppl", _fake_ppl)
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.measure_cuda_vram_gb",
        lambda: (events.append("measure_vram"), 4.9)[1],
    )
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.run_lm_eval", _fake_lm_eval)


def test_live_eval_resets_cuda_peak_memory_and_routes_gguf_tokenizer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []
    tok_calls: list[str] = []
    lm_eval_calls: list[dict[str, object]] = []
    _install_live_eval_stubs(
        monkeypatch,
        events=events,
        tok_calls=tok_calls,
        lm_eval_calls=lm_eval_calls,
    )

    study_id = "qwen7b-bf16-vs-gguf-q4km"
    by_id = {spec.study_id: spec for spec in V030_STUDY_SPECS}
    gguf_spec = by_id[study_id]

    def _fake_diff_hf(spec_a: HFModelSpec, spec_b: HFModelSpec, **_kw: object) -> object:
        return _make_mock_diff_report(study_id, spec_a, spec_b)

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_diff_hf)

    summary = run_v030_batch(
        out_dir=tmp_path / "live_gguf_vram",
        study_ids=[study_id],
        dry_run=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert summary.completed_studies == [study_id]

    # Anchor eval runs first (reset -> load anchor -> ppl -> vram -> cleanup),
    # then GGUF variant eval runs (reset -> load gguf -> ppl -> vram -> cleanup).
    assert events[:9] == [
        "gc.collect",
        "cuda.empty_cache",
        "cuda.reset_peak_memory_stats",
        f"load:{QWEN7B_INSTRUCT_ID}",
        "wikitext2_ppl",
        "measure_vram",
        "gc.collect",
        "cuda.empty_cache",
        "cuda.reset_peak_memory_stats",
    ]
    assert events[9:18] == [
        "gc.collect",
        "cuda.empty_cache",
        "cuda.reset_peak_memory_stats",
        f"load:{gguf_spec.model_b.repo_or_path}",
        "wikitext2_ppl",
        "measure_vram",
        "gc.collect",
        "cuda.empty_cache",
        "cuda.reset_peak_memory_stats",
    ]
    # Both anchor and GGUF tokenizer loads must use Qwen/Qwen2.5-7B-Instruct (fallback for GGUF).
    assert tok_calls == [QWEN7B_INSTRUCT_ID, QWEN7B_INSTRUCT_ID]
    assert len(lm_eval_calls) == 2
    assert lm_eval_calls[0]["model_backend"] == "vllm"
    assert lm_eval_calls[1]["model_backend"] == "hf"
    assert f"tokenizer={QWEN7B_INSTRUCT_ID}" in str(lm_eval_calls[1]["model_args"])
    assert f"gguf_file={gguf_spec.model_b.gguf_file}" in str(lm_eval_calls[1]["model_args"])


def test_v030_live_mode_fails_closed_without_killswitch_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for key in ("E2E_API_KEY", "E2E_AUTH_TOKEN", "E2E_PROJECT_ID", "E2E_NODE_ID"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ValueError, match="E2E kill-switch"):
        run_v030_batch(
            out_dir=tmp_path / "live_no_ks",
            study_ids=[V030_STUDY_IDS[0]],
            dry_run=False,
        )

    # Explicit --allow-no-killswitch CLI opt-out allows live run without E2E_* env vars.
    study_id = V030_STUDY_IDS[0]

    def _fake_diff_hf(spec_a: HFModelSpec, spec_b: HFModelSpec, **_kw: object) -> object:
        return _make_mock_diff_report(study_id, spec_a, spec_b)

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_diff_hf)
    rc = v030_main(
        [
            "--out",
            str(tmp_path / "live_opt_out"),
            "--studies",
            study_id,
            "--skip-eval",
            "--skip-prune",
            "--allow-no-killswitch",
        ]
    )
    assert rc == 0


def test_runtime_watchdog_concurrent_trigger_waits_for_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    second_returned = threading.Event()
    call_count = 0

    def _slow_terminate(
        cfg: E2EKillSwitchConfig,
        *,
        dry_run: bool = False,
        allow_poweroff_fallback: bool = True,
    ) -> TerminationResult:
        nonlocal call_count
        _ = (dry_run, allow_poweroff_fallback)
        call_count += 1
        started.set()
        assert release.wait(timeout=2.0)
        return TerminationResult(
            api_terminated=True,
            attempts=1,
            status_code=200,
            poweroff_fallback_triggered=False,
            message=f"terminated-{cfg.node_id}",
        )

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.terminate_e2e_node", _slow_terminate)
    ks_cfg = E2EKillSwitchConfig(
        api_key="k",
        auth_token="t",  # noqa: S106
        project_id="p",
        node_id="concurrent-node",
    )
    wd = RuntimeWatchdog(max_runtime_s=10.0, kill_switch_cfg=ks_cfg, dry_run=False)
    results: list[TerminationResult | None] = []

    t1 = threading.Thread(target=lambda: results.append(wd.trigger_once()))
    t1.start()
    assert started.wait(timeout=2.0)

    def _call_second() -> None:
        results.append(wd.trigger_once())
        second_returned.set()

    t2 = threading.Thread(target=_call_second)
    t2.start()
    time.sleep(0.05)
    assert not second_returned.is_set()

    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert second_returned.is_set()
    assert call_count == 1
    assert len(results) == 2
    assert results[0] == results[1]
    assert results[0] is not None
    assert results[0].message == "terminated-concurrent-node"


def test_runtime_watchdog_sigterm_raises_preemption_and_finally_terminates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminate_calls: list[str] = []

    def _fake_terminate(
        cfg: E2EKillSwitchConfig,
        *,
        dry_run: bool = False,
        allow_poweroff_fallback: bool = True,
    ) -> TerminationResult:
        _ = (dry_run, allow_poweroff_fallback)
        terminate_calls.append(cfg.node_id)
        return TerminationResult(
            api_terminated=True,
            attempts=1,
            status_code=200,
            poweroff_fallback_triggered=False,
            message="terminated-after-preemption",
        )

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.terminate_e2e_node", _fake_terminate)

    # Directly verify SIGTERM handler raises PreemptionError without calling terminate_e2e_node.
    ks_cfg = E2EKillSwitchConfig(
        api_key="k",
        auth_token="t",  # noqa: S106
        project_id="p",
        node_id="sigterm-node",
    )
    with RuntimeWatchdog(max_runtime_s=10.0, kill_switch_cfg=ks_cfg, dry_run=False) as wd:
        with pytest.raises(PreemptionError, match="Preempted by signal"):
            os.kill(os.getpid(), signal.SIGTERM)
        assert wd.preempted is True
        assert terminate_calls == []

    # Verify run_v030_batch catches PreemptionError and triggers kill-switch in finally:.
    monkeypatch.setenv("E2E_API_KEY", "k")
    monkeypatch.setenv("E2E_AUTH_TOKEN", "t")
    monkeypatch.setenv("E2E_PROJECT_ID", "p")
    monkeypatch.setenv("E2E_NODE_ID", "batch-sigterm-node")

    def _sigterm_during_study(_spec: object, *, seed: int) -> object:
        _ = seed
        os.kill(os.getpid(), signal.SIGTERM)
        msg = "unreachable"
        raise AssertionError(msg)

    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study._run_dry_v030_study", _sigterm_during_study
    )
    summary = run_v030_batch(
        out_dir=tmp_path / "sigterm_batch",
        study_ids=[V030_STUDY_IDS[0]],
        dry_run=True,
        allow_poweroff_fallback=False,
    )
    assert summary.preempted is True
    assert summary.completed_studies == []
    assert terminate_calls == ["batch-sigterm-node"]
    assert summary.termination_result is not None
    assert summary.termination_result.message == "terminated-after-preemption"


def test_smoke_check_fd_ulp_sweep_runs_on_loaded_qwen_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # _LiveFakeQwen's 0.25-std / 0.3*tanh residual block is calibrated for its default d_model=12.
    fake_qwen_bf16 = _LiveFakeQwen(vocab=48, seed=3).to(torch.bfloat16).eval()
    direct_res = run_fd_ulp_sweep(fake_qwen_bf16)
    assert direct_res["name"] == "fd_ulp_sweep"
    assert direct_res["status"] == "pass"
    detail = str(direct_res["detail"])
    assert "model.layers.0" in detail
    assert "model.layers.2" in detail
    for mult_tag in ("'4x'", "'6x'", "'8x'"):
        assert mult_tag in detail

    loaded_specs: list[HFModelSpec] = []

    def _fake_load(spec: HFModelSpec, *, task: str = "causal-lm") -> nn.Module:
        assert task == "causal-lm"
        loaded_specs.append(spec)
        return _LiveFakeQwen(vocab=48, seed=5).to(torch.bfloat16).eval()

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.load_hf_model", _fake_load)
    loaded_res = run_fd_ulp_sweep()
    assert loaded_res["status"] == "pass"
    assert len(loaded_specs) == 1
    assert loaded_specs[0].repo_or_path == QWEN7B_INSTRUCT_ID
    assert loaded_specs[0].dtype == "bfloat16"


def test_v030_live_completion_marker_waits_for_eval_and_resume_checks_eval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_id = V030_STUDY_IDS[0]
    out_dir = tmp_path / "live_order"
    events: list[str] = []

    def _fake_diff_hf(
        spec_a: HFModelSpec,
        spec_b: HFModelSpec,
        **_kw: object,
    ) -> object:
        events.append("diff")
        return _make_mock_diff_report(study_id, spec_a, spec_b)

    def _fake_anchor(evals_dir: Path, **_kw: object) -> None:
        events.append("anchor_eval")
        (evals_dir / "anchor.json").write_text(
            json.dumps(
                {
                    "variant": "bf16-anchor",
                    "family": "quantization",
                    "bits": 16.0,
                    "vram_gb": 15.2,
                    "wikitext2_ppl": 6.0,
                    "gsm8k_acc": 90.0,
                    "humaneval_pass1": 80.0,
                    "notes": "mock",
                }
            ),
            encoding="utf-8",
        )

    def _write_study_eval_file(evals_dir: Path) -> None:
        (evals_dir / f"{study_id}.json").write_text(
            json.dumps(
                {
                    "study_id": study_id,
                    "variant": "nf4-bnb",
                    "family": "quantization",
                    "bits": 4.0,
                    "vram_gb": 5.4,
                    "wikitext2_ppl": 6.5,
                    "gsm8k_acc": 80.0,
                    "humaneval_pass1": 70.0,
                    "notes": "mock",
                }
            ),
            encoding="utf-8",
        )

    def _failing_live_eval(spec: object, evals_dir: Path, **_kw: object) -> None:
        _ = (spec, evals_dir)
        events.append("study_eval_failed")
        msg = "simulated eval failure"
        raise RuntimeError(msg)

    def _fake_live_eval(spec: object, evals_dir: Path, **_kw: object) -> None:
        _ = spec
        marker = out_dir / "reports" / study_id / ".completed.json"
        # Completion marker must NOT exist yet while eval is running.
        assert not marker.exists()
        events.append("study_eval")
        _write_study_eval_file(evals_dir)

    def _rerun_live_eval(spec: object, evals_dir: Path, **_kw: object) -> None:
        _ = spec
        events.append("study_eval_rerun")
        _write_study_eval_file(evals_dir)

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_diff_hf)
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study._eval_and_write_anchor", _fake_anchor)
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study._eval_and_write_live_record",
        _failing_live_eval,
    )

    # If eval fails, .completed.json must NOT be written.
    with pytest.raises(RuntimeError, match="simulated eval failure"):
        run_v030_batch(
            out_dir=out_dir,
            study_ids=[study_id],
            dry_run=False,
            skip_prune=True,
            allow_no_killswitch=True,
        )
    assert not (out_dir / "reports" / study_id / ".completed.json").exists()

    events.clear()
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study._eval_and_write_live_record",
        _fake_live_eval,
    )
    res1 = run_v030_batch(
        out_dir=out_dir,
        study_ids=[study_id],
        dry_run=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert res1.completed_studies == [study_id]
    assert events == ["diff", "anchor_eval", "study_eval"]
    assert (out_dir / "reports" / study_id / ".completed.json").is_file()

    # Deleting evals/<study_id>.json forces resume to re-run instead of skipping.
    (out_dir / "evals" / f"{study_id}.json").unlink()
    events.clear()
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study._eval_and_write_live_record",
        _rerun_live_eval,
    )
    res2 = run_v030_batch(
        out_dir=out_dir,
        study_ids=[study_id],
        dry_run=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert res2.skipped_studies == []
    assert res2.completed_studies == [study_id]
    assert "study_eval_rerun" in events


def test_runtime_watchdog_ignores_second_sigterm_during_finally_termination(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminate_calls: list[str] = []

    def _terminate_receiving_second_sigterm(
        cfg: E2EKillSwitchConfig,
        *,
        dry_run: bool = False,
        allow_poweroff_fallback: bool = True,
    ) -> TerminationResult:
        _ = (dry_run, allow_poweroff_fallback)
        # Simulate a second SIGTERM arriving mid-HTTP-DELETE; must NOT abort termination.
        os.kill(os.getpid(), signal.SIGTERM)
        terminate_calls.append(cfg.node_id)
        return TerminationResult(
            api_terminated=True,
            attempts=1,
            status_code=200,
            poweroff_fallback_triggered=False,
            message="completed-despite-second-sigterm",
        )

    def _first_sigterm_during_study(_spec: object, *, seed: int) -> object:
        _ = seed
        os.kill(os.getpid(), signal.SIGTERM)
        msg = "unreachable"
        raise AssertionError(msg)

    monkeypatch.setenv("E2E_API_KEY", "k")
    monkeypatch.setenv("E2E_AUTH_TOKEN", "t")
    monkeypatch.setenv("E2E_PROJECT_ID", "p")
    monkeypatch.setenv("E2E_NODE_ID", "double-sigterm-node")
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.terminate_e2e_node",
        _terminate_receiving_second_sigterm,
    )
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study._run_dry_v030_study",
        _first_sigterm_during_study,
    )

    summary = run_v030_batch(
        out_dir=tmp_path / "double_sigterm",
        study_ids=[V030_STUDY_IDS[0]],
        dry_run=True,
        allow_poweroff_fallback=False,
    )
    assert summary.preempted is True
    assert terminate_calls == ["double-sigterm-node"]
    assert summary.termination_result is not None
    assert summary.termination_result.message == "completed-despite-second-sigterm"


def test_fd_ulp_sweep_fails_closed_on_nan_and_zero_tangents() -> None:
    class _NaNLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.ones(16))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * float("nan") * self.scale

    class _ZeroLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(16, 16)
            with torch.no_grad():
                self.proj.weight.zero_()
                self.proj.bias.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return cast("torch.Tensor", self.proj(x))

    class _DegenerateQwen(nn.Module):
        def __init__(self, layer: nn.Module) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([layer])

        def forward(self, inputs_embeds: torch.Tensor, *, use_cache: bool = False) -> object:
            _ = use_cache
            layers = cast("nn.ModuleList", self.model.layers)
            return SimpleNamespace(last_hidden_state=layers[0](inputs_embeds))

    nan_res = run_fd_ulp_sweep(_DegenerateQwen(_NaNLayer()).to(torch.bfloat16).eval())
    assert nan_res["status"] == "fail"

    zero_res = run_fd_ulp_sweep(_DegenerateQwen(_ZeroLayer()).to(torch.bfloat16).eval())
    assert zero_res["status"] == "fail"


def test_v030_live_resume_rejects_dry_run_artifacts_and_restores_missing_anchor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "dry_then_live"
    study_id = V030_STUDY_IDS[0]
    track2_id = "qwen7b-math-vs-r1-distill"

    # First run dry-run into out_dir (creates dry_run=True markers and eval JSONs).
    dry_res = run_v030_batch(
        out_dir=out_dir,
        study_ids=[study_id],
        dry_run=True,
        allow_poweroff_fallback=False,
    )
    assert dry_res.completed_studies == [study_id]

    live_events: list[str] = []

    def _fake_diff_hf(spec_a: HFModelSpec, spec_b: HFModelSpec, **_kw: object) -> object:
        sid = str(_kw.get("study_id", study_id))
        live_events.append(f"diff:{sid}")
        return _make_mock_diff_report(sid, spec_a, spec_b)

    def _fake_anchor(evals_dir: Path, **_kw: object) -> None:
        live_events.append("anchor_eval")
        (evals_dir / "anchor.json").write_text(
            json.dumps(
                {
                    "variant": "bf16-anchor",
                    "family": "quantization",
                    "bits": 16.0,
                    "vram_gb": 15.2,
                    "wikitext2_ppl": 6.0,
                    "gsm8k_acc": 90.0,
                    "humaneval_pass1": 80.0,
                    "notes": "live-mock",
                    "dry_run": False,
                }
            ),
            encoding="utf-8",
        )

    def _fake_live_eval(spec: object, evals_dir: Path, **_kw: object) -> None:
        sid = str(getattr(spec, "study_id", study_id))
        live_events.append(f"eval:{sid}")
        (evals_dir / f"{sid}.json").write_text(
            json.dumps(
                {
                    "study_id": sid,
                    "variant": "nf4-bnb",
                    "family": "quantization",
                    "bits": 4.0,
                    "vram_gb": 5.4,
                    "wikitext2_ppl": 6.5,
                    "gsm8k_acc": 80.0,
                    "humaneval_pass1": 70.0,
                    "notes": "live-mock",
                    "dry_run": False,
                }
            ),
            encoding="utf-8",
        )

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_diff_hf)
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study._eval_and_write_anchor", _fake_anchor)
    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study._eval_and_write_live_record",
        _fake_live_eval,
    )

    # Live run against the same out_dir MUST NOT skip dry-run artifacts.
    live_res1 = run_v030_batch(
        out_dir=out_dir,
        study_ids=[study_id],
        dry_run=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert live_res1.skipped_studies == []
    assert live_res1.completed_studies == [study_id]
    assert live_events[:3] == [f"diff:{study_id}", "anchor_eval", f"eval:{study_id}"]

    # Deleting anchor.json when all Track 1 studies are completed must regenerate anchor.json.
    (out_dir / "evals" / "anchor.json").unlink()
    live_events.clear()
    live_res2 = run_v030_batch(
        out_dir=out_dir,
        study_ids=[study_id],
        dry_run=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert live_res2.skipped_studies == [study_id]
    assert live_events == ["anchor_eval"]
    assert (out_dir / "evals" / "anchor.json").is_file()

    # Corrupting evals/<study_id>.json must prevent resume skip.
    (out_dir / "evals" / f"{study_id}.json").write_text("{corrupt", encoding="utf-8")
    live_events.clear()
    live_res3 = run_v030_batch(
        out_dir=out_dir,
        study_ids=[study_id],
        dry_run=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert live_res3.skipped_studies == []
    assert live_res3.completed_studies == [study_id]

    # Track 2 study (eval_target="none") live eval record must write vram_gb=0.0, not dry_run_vram.
    monkeypatch.undo()
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_diff_hf)
    track2_out = tmp_path / "track2_live"
    t2_res = run_v030_batch(
        out_dir=track2_out,
        study_ids=[track2_id],
        dry_run=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert t2_res.completed_studies == [track2_id]
    t2_eval = json.loads((track2_out / "evals" / f"{track2_id}.json").read_text(encoding="utf-8"))
    assert t2_eval["vram_gb"] == 0.0
    assert t2_eval["dry_run"] is False


class _TinyRMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


class _TinyCausalAttnBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm = _TinyRMSNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        init_std = 0.05
        with torch.no_grad():
            for proj in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
                proj.weight.normal_(0.0, init_std, generator=gen)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        bsz, seq_len, d_model = x.shape
        h = self.norm(x)
        q = self.q_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(attn.transpose(1, 2).contiguous().view(bsz, seq_len, d_model))
        return (x + out, None)


class _TinyAttnQwen(nn.Module):
    def __init__(
        self,
        *,
        d_model: int = 64,
        n_heads: int = 4,
        vocab_size: int = 256,
        with_input_embeddings: bool,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=d_model, vocab_size=vocab_size)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(
            [_TinyCausalAttnBlock(d_model, n_heads, seed=10 + i) for i in range(2)]
        )
        self._embed: nn.Embedding | None = None
        if with_input_embeddings:
            emb = nn.Embedding(vocab_size, d_model)
            gen = torch.Generator().manual_seed(99)
            with torch.no_grad():
                emb.weight.normal_(0.0, 1.0 / math.sqrt(float(d_model)), generator=gen)
            self._embed = emb
            self.model.embed_tokens = emb
        self.seen_seq_lens: list[int] = []
        self.seen_target_rms: list[float] = []
        self.seen_prefix_rms: list[float] = []
        self.seen_prefixes: list[torch.Tensor] = []
        self.seen_targets: list[torch.Tensor] = []

    def get_input_embeddings(self) -> nn.Module:
        if self._embed is None:
            raise NotImplementedError
        return self._embed

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        *,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        _ = use_cache
        assert inputs_embeds.ndim == 3
        self.seen_seq_lens.append(int(inputs_embeds.shape[1]))
        primal, _ = cast(
            "tuple[torch.Tensor, torch.Tensor | None]",
            getattr(torch.autograd.forward_ad, "unpack_dual")(inputs_embeds),  # noqa: B009
        )
        primal_f32 = primal.detach().to(torch.float32)
        prefix = primal_f32[:, :-1, :]
        target = primal_f32[:, -1, :]
        self.seen_prefix_rms.append(float(prefix.pow(2).mean().sqrt().item()))
        self.seen_target_rms.append(float(target.pow(2).mean().sqrt().item()))
        self.seen_prefixes.append(prefix.clone())
        self.seen_targets.append(target.clone())
        h = inputs_embeds
        for layer in cast("nn.ModuleList", self.model.layers):
            out = cast("tuple[torch.Tensor, None]", layer(h))
            h = out[0]
        return SimpleNamespace(last_hidden_state=h)


def test_fd_ulp_sweep_uses_causal_prefix_and_embedding_scale_rms() -> None:
    for with_emb in (False, True):
        attn_model = (
            _TinyAttnQwen(d_model=64, n_heads=4, with_input_embeddings=with_emb)
            .to(torch.bfloat16)
            .eval()
        )
        res = run_fd_ulp_sweep(attn_model)
        assert res["name"] == "fd_ulp_sweep"
        assert res["status"] == "pass", f"Unexpected fail (with_emb={with_emb}): {res}"
        assert attn_model.seen_seq_lens, "Expected at least one forward pass."
        assert all(seq_len >= 16 for seq_len in attn_model.seen_seq_lens)
        # First recorded call is the unperturbed primal input under exact_dual_jvp.
        assert 0.0 < attn_model.seen_target_rms[0] < 0.25
        assert 0.0 < attn_model.seen_prefix_rms[0] < 0.25
        # Prefix remains identical across all dual-JVP and central-FD probes, while target varies.
        assert all(
            torch.equal(attn_model.seen_prefixes[0], pref) for pref in attn_model.seen_prefixes
        )
        assert any(
            not torch.equal(attn_model.seen_targets[0], tgt) for tgt in attn_model.seen_targets
        )


def test_fd_ulp_sweep_handles_coprime_vocab_zero_prefix_broken_emb_and_no_use_cache() -> None:
    # 1. vocab_size=131 (multiple of default stride 131) must still produce 16 distinct tokens.
    model_131 = (
        _TinyAttnQwen(d_model=64, n_heads=4, vocab_size=131, with_input_embeddings=True)
        .to(torch.bfloat16)
        .eval()
    )
    res_131 = run_fd_ulp_sweep(model_131)
    assert res_131["status"] == "pass"
    first_seq = torch.cat(
        (model_131.seen_prefixes[0], model_131.seen_targets[0].unsqueeze(1)), dim=1
    )[0]
    seq_count = int(first_seq.shape[0])
    assert seq_count >= 16
    for i in range(seq_count):
        for j in range(i + 1, seq_count):
            assert not torch.equal(first_seq[i], first_seq[j])

    # 2. Zero-initialized prefix rows (only last token non-zero) must fall back to non-zero prefix.
    zero_pref_model = (
        _TinyAttnQwen(d_model=64, n_heads=4, vocab_size=256, with_input_embeddings=True)
        .to(torch.bfloat16)
        .eval()
    )
    emb = cast("nn.Embedding", zero_pref_model.get_input_embeddings())
    with torch.no_grad():
        emb.weight.zero_()
        emb.weight[(15 * 131 + 101) % 256].fill_(0.125)
    res_zero = run_fd_ulp_sweep(zero_pref_model)
    assert res_zero["status"] == "pass"
    assert 0.0 < zero_pref_model.seen_prefix_rms[0] < 0.25
    assert 0.0 < zero_pref_model.seen_target_rms[0] < 0.25

    # 3. Broken embedding forward raising RuntimeError + config.hidden_size=None + no use_cache arg.
    class _BrokenEmb(nn.Module):
        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(128, d_model) * 0.05)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            _ = ids
            msg = "simulated embedding device hook failure"
            raise RuntimeError(msg)

    class _NoUseCacheAttnQwen(nn.Module):
        def __init__(self, d_model: int = 64) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=None)
            self.emb = _BrokenEmb(d_model)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_TinyCausalAttnBlock(d_model, 4, seed=21)])
            self.seen_seq_lens: list[int] = []

        def get_input_embeddings(self) -> nn.Module:
            return self.emb

        def forward(self, inputs_embeds: torch.Tensor) -> SimpleNamespace:
            self.seen_seq_lens.append(int(inputs_embeds.shape[1]))
            layers = cast("nn.ModuleList", self.model.layers)
            out = cast("tuple[torch.Tensor, None]", layers[0](inputs_embeds))
            return SimpleNamespace(last_hidden_state=out[0])

    minimal_model = _NoUseCacheAttnQwen(d_model=64).to(torch.bfloat16).eval()
    res_min = run_fd_ulp_sweep(minimal_model)
    assert res_min["status"] == "pass"
    assert minimal_model.seen_seq_lens
    assert all(seq_len >= 16 for seq_len in minimal_model.seen_seq_lens)


def test_fd_ulp_sweep_fails_closed_on_exact_dual_jvp_fallback() -> None:
    class _NoForwardADLayer(nn.Module):
        def __init__(self, d_model: int = 16) -> None:
            super().__init__()
            self.proj = nn.Linear(d_model, d_model, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, tangent = cast(
                "tuple[torch.Tensor, torch.Tensor | None]",
                getattr(torch.autograd.forward_ad, "unpack_dual")(x),  # noqa: B009
            )
            if tangent is not None:
                msg = "simulated forward_ad NotImplementedError"
                raise NotImplementedError(msg)
            return cast("torch.Tensor", self.proj(x))

    class _FallbackQwen(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=16)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([_NoForwardADLayer(16)])

        def forward(self, inputs_embeds: torch.Tensor, *, use_cache: bool = False) -> object:
            _ = use_cache
            layers = cast("nn.ModuleList", self.model.layers)
            return SimpleNamespace(last_hidden_state=layers[0](inputs_embeds))

    res = run_fd_ulp_sweep(_FallbackQwen().to(torch.bfloat16).eval())
    assert res["name"] == "fd_ulp_sweep"
    assert res["status"] == "fail"
    detail = str(res["detail"])
    assert "central_fd" in detail
    assert "inf" in detail


def test_v030_multi_track_preserves_manifest_and_leaderboard_rejects_dry_run(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "multi_track_out"
    track1_ids = [spec.study_id for spec in V030_STUDY_SPECS if spec.track == 1]
    track2_ids = [spec.study_id for spec in V030_STUDY_SPECS if spec.track == 2]
    assert len(track1_ids) == 7
    assert len(track2_ids) == 4

    # Run Track 1, then Track 2 into the SAME --out directory.
    res1 = run_v030_batch(
        out_dir=out_dir,
        study_ids=track1_ids,
        dry_run=True,
        allow_poweroff_fallback=False,
    )
    assert len(res1.completed_studies) == 7

    res2 = run_v030_batch(
        out_dir=out_dir,
        study_ids=track2_ids,
        dry_run=True,
        allow_poweroff_fallback=False,
    )
    assert len(res2.completed_studies) == 4
    assert res2.atlas_manifest_path is not None
    assert res2.leaderboard_path is not None

    manifest = AtlasManifest.model_validate_json(
        res2.atlas_manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.study_count == 11
    assert {entry.study_id for entry in manifest.studies} == set(V030_STUDY_IDS)

    atlas_dir = out_dir / "atlas"
    assert verify_sha256sums(atlas_dir / "SHA256SUMS.txt", atlas_dir) > 0
    for entry in manifest.studies:
        study_atlas_dir = atlas_dir / entry.study_id
        assert verify_sha256sums(study_atlas_dir / "SHA256SUMS.txt", study_atlas_dir) > 0

    lb_dry = json.loads(res2.leaderboard_path.read_text(encoding="utf-8"))
    assert len(lb_dry["entries"]) == 12

    # In live mode (allow_dry_run=False), dry_run=true eval JSONs & anchor MUST be rejected,
    # and stale eval JSONs whose study is absent from atlas_dir MUST be skipped cleanly.
    stale_eval = {
        "study_id": "stale-uncompiled-study",
        "variant": "stale-var",
        "family": "quantization",
        "bits": 4.0,
        "vram_gb": 5.0,
        "wikitext2_ppl": 6.5,
        "gsm8k_acc": 75.0,
        "humaneval_pass1": 65.0,
        "notes": "stale",
        "dry_run": False,
    }
    (out_dir / "evals" / "stale-uncompiled-study.json").write_text(
        json.dumps(stale_eval),
        encoding="utf-8",
    )
    live_lb_path = tmp_path / "live_leaderboard.json"
    live_dataset = build_leaderboard(
        atlas_dir=atlas_dir,
        evals_dir=out_dir / "evals",
        out_path=live_lb_path,
        update_checksums=False,
        allow_dry_run=False,
    )
    assert live_dataset["entries"] == []

    # Writing one live eval record + live anchor produces exactly 2 entries (rejecting dry-run).
    live_anchor = {
        "variant": "bf16-anchor",
        "family": "quantization",
        "bits": 16.0,
        "vram_gb": 15.2,
        "wikitext2_ppl": 6.0,
        "gsm8k_acc": 89.0,
        "humaneval_pass1": 80.0,
        "notes": "live anchor",
        "dry_run": False,
    }
    live_study = {
        "study_id": track1_ids[0],
        "variant": "nf4-bnb",
        "family": "quantization",
        "bits": 4.0,
        "vram_gb": 5.4,
        "wikitext2_ppl": 6.4,
        "gsm8k_acc": 80.0,
        "humaneval_pass1": 72.0,
        "notes": "live study",
        "dry_run": False,
    }
    (out_dir / "evals" / "anchor.json").write_text(json.dumps(live_anchor), encoding="utf-8")
    (out_dir / "evals" / f"{track1_ids[0]}.json").write_text(
        json.dumps(live_study), encoding="utf-8"
    )
    live_dataset2 = build_leaderboard(
        atlas_dir=atlas_dir,
        evals_dir=out_dir / "evals",
        out_path=live_lb_path,
        update_checksums=False,
        allow_dry_run=False,
    )
    entries2 = cast("list[dict[str, object]]", live_dataset2["entries"])
    assert len(entries2) == 2
    assert {e["study_id"] for e in entries2} == {None, track1_ids[0]}


def test_v030_prune_requires_all_three_anchor_cache_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    study_ids = [V030_STUDY_IDS[0], V030_STUDY_IDS[1]]
    pruned_repos: list[str] = []

    def _fake_prune(repo_id: str, *, hf_home: Path | None = None) -> int:
        _ = hf_home
        pruned_repos.append(repo_id)
        return 123

    def _fake_diff_partial(
        spec_a: HFModelSpec,
        spec_b: HFModelSpec,
        **kwargs: object,
    ) -> object:
        sid = str(kwargs["study_id"])
        cache_path = kwargs.get("cache_model_a")
        if isinstance(cache_path, Path) and sid == study_ids[0]:
            # Only create .npz and .meta.json (missing .inputs.npz) on first scenario.
            cache_path.write_bytes(b"npz")
            cache_path.with_suffix(".meta.json").write_text("{}", encoding="utf-8")
        return _make_mock_diff_report(sid, spec_a, spec_b)

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.prune_hf_cache_for_repo", _fake_prune)
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_diff_partial)

    out_partial = tmp_path / "partial_cache"
    run_v030_batch(
        out_dir=out_partial,
        study_ids=study_ids,
        dry_run=False,
        skip_eval=True,
        skip_prune=False,
        allow_no_killswitch=True,
    )
    # After study 0, QWEN7B_INSTRUCT_ID is still needed for study 1 because .inputs.npz is missing.
    # It is only pruned after study 1 completes (once, at the end).
    assert pruned_repos.count(QWEN7B_INSTRUCT_ID) == 1

    # Now write all 3 cache files on study 0: QWEN7B_INSTRUCT_ID can be pruned right after study 0.
    pruned_repos.clear()

    def _fake_diff_complete(
        spec_a: HFModelSpec,
        spec_b: HFModelSpec,
        **kwargs: object,
    ) -> object:
        sid = str(kwargs["study_id"])
        cache_path = kwargs.get("cache_model_a")
        if isinstance(cache_path, Path) and sid == study_ids[0]:
            cache_path.write_bytes(b"npz")
            cache_path.with_suffix(".meta.json").write_text("{}", encoding="utf-8")
            cache_path.with_suffix(".inputs.npz").write_bytes(b"inputs")
        return _make_mock_diff_report(sid, spec_a, spec_b)

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_diff_complete)
    out_complete = tmp_path / "complete_cache"
    run_v030_batch(
        out_dir=out_complete,
        study_ids=study_ids,
        dry_run=False,
        skip_eval=True,
        skip_prune=False,
        allow_no_killswitch=True,
    )
    # Pruned immediately after study 0 (since cache is complete) and attempted again after study 1.
    assert pruned_repos[0] == QWEN7B_INSTRUCT_ID


def test_smoke_triton_and_bench_hardening(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess as sp  # noqa: PLC0415

    # _run_smoke_item_triton_and_bench includes combined stdout+stderr on failure and enforces
    # triton_active=True and parity_ok=True.
    def _fake_pytest_fail(*_args: object, **_kwargs: object) -> sp.CompletedProcess[str]:
        return sp.CompletedProcess(
            args=["pytest"],
            returncode=1,
            stdout="FAILED test_triton_chan",
            stderr="warning_noise " + ("w" * 800) + " stderr_note",
        )

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.subprocess.run", _fake_pytest_fail)
    res_pyfail = _run_smoke_item_triton_and_bench(tmp_path / "smoke_pyfail")
    assert res_pyfail["status"] == "fail"
    assert "FAILED test_triton_chan" in str(res_pyfail["detail"])
    assert "stderr_note" in str(res_pyfail["detail"])

    smoke_dir = tmp_path / "smoke_triton_check"
    smoke_dir.mkdir(parents=True)

    def _make_bench_runner(*, triton_active: bool, parity_ok: bool) -> Callable[..., object]:
        def _run(cmd: list[str], **_kwargs: object) -> sp.CompletedProcess[str]:
            if "pytest" in cmd:
                return sp.CompletedProcess(args=cmd, returncode=0, stdout="1 passed", stderr="")
            json_idx = cmd.index("--json-out") + 1
            Path(cmd[json_idx]).write_text(
                json.dumps({"triton_active": triton_active, "parity_ok": parity_ok}),
                encoding="utf-8",
            )
            return sp.CompletedProcess(args=cmd, returncode=0, stdout="ok", stderr="")

        return _run

    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.subprocess.run",
        _make_bench_runner(triton_active=False, parity_ok=True),
    )
    res_inactive = _run_smoke_item_triton_and_bench(smoke_dir)
    assert res_inactive["status"] == "fail"
    assert "triton_active=False" in str(res_inactive["detail"])

    monkeypatch.setattr(
        "scripts.e2e.run_v030_quant_study.subprocess.run",
        _make_bench_runner(triton_active=True, parity_ok=True),
    )
    res_ok = _run_smoke_item_triton_and_bench(smoke_dir)
    assert res_ok["status"] == "pass"


def test_live_eval_none_score_scrubbing_and_runtime_headroom(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import subprocess as sp  # noqa: PLC0415

    # 1. Runtime headroom & VRAM dequantization notes.
    assert float(DEFAULT_MAX_RUNTIME_S) == pytest.approx(10800.0)
    dequant_ids = {
        "qwen7b-bf16-vs-fp8",
        "qwen7b-bf16-vs-w4a16",
        "qwen7b-bf16-vs-gguf-q4km",
        "qwen7b-bf16-vs-gguf-q2k",
    }
    for spec in V030_STUDY_SPECS:
        if spec.study_id in dequant_ids:
            assert "peak eval vram" in spec.description.lower(), spec.study_id
            assert "dequantized" in spec.description.lower(), spec.study_id

    # 2. Secret scrubbing strips CLOUDFLARE_* and AWS_* prefixes case-insensitively.
    cleaned = scrub_eval_env(
        {
            "CLOUDFLARE_ACCOUNT_ID": "acct-secret",
            "cloudflare_api_key": "cf-secret",
            "AWS_ACCESS_KEY_ID": "akia-secret",
            "aws_secret_access_key": "aws-secret",
            "PATH": "/usr/bin",
        }
    )
    assert cleaned == {"PATH": "/usr/bin"}

    # 3. run_lm_eval includes combined stdout + stderr tails even when stderr is very long.
    def _fake_fail_lm_eval(*_args: object, **_kwargs: object) -> sp.CompletedProcess[str]:
        return sp.CompletedProcess(
            args=["lm_eval"],
            returncode=1,
            stdout="STDOUT_CRASH_REASON",
            stderr=("tqdm_bar " * 200) + "STDERR_DETAIL",
        )

    monkeypatch.setattr("scripts.e2e.eval_downstream.subprocess.run", _fake_fail_lm_eval)
    with pytest.raises(RuntimeError, match="STDOUT_CRASH_REASON") as exc_info:
        run_lm_eval(
            model_args="pretrained=org/m",
            output_dir=tmp_path / "lm_eval_fail",
            tasks=("gsm8k",),
            eval_bin="lm_eval",
            dry_run=False,
        )
    assert "STDERR_DETAIL" in str(exc_info.value)

    # 4. _eval_and_write_live_record fails closed on None scores, but accepts genuine 0.0 scores.
    fake_tok = SimpleNamespace()

    def _fake_tok_from_pretrained(*_args: object, **_kwargs: object) -> object:
        return fake_tok

    def _fake_load_model(*_args: object, **_kwargs: object) -> nn.Module:
        return nn.Linear(4, 4)

    def _fake_ppl(*_args: object, **_kwargs: object) -> float:
        return 6.5

    def _fake_none_lm_eval(**_kwargs: object) -> EvalScores:
        return EvalScores(gsm8k_acc=80.0, humaneval_pass1=None, raw_files=("r.json",))

    fake_transformers = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=_fake_tok_from_pretrained)
    )
    real_import = importlib.import_module

    def _fake_import(name: str, pkg: str | None = None) -> object:
        return fake_transformers if name == "transformers" else real_import(name, pkg)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.load_hf_model", _fake_load_model)
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.compute_wikitext2_ppl", _fake_ppl)
    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.run_lm_eval", _fake_none_lm_eval)
    evals_dir = tmp_path / "live_none_guard"
    evals_dir.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="humaneval"):
        _eval_and_write_live_record(
            V030_STUDY_SPECS[0],
            evals_dir,
            eval_bin="lm_eval",
            model_backend="vllm",
        )
    assert not (evals_dir / f"{V030_STUDY_SPECS[0].study_id}.json").exists()

    def _fake_zero_lm_eval(**_kwargs: object) -> EvalScores:
        return EvalScores(gsm8k_acc=0.0, humaneval_pass1=0.0, raw_files=("z.json",))

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.run_lm_eval", _fake_zero_lm_eval)
    _eval_and_write_live_record(
        V030_STUDY_SPECS[0],
        evals_dir,
        eval_bin="lm_eval",
        model_backend="vllm",
    )
    zero_rec = json.loads((evals_dir / f"{V030_STUDY_SPECS[0].study_id}.json").read_text("utf-8"))
    assert zero_rec["gsm8k_acc"] == 0.0
    assert zero_rec["humaneval_pass1"] == 0.0


def test_v030_live_run_prunes_stale_dry_run_atlas_dirs_and_excludes_dry_run_evals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out_dir = tmp_path / "mixed_dry_then_live"
    track1_ids = [spec.study_id for spec in V030_STUDY_SPECS if spec.track == 1]
    track2_ids = [spec.study_id for spec in V030_STUDY_SPECS if spec.track == 2]

    # Step 1: Run dry-run Track 1 -> populates atlas/<track1>/* and dry_run=true evals.
    dry_res = run_v030_batch(
        out_dir=out_dir,
        study_ids=track1_ids,
        dry_run=True,
        allow_poweroff_fallback=False,
    )
    assert len(dry_res.completed_studies) == 7
    atlas_dir = out_dir / "atlas"
    assert (atlas_dir / track1_ids[0]).is_dir()

    # Step 2: Run live Track 2 in the SAME --out directory.
    def _fake_live_diff(
        spec_a: HFModelSpec,
        spec_b: HFModelSpec,
        **kwargs: object,
    ) -> object:
        return _make_mock_diff_report(str(kwargs["study_id"]), spec_a, spec_b)

    monkeypatch.setattr("scripts.e2e.run_v030_quant_study.diff_hf_models", _fake_live_diff)
    live_res = run_v030_batch(
        out_dir=out_dir,
        study_ids=track2_ids,
        dry_run=False,
        skip_eval=False,
        skip_prune=True,
        allow_no_killswitch=True,
    )
    assert len(live_res.completed_studies) == 4
    assert live_res.atlas_manifest_path is not None
    assert live_res.leaderboard_path is not None

    manifest = AtlasManifest.model_validate_json(
        live_res.atlas_manifest_path.read_text(encoding="utf-8")
    )
    assert manifest.study_count == 4
    assert {entry.study_id for entry in manifest.studies} == set(track2_ids)

    # Stale dry-run Track 1 directories must be pruned from atlas_dir so uploads stay clean.
    atlas_subdirs = {child.name for child in atlas_dir.iterdir() if child.is_dir()}
    assert atlas_subdirs == set(track2_ids)

    # Leaderboard in live mode must exclude all dry-run Track 1 evals and dry-run anchor.
    lb_live = json.loads(live_res.leaderboard_path.read_text(encoding="utf-8"))
    live_study_ids = {entry["study_id"] for entry in lb_live["entries"]}
    assert live_study_ids == set(track2_ids)
    assert verify_sha256sums(atlas_dir / "SHA256SUMS.txt", atlas_dir) > 0
