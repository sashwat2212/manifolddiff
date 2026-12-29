from __future__ import annotations

import importlib
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

from manifolddiff.io.safe_loader import (
    SafeLoadPolicy,
    UnsafeCheckpointError,
    hf_load_kwargs,
    safe_load_state_dict,
    validate_checkpoint_path,
    validate_gguf_filename,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_default_safe_load_policy_values() -> None:
    policy = SafeLoadPolicy()
    assert policy.use_safetensors is True
    assert policy.weights_only is True
    assert policy.trust_remote_code is False
    assert policy.allow_unsafe_pickle is False


@pytest.mark.parametrize("suffix", [".pt", ".pth", ".bin", ".ckpt", ".pkl"])
def test_validate_blocks_pickle_suffixes_by_default(tmp_path: Path, suffix: str) -> None:
    ckpt = tmp_path / f"weights{suffix}"
    ckpt.write_bytes(b"placeholder")
    with pytest.raises(UnsafeCheckpointError, match="safetensors"):
        validate_checkpoint_path(ckpt, SafeLoadPolicy())


def test_validate_blocks_unknown_suffix_by_default(tmp_path: Path) -> None:
    ckpt = tmp_path / "weights.dat"
    ckpt.write_bytes(b"placeholder")
    with pytest.raises(UnsafeCheckpointError):
        validate_checkpoint_path(ckpt, SafeLoadPolicy())


def test_policy_rejects_weights_only_false_without_explicit_override() -> None:
    with pytest.raises(UnsafeCheckpointError, match="allow_unsafe_pickle"):
        SafeLoadPolicy(use_safetensors=False, weights_only=False, allow_unsafe_pickle=False)


def test_validate_allows_safetensors_without_warning(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"placeholder")
    validate_checkpoint_path(ckpt, SafeLoadPolicy())


def test_validate_warns_when_allow_unsafe_pickle_enabled(tmp_path: Path) -> None:
    ckpt = tmp_path / "weights.pt"
    ckpt.write_bytes(b"placeholder")
    policy = SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=True)
    with pytest.warns(UserWarning, match="allow_unsafe_pickle"):
        validate_checkpoint_path(ckpt, policy)


def test_validate_warns_when_trust_remote_code_enabled(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"placeholder")
    policy = SafeLoadPolicy(trust_remote_code=True)
    with pytest.warns(UserWarning, match="trust_remote_code"):
        validate_checkpoint_path(ckpt, policy)


def test_hf_load_kwargs_safe_default_and_override_warnings() -> None:
    assert hf_load_kwargs() == {"use_safetensors": True, "trust_remote_code": False}

    with pytest.warns(UserWarning, match="trust_remote_code"):
        kwargs = hf_load_kwargs(SafeLoadPolicy(trust_remote_code=True))
    assert kwargs == {"use_safetensors": True, "trust_remote_code": True}

    with pytest.warns(UserWarning, match="allow_unsafe_pickle"):
        kwargs_unsafe = hf_load_kwargs(
            SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=True)
        )
    assert kwargs_unsafe == {"use_safetensors": False, "trust_remote_code": False}


def test_safe_load_state_dict_blocks_pt_by_default(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    torch.save({"weight": torch.ones(2, 2)}, ckpt)
    with pytest.raises(UnsafeCheckpointError):
        safe_load_state_dict(ckpt)


def test_safe_load_state_dict_loads_pt_with_weights_only_policy(tmp_path: Path) -> None:
    ckpt = tmp_path / "model.pt"
    expected = {"weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    torch.save(expected, ckpt)

    policy = SafeLoadPolicy(use_safetensors=False, weights_only=True)
    loaded = safe_load_state_dict(ckpt, policy=policy)
    assert set(loaded.keys()) == {"weight"}
    assert torch.equal(loaded["weight"], expected["weight"])


def test_safe_load_state_dict_explicit_unsafe_pickle_warns_and_loads(tmp_path: Path) -> None:
    ckpt = tmp_path / "legacy.pt"
    expected = {"bias": torch.tensor([1.0, 2.0])}
    torch.save(expected, ckpt)

    policy = SafeLoadPolicy(use_safetensors=False, weights_only=False, allow_unsafe_pickle=True)
    with pytest.warns(UserWarning, match="allow_unsafe_pickle"):
        loaded = safe_load_state_dict(ckpt, policy=policy)
    assert torch.equal(loaded["bias"], expected["bias"])


def test_safe_load_state_dict_rejects_non_state_dict_and_non_tensor_values(
    tmp_path: Path,
) -> None:
    ckpt_list = tmp_path / "not_a_dict.pt"
    torch.save([1, 2, 3], ckpt_list)
    policy = SafeLoadPolicy(use_safetensors=False, weights_only=True)
    with pytest.raises(UnsafeCheckpointError, match="state_dict"):
        safe_load_state_dict(ckpt_list, policy=policy)

    ckpt_bad_val = tmp_path / "bad_val.pt"
    torch.save({"weight": 123}, ckpt_bad_val)
    with pytest.raises(UnsafeCheckpointError, match="non-tensor"):
        safe_load_state_dict(ckpt_bad_val, policy=policy)


def test_safe_load_state_dict_safetensors_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st_file = tmp_path / "model.safetensors"
    st_file.write_bytes(b"fake-safetensors")
    fake_tensor = torch.zeros(3)

    def _fake_load_file(_path: str, *, device: str = "cpu") -> dict[str, torch.Tensor]:
        assert device == "cpu"
        return {"w": fake_tensor}

    def _fake_import_ok(name: str) -> object:
        assert name == "safetensors.torch"
        return SimpleNamespace(load_file=_fake_load_file)

    monkeypatch.setattr(importlib, "import_module", _fake_import_ok)
    loaded = safe_load_state_dict(st_file)
    assert torch.equal(loaded["w"], fake_tensor)

    def _fake_import_missing(_name: str) -> object:
        missing_pkg = "safetensors"
        raise ModuleNotFoundError(missing_pkg)

    monkeypatch.setattr(importlib, "import_module", _fake_import_missing)
    with pytest.raises(RuntimeError, match="safetensors"):
        safe_load_state_dict(st_file)


def test_safe_load_state_dict_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        safe_load_state_dict(tmp_path / "missing.safetensors")


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        "   ",
        "../evil.gguf",
        "sub/../evil.gguf",
        "/abs.gguf",
        "~/home.gguf",
        "C:/win.gguf",
        "C:win.gguf",
        "http://x.gguf",
        "https://example.com/model.gguf",
        "sub\\evil.gguf",
        "evil\x00.gguf",
        "evil\n.gguf",
        "model.safetensors",
        "model.gguf/",
        ".gguf",
    ],
)
def test_validate_gguf_filename_rejects_traversal_and_bad_names(bad_name: str) -> None:
    with pytest.raises(UnsafeCheckpointError):
        validate_gguf_filename(bad_name)


def test_validate_gguf_filename_accepts_safe_relative_names() -> None:
    assert validate_gguf_filename("Qwen2.5-7B-Instruct-Q4_K_M.gguf") == (
        "Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    )
    assert validate_gguf_filename("Q4_K_M/model-00001-of-00002.gguf") == (
        "Q4_K_M/model-00001-of-00002.gguf"
    )
    assert validate_gguf_filename("./model.gguf") == "model.gguf"


def test_safe_load_state_dict_rejects_gguf_even_with_override(tmp_path: Path) -> None:
    gguf_path = tmp_path / "model.gguf"
    gguf_path.write_bytes(b"GGUFplaceholder")

    with pytest.raises(UnsafeCheckpointError):
        safe_load_state_dict(gguf_path)

    permissive = SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=True)
    with pytest.raises(UnsafeCheckpointError, match="GGUF"):
        safe_load_state_dict(gguf_path, policy=permissive)


def test_safe_load_state_dict_rejects_same_dir_gguf_symlink_alias(tmp_path: Path) -> None:
    real_gguf = tmp_path / "real.gguf"
    real_gguf.write_bytes(b"GGUFplaceholder")
    alias = tmp_path / "alias.bin"
    alias.symlink_to(real_gguf)

    permissive = SafeLoadPolicy(use_safetensors=False, allow_unsafe_pickle=True)
    with pytest.raises(UnsafeCheckpointError, match="GGUF"):
        safe_load_state_dict(alias, policy=permissive)
