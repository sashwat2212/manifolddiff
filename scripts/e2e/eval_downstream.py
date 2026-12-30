"""Secret-scrubbed downstream evaluation harness (WikiText-2 PPL, GSM8K, HumanEval)."""

from __future__ import annotations

import argparse
import inspect
import json
import logging
import math
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final, cast

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

DEFAULT_EVAL_BIN: Final[str] = "/opt/venv-eval/bin/lm_eval"
DEFAULT_MAX_LENGTH: Final[int] = 2048
DEFAULT_STRIDE: Final[int] = 512
DEFAULT_GSM8K_FEWSHOT: Final[int] = 5
DEFAULT_EVAL_TIMEOUT_S: Final[float] = 3600.0
_NLL_TOKEN_CHUNK: Final[int] = 256
_IGNORE_INDEX: Final[int] = -100
_BYTES_PER_GIB: Final[float] = float(1024**3)
_MIN_TOKEN_LEN: Final[int] = 2
_MAX_UNIT_SCORE: Final[float] = 1.0
_PCT_SCALE: Final[float] = 100.0

_SCRUB_EXACT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
        "CLOUDFLARE_API_TOKEN",
    }
)
_SCRUB_PREFIXES: Final[tuple[str, ...]] = ("E2E_", "R2_", "CLOUDFLARE_", "AWS_")
_SAFE_TASK_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True, slots=True)
class EvalScores:
    """Parsed downstream evaluation percentages (0..100) from ``lm_eval``."""

    gsm8k_acc: float | None
    humaneval_pass1: float | None
    raw_files: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LmEvalRunOptions:
    """Execution parameters for isolated ``lm_eval`` subprocess invocations."""

    eval_bin: str = DEFAULT_EVAL_BIN
    model_backend: str = "vllm"
    tasks: tuple[str, ...] = ("gsm8k", "humaneval")
    num_fewshot_gsm8k: int = DEFAULT_GSM8K_FEWSHOT
    batch_size: str = "auto"
    limit: int | None = None
    timeout_s: float = DEFAULT_EVAL_TIMEOUT_S
    dry_run: bool = False


def scrub_eval_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return a copy of ``env`` with all cloud, HF, R2, and E2E secrets removed.

    Strips ``E2E_*`` (including ``E2E_API_KEY``, ``E2E_AUTH_TOKEN``, ``E2E_PROJECT_ID``,
    ``E2E_NODE_ID``), ``HF_TOKEN``, ``HUGGING_FACE_HUB_TOKEN``, ``R2_*``, ``CLOUDFLARE_*``,
    and ``AWS_*`` case-insensitively without mutating the source mapping.
    """
    source = os.environ if env is None else env
    cleaned: dict[str, str] = {}
    for key, value in source.items():
        upper = key.upper()
        if upper in _SCRUB_EXACT_KEYS or upper.startswith(_SCRUB_PREFIXES):
            continue
        cleaned[key] = value
    return cleaned


def _infer_model_device(
    model: nn.Module,
    explicit_device: str | torch.device | None,
) -> torch.device:
    if explicit_device is not None:
        return torch.device(explicit_device)
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def _load_wikitext2_texts() -> list[str]:
    import importlib  # noqa: PLC0415

    datasets_mod = importlib.import_module("datasets")
    load_dataset = cast("object", getattr(datasets_mod, "load_dataset"))  # noqa: B009
    if not callable(load_dataset):
        msg = "datasets.load_dataset is not callable."
        raise TypeError(msg)
    dataset = cast(
        "Sequence[Mapping[str, object]]",
        load_dataset("wikitext", "wikitext-2-raw-v1", split="test"),
    )
    return [str(row["text"]) for row in dataset]


def _extract_input_ids(tokenizer: object, text: str) -> torch.Tensor:
    if not callable(tokenizer):
        msg = "tokenizer must be callable."
        raise TypeError(msg)
    encoded = cast(
        "Mapping[str, torch.Tensor]",
        tokenizer(text, return_tensors="pt", add_special_tokens=False),
    )
    input_ids = encoded["input_ids"]
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.ndim != 2 or int(input_ids.shape[0]) != 1:  # noqa: PLR2004
        msg = f"Expected tokenized input_ids of shape (1, T), got {tuple(input_ids.shape)}."
        raise ValueError(msg)
    return input_ids


def _chunked_nll_sum_fp64(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
) -> tuple[float, int]:
    """Compute shifted token cross-entropy NLL sum in ``float64`` using bounded token chunks."""
    shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
    shift_labels = target_ids[:, 1:].reshape(-1)
    valid_mask = shift_labels != _IGNORE_INDEX
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return 0.0, 0

    valid_logits = shift_logits[valid_mask]
    valid_labels = shift_labels[valid_mask]
    total_nll = 0.0
    for start in range(0, valid_count, _NLL_TOKEN_CHUNK):
        end = min(start + _NLL_TOKEN_CHUNK, valid_count)
        chunk_logits = valid_logits[start:end].to(dtype=torch.float64)
        chunk_labels = valid_labels[start:end]
        chunk_loss = F.cross_entropy(chunk_logits, chunk_labels, reduction="sum")
        total_nll += float(chunk_loss.item())
    return total_nll, valid_count


def model_accepts_use_cache(model: nn.Module) -> bool:
    """Return True if ``model.forward`` accepts a ``use_cache`` keyword argument."""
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
        return False
    use_cache_param = params.get("use_cache")
    if use_cache_param is not None and use_cache_param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    ):
        return True
    return any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values())


def _evaluate_window_nll(
    model: nn.Module,
    window_ids: torch.Tensor,
    *,
    trg_len: int,
    accepts_use_cache: bool,
) -> tuple[float, int]:
    target_ids = window_ids.clone()
    if trg_len < int(target_ids.shape[1]):
        target_ids[:, :-trg_len] = _IGNORE_INDEX
    outputs = (
        model(input_ids=window_ids, use_cache=False)
        if accepts_use_cache
        else model(input_ids=window_ids)
    )
    raw_logits = getattr(outputs, "logits", outputs)
    if not isinstance(raw_logits, torch.Tensor):
        msg = f"Model forward output did not expose logits Tensor: {type(raw_logits)!r}."
        raise TypeError(msg)
    return _chunked_nll_sum_fp64(raw_logits, target_ids)


def compute_wikitext2_ppl(  # noqa: PLR0913
    model: nn.Module,
    tokenizer: object,
    *,
    max_length: int = DEFAULT_MAX_LENGTH,
    stride: int = DEFAULT_STRIDE,
    texts: Sequence[str] | None = None,
    device: str | torch.device | None = None,
) -> float:
    """Compute deterministic ``float64``-accumulated sliding-window WikiText-2 perplexity."""
    if max_length < _MIN_TOKEN_LEN:
        msg = f"max_length must be >= {_MIN_TOKEN_LEN}, got {max_length}."
        raise ValueError(msg)
    if stride < 1 or stride > max_length:
        msg = f"stride must be in [1, {max_length}], got {stride}."
        raise ValueError(msg)

    corpus = list(texts) if texts is not None else _load_wikitext2_texts()
    input_ids = _extract_input_ids(tokenizer, "\n\n".join(corpus))
    seq_len = int(input_ids.shape[1])
    if seq_len < _MIN_TOKEN_LEN:
        msg = f"WikiText-2 tokenized length must be >= {_MIN_TOKEN_LEN}, got {seq_len}."
        raise ValueError(msg)

    target_device = _infer_model_device(model, device)
    accepts_use_cache = model_accepts_use_cache(model)
    model.eval()
    nll_sum = 0.0
    total_tokens = 0
    prev_end_loc = 0

    with torch.inference_mode():
        for begin_loc in range(0, seq_len, stride):
            end_loc = min(begin_loc + max_length, seq_len)
            trg_len = end_loc - prev_end_loc
            if trg_len <= 0:
                break
            window_ids = input_ids[:, begin_loc:end_loc].to(device=target_device)
            chunk_nll, chunk_tokens = _evaluate_window_nll(
                model,
                window_ids,
                trg_len=trg_len,
                accepts_use_cache=accepts_use_cache,
            )
            nll_sum += chunk_nll
            total_tokens += chunk_tokens
            prev_end_loc = end_loc
            if end_loc == seq_len:
                break

    if total_tokens <= 0:
        msg = "Sliding-window perplexity accumulated zero valid target tokens."
        raise ValueError(msg)

    ppl = math.exp(nll_sum / float(total_tokens))
    if not math.isfinite(ppl) or ppl <= 0.0:
        msg = f"Computed non-finite or non-positive WikiText-2 perplexity: {ppl!r}."
        raise ValueError(msg)
    return ppl


def _to_percentage(raw_val: object) -> float | None:
    if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
        return None
    val = float(raw_val)
    if not math.isfinite(val):
        return None
    pct = val * _PCT_SCALE if 0.0 <= val <= _MAX_UNIT_SCORE else val
    return max(0.0, min(_PCT_SCALE, pct))


def _lookup_task_metric(
    results: Mapping[str, object],
    task_name: str,
    candidate_keys: Sequence[str],
) -> float | None:
    task_obj = results.get(task_name)
    if not isinstance(task_obj, Mapping):
        return None
    task_map = cast("Mapping[str, object]", task_obj)
    for key in candidate_keys:
        if key in task_map:
            parsed = _to_percentage(task_map[key])
            if parsed is not None:
                return parsed
    return None


def parse_lm_eval_results(output_path: Path) -> EvalScores:
    """Parse ``lm_eval`` JSON output file or directory into 0..100 percentage scores."""
    result_files: list[Path]
    if output_path.is_file():
        result_files = [output_path]
    elif output_path.is_dir():
        result_files = sorted(output_path.rglob("results*.json"))
        if not result_files:
            result_files = sorted(output_path.rglob("*.json"))
    else:
        msg = f"lm_eval output path does not exist: {output_path}"
        raise FileNotFoundError(msg)

    if not result_files:
        msg = f"No JSON result files found under {output_path}."
        raise FileNotFoundError(msg)

    gsm8k_acc: float | None = None
    humaneval_pass1: float | None = None
    for json_file in reversed(result_files):
        payload = cast("object", json.loads(json_file.read_text(encoding="utf-8")))
        if not isinstance(payload, Mapping):
            continue
        results = cast("Mapping[str, object]", payload).get("results")
        if not isinstance(results, Mapping):
            continue
        results_map = cast("Mapping[str, object]", results)
        if gsm8k_acc is None:
            gsm8k_acc = _lookup_task_metric(
                results_map,
                "gsm8k",
                ("exact_match,strict-match", "exact_match,none", "exact_match"),
            )
        if humaneval_pass1 is None:
            humaneval_pass1 = _lookup_task_metric(
                results_map,
                "humaneval",
                ("pass@1,create_test", "pass@1,none", "pass@1"),
            )

    return EvalScores(
        gsm8k_acc=gsm8k_acc,
        humaneval_pass1=humaneval_pass1,
        raw_files=tuple(path.as_posix() for path in result_files),
    )


def _validate_eval_bin(eval_bin: str) -> str:
    clean = eval_bin.strip()
    if not clean or "\x00" in clean:
        msg = f"Invalid lm_eval executable path: {eval_bin!r}"
        raise ValueError(msg)
    return clean


def _validate_task_name(task: str) -> str:
    clean_task = task.strip()
    if not clean_task or "," in clean_task:
        msg = (
            f"Each lm_eval task must be a single non-empty task name without commas, got {task!r}."
        )
        raise ValueError(msg)
    if ".." in clean_task or not _SAFE_TASK_RE.fullmatch(clean_task):
        msg = f"Invalid lm_eval task name {task!r}: must match {_SAFE_TASK_RE.pattern!r}."
        raise ValueError(msg)
    return clean_task


def _build_task_cmd(
    *,
    task: str,
    model_args: str,
    task_output_dir: Path,
    opts: LmEvalRunOptions,
) -> list[str]:
    eval_bin = _validate_eval_bin(opts.eval_bin)
    clean_task = _validate_task_name(task)
    if opts.num_fewshot_gsm8k < 0:
        msg = f"num_fewshot_gsm8k must be >= 0, got {opts.num_fewshot_gsm8k}."
        raise ValueError(msg)
    if not math.isfinite(opts.timeout_s) or opts.timeout_s <= 0.0:
        msg = f"timeout_s must be finite and > 0, got {opts.timeout_s}."
        raise ValueError(msg)
    if opts.limit is not None and opts.limit < 1:
        msg = f"limit must be >= 1 when specified, got {opts.limit}."
        raise ValueError(msg)

    cmd = [
        eval_bin,
        "--model",
        opts.model_backend,
        "--model_args",
        model_args,
        "--tasks",
        clean_task,
        "--batch_size",
        opts.batch_size,
        "--output_path",
        str(task_output_dir),
    ]
    if clean_task == "gsm8k":
        cmd.extend(["--num_fewshot", str(opts.num_fewshot_gsm8k)])
    elif clean_task == "humaneval":
        cmd.extend(["--num_fewshot", "0", "--confirm_run_unsafe_code"])
    if opts.limit is not None:
        cmd.extend(["--limit", str(opts.limit)])
    return cmd


def _build_task_env(task: str, base_env: Mapping[str, str] | None) -> dict[str, str]:
    child_env = scrub_eval_env(base_env)
    for key in [k for k in child_env if k.upper() == "HF_ALLOW_CODE_EVAL"]:
        del child_env[key]
    if task.strip() == "humaneval":
        child_env["HF_ALLOW_CODE_EVAL"] = "1"
    return child_env


def _combined_output_tail(
    stdout: str | None,
    stderr: str | None,
    *,
    limit: int = 1000,
) -> str:
    s_out = stdout.strip() if stdout else ""
    s_err = stderr.strip() if stderr else ""
    if s_out and s_err:
        half = max(1, limit // 2)
        return f"stdout={s_out[-half:]}\nstderr={s_err[-half:]}"
    return (s_out or s_err)[-limit:]


def run_lm_eval(  # noqa: PLR0913
    *,
    model_args: str,
    output_dir: Path,
    tasks: tuple[str, ...] = ("gsm8k", "humaneval"),
    eval_bin: str = DEFAULT_EVAL_BIN,
    model_backend: str = "vllm",
    num_fewshot_gsm8k: int = DEFAULT_GSM8K_FEWSHOT,
    batch_size: str = "auto",
    limit: int | None = None,
    timeout_s: float = DEFAULT_EVAL_TIMEOUT_S,
    env: Mapping[str, str] | None = None,
    dry_run: bool = False,
) -> EvalScores:
    """Run ``lm_eval`` per task in isolated subprocesses with least-privilege scrubbed env."""
    if not tasks:
        msg = "At least one lm_eval task must be specified."
        raise ValueError(msg)

    opts = LmEvalRunOptions(
        eval_bin=eval_bin,
        model_backend=model_backend,
        tasks=tasks,
        num_fewshot_gsm8k=num_fewshot_gsm8k,
        batch_size=batch_size,
        limit=limit,
        timeout_s=timeout_s,
        dry_run=dry_run,
    )

    gsm8k_acc: float | None = None
    humaneval_pass1: float | None = None
    all_raw_files: list[str] = []

    for task in opts.tasks:
        clean_task = _validate_task_name(task)
        task_out = output_dir / clean_task if len(opts.tasks) > 1 else output_dir
        cmd = _build_task_cmd(
            task=clean_task,
            model_args=model_args,
            task_output_dir=task_out,
            opts=opts,
        )
        child_env = _build_task_env(clean_task, env)

        if dry_run:
            logger.info(
                "[dry-run] Would execute %s with scrubbed env (%d vars).",
                cmd,
                len(child_env),
            )
            continue

        task_out.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(  # noqa: S603
            cmd,
            env=child_env,
            check=False,
            capture_output=True,
            text=True,
            timeout=opts.timeout_s,
        )
        if proc.returncode != 0:
            combined_tail = _combined_output_tail(proc.stdout, proc.stderr, limit=1000)
            msg = f"lm_eval task {task!r} exited with status {proc.returncode}: {combined_tail}"
            raise RuntimeError(msg)

        parsed = parse_lm_eval_results(task_out)
        if parsed.gsm8k_acc is not None and gsm8k_acc is None:
            gsm8k_acc = parsed.gsm8k_acc
        if parsed.humaneval_pass1 is not None and humaneval_pass1 is None:
            humaneval_pass1 = parsed.humaneval_pass1
        all_raw_files.extend(parsed.raw_files)

    return EvalScores(
        gsm8k_acc=gsm8k_acc,
        humaneval_pass1=humaneval_pass1,
        raw_files=tuple(all_raw_files),
    )


def measure_cuda_vram_gb() -> float:
    """Return peak allocated CUDA VRAM in GiB (or ``0.0`` when CUDA is unavailable)."""
    if not torch.cuda.is_available():
        return 0.0
    return float(torch.cuda.max_memory_allocated()) / _BYTES_PER_GIB


def write_eval_record(
    out_path: Path,
    payload: Mapping[str, object],
) -> Path:
    """Atomically write a standardized downstream eval JSON record."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f"{out_path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    tmp_path.replace(out_path)
    return out_path


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run secret-scrubbed downstream lm_eval benchmarks (GSM8K & HumanEval).",
    )
    parser.add_argument("--model-args", required=True, help="lm_eval --model_args string.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory for raw results.")
    parser.add_argument("--record-out", type=Path, default=None, help="Optional eval JSON path.")
    parser.add_argument("--study-id", type=str, default=None, help="Study ID metadata.")
    parser.add_argument("--variant", type=str, default="custom", help="Variant label.")
    parser.add_argument(
        "--family",
        type=str,
        choices=["quantization", "lineage"],
        default="quantization",
        help="Leaderboard family.",
    )
    parser.add_argument("--bits", type=float, default=16.0, help="Effective bit-width.")
    parser.add_argument("--vram-gb", type=float, default=0.0, help="Measured VRAM in GiB.")
    parser.add_argument("--wikitext2-ppl", type=float, default=None, help="Precomputed PPL.")
    parser.add_argument("--notes", type=str, default="", help="Optional notes.")
    parser.add_argument(
        "--eval-bin",
        type=str,
        default=DEFAULT_EVAL_BIN,
        help="Path to isolated lm_eval binary (default: /opt/venv-eval/bin/lm_eval).",
    )
    parser.add_argument(
        "--model-backend",
        type=str,
        default="vllm",
        choices=["vllm", "hf"],
        help="lm_eval backend name.",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["gsm8k", "humaneval"],
        help="lm_eval tasks to run.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional sample limit.")
    parser.add_argument(
        "--num-fewshot-gsm8k",
        type=int,
        default=DEFAULT_GSM8K_FEWSHOT,
        help="GSM8K few-shot count (default: 5).",
    )
    parser.add_argument("--batch-size", type=str, default="auto", help="lm_eval batch size.")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_EVAL_TIMEOUT_S)
    parser.add_argument("--dry-run", action="store_true", help="Plan command without execution.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    scores = run_lm_eval(
        model_args=str(args.model_args),
        output_dir=args.out_dir,
        tasks=tuple(str(t) for t in args.tasks),
        eval_bin=str(args.eval_bin),
        model_backend=str(args.model_backend),
        num_fewshot_gsm8k=int(args.num_fewshot_gsm8k),
        batch_size=str(args.batch_size),
        limit=args.limit,
        timeout_s=float(args.timeout_s),
        dry_run=bool(args.dry_run),
    )
    if args.record_out is not None:
        write_eval_record(
            args.record_out,
            {
                "study_id": args.study_id,
                "variant": str(args.variant),
                "family": str(args.family),
                "bits": float(args.bits),
                "vram_gb": float(args.vram_gb),
                "wikitext2_ppl": args.wikitext2_ppl,
                "gsm8k_acc": scores.gsm8k_acc,
                "humaneval_pass1": scores.humaneval_pass1,
                "notes": str(args.notes),
                "evaluated_at_utc": datetime.now(tz=UTC).isoformat(),
                "dry_run": bool(args.dry_run),
                "limit": args.limit,
                "raw_lm_eval_files": list(scores.raw_files),
            },
        )
    print(
        f"Eval done | gsm8k={scores.gsm8k_acc} humaneval={scores.humaneval_pass1} "
        f"dry_run={bool(args.dry_run)}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
