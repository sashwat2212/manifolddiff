"""ManifoldDiff: Intrinsic geometry git diff for neural checkpoints, LoRAs & quantized models."""

from __future__ import annotations

__all__ = [
    "DEFAULT_CALIBRATION_PROMPTS",
    "DiffConfig",
    "ExtractedGeometry",
    "HFModelSpec",
    "__version__",
    "compare_extracted_geometries",
    "diff_hf_models",
    "diff_modules",
    "extract_model_geometry",
    "load_extracted_geometry",
    "load_prompts_file",
    "run_demo_study",
    "save_extracted_geometry",
]

__version__ = "0.2.0"

from manifolddiff.api import (
    DiffConfig,
    ExtractedGeometry,
    compare_extracted_geometries,
    diff_modules,
    extract_model_geometry,
    load_extracted_geometry,
    run_demo_study,
    save_extracted_geometry,
)
from manifolddiff.calibration_prompts import DEFAULT_CALIBRATION_PROMPTS, load_prompts_file
from manifolddiff.hf_adapter import HFModelSpec, diff_hf_models
