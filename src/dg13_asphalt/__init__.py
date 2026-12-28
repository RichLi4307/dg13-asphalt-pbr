"""Procedural Japanese DG-13 crushed-asphalt PBR generator with Stage A/B auto-calibration."""

from .audit import run_mlit_audit
from .generator import (
    DEFAULT_BOUNDS,
    DEFAULT_TARGETS,
    VOID_DEPTH_THR_MM,
    compose_stage_b,
    derive_normal_periodic,
    fit_stage_b_parameters,
    generate_asphalt_pbr,
    pack_skeleton_stage_a,
)

__all__ = [
    "DEFAULT_BOUNDS",
    "DEFAULT_TARGETS",
    "VOID_DEPTH_THR_MM",
    "compose_stage_b",
    "derive_normal_periodic",
    "fit_stage_b_parameters",
    "generate_asphalt_pbr",
    "pack_skeleton_stage_a",
    "run_mlit_audit",
]
__version__ = "0.1.0"
