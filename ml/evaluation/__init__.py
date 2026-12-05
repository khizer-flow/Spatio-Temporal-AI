"""Match-level splitting and standardized xT evaluation metrics (`WP-03`)."""

from __future__ import annotations

from ml.evaluation.metrics import (
    EVAL_ID_COLUMNS,
    EvalFrameContract,
    compute_binary_metrics,
    compute_spatial_monotonicity,
    evaluate_predictions,
    filter_eval_frames,
)
from ml.evaluation.splits import assert_no_leakage, create_split, group_kfold, save_split

__all__ = [
    "EVAL_ID_COLUMNS",
    "EvalFrameContract",
    "assert_no_leakage",
    "compute_binary_metrics",
    "compute_spatial_monotonicity",
    "create_split",
    "evaluate_predictions",
    "filter_eval_frames",
    "group_kfold",
    "save_split",
]
