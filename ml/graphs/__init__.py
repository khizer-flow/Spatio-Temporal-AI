"""Dynamic pitch graph construction and xT supervision targets (`WP-03`)."""

from __future__ import annotations

from ml.graphs.builder import (
    EDGE_FEATURE_DIM,
    EDGE_FEATURE_NAMES,
    NODE_FEATURE_DIM,
    NODE_FEATURE_NAMES,
    GraphBuilderConfig,
    MatchFrameStore,
    TemporalWindowDataset,
    build_frame_graph,
    build_frame_graph_from_arrays,
    collate_temporal_windows,
)
from ml.graphs.targets import (
    TARGET_COLUMNS,
    MarkovTransitionXT,
    TargetConfig,
    XTMode,
    build_frame_targets,
    rotate_vector_possession_relative,
    summarize_split_distribution,
    to_possession_relative_coords,
)

__all__ = [
    "EDGE_FEATURE_DIM",
    "EDGE_FEATURE_NAMES",
    "NODE_FEATURE_DIM",
    "NODE_FEATURE_NAMES",
    "TARGET_COLUMNS",
    "GraphBuilderConfig",
    "MarkovTransitionXT",
    "MatchFrameStore",
    "TargetConfig",
    "TemporalWindowDataset",
    "XTMode",
    "build_frame_graph",
    "build_frame_graph_from_arrays",
    "build_frame_targets",
    "collate_temporal_windows",
    "rotate_vector_possession_relative",
    "summarize_split_distribution",
    "to_possession_relative_coords",
]
