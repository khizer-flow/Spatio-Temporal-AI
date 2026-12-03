"""Bounded 2-D Voronoi pitch-control area computation (`FR-01` / `WP-03`).

Uses 4-wall reflection mirroring across the ``105 m x 68 m`` pitch boundaries before
calling ``scipy.spatial.Voronoi`` so every original player's Voronoi cell is closed,
exact, and sums to ``7,140.0 m^2``.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import Voronoi


def _polygon_area(vertices: np.ndarray) -> float:
    """Compute the area of a simple 2-D polygon via the shoelace formula."""
    if len(vertices) < 3:
        return 0.0
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * abs(
        float(np.dot(x[:-1], y[1:]) + x[-1] * y[0] - np.dot(y[:-1], x[1:]) - y[-1] * x[0])
    )


def voronoi_areas(
    points: np.ndarray,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
) -> np.ndarray:
    """Compute exact pitch-bounded Voronoi areas (m^2) for ``N`` player positions.

    Input coordinates are copied and clipped solely for Voronoi tessellation; stored
    tracking positions are never mutated. Duplicate coordinates receive a deterministic
    ``1e-6 m`` jitter so Qhull remains non-degenerate.

    Args:
        points: Array of shape ``(N, 2)`` in canonical center-origin meters.
        pitch_length: Pitch length in meters (default ``105.0``).
        pitch_width: Pitch width in meters (default ``68.0``).

    Returns:
        1-D float64 array of shape ``(N,)`` with areas in ``m^2`` summing to
        ``pitch_length * pitch_width`` (``7140.0 m^2``) whenever ``N >= 1``.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points must have shape (N, 2), got {pts.shape}.")

    n = len(pts)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    total_area = pitch_length * pitch_width
    if n == 1:
        return np.array([total_area], dtype=np.float64)

    half_l = pitch_length / 2.0
    half_w = pitch_width / 2.0

    # Clip a working copy strictly inside the pitch so reflected cells stay well-formed
    eps_wall = 1e-4
    clipped = pts.copy()
    clipped[:, 0] = np.clip(clipped[:, 0], -half_l + eps_wall, half_l - eps_wall)
    clipped[:, 1] = np.clip(clipped[:, 1], -half_w + eps_wall, half_w - eps_wall)

    # Deterministic jitter for exact duplicate coordinates (fast-path skips 2-D unique when all distinct)
    qx = np.rint(clipped[:, 0] * 1e6).astype(np.int64)
    qy = np.rint(clipped[:, 1] * 1e6).astype(np.int64)
    packed = (qx << 32) ^ (qy & 0xFFFFFFFF)
    if len(np.unique(packed)) < n:
        _, inv, counts = np.unique(
            np.round(clipped, decimals=6), axis=0, return_inverse=True, return_counts=True
        )
        if np.any(counts > 1):
            seen: dict[int, int] = {}
            for idx, grp in enumerate(inv):
                k = seen.get(int(grp), 0)
                if k > 0:
                    angle = 2.0 * np.pi * k / max(int(counts[grp]), 2)
                    clipped[idx, 0] += 1e-6 * np.cos(angle)
                    clipped[idx, 1] += 1e-6 * np.sin(angle)
                seen[int(grp)] = k + 1

    # Mirror points across all four pitch walls
    left = np.column_stack((-pitch_length - clipped[:, 0], clipped[:, 1]))
    right = np.column_stack((pitch_length - clipped[:, 0], clipped[:, 1]))
    bottom = np.column_stack((clipped[:, 0], -pitch_width - clipped[:, 1]))
    top = np.column_stack((clipped[:, 0], pitch_width - clipped[:, 1]))

    all_pts = np.vstack([clipped, left, right, bottom, top])
    vor = Voronoi(all_pts)

    areas = np.zeros(n, dtype=np.float64)
    for i in range(n):
        reg_idx = vor.point_region[i]
        vert_indices = vor.regions[reg_idx]
        if not vert_indices or -1 in vert_indices:
            continue
        verts = vor.vertices[vert_indices]
        # Order vertices counter-clockwise around centroid for shoelace formula
        centroid = verts.mean(axis=0)
        angles = np.arctan2(verts[:, 1] - centroid[1], verts[:, 0] - centroid[0])
        verts_sorted = verts[np.argsort(angles)]
        areas[i] = _polygon_area(verts_sorted)

    return areas
