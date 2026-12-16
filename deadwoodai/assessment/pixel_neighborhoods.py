"""Raster-only summaries of wood scores and possible links between nearby fragments.

Links are hypotheses for review. They never modify scores or add wood pixels.
Coordinates and distances are measured on an approximately metric analysis grid.
"""
from __future__ import annotations

import math
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def score_coverage(scores: np.ndarray, pixel_area_m2: float, thresholds=(0.35, 0.5, 0.7)):
    """Summarize finite scores. Soft area is a score-weighted area, not ground truth."""
    values = np.asarray(scores)
    valid = values[np.isfinite(values)]
    if np.any((valid < 0) | (valid > 1)):
        raise ValueError("Finite scores must be between zero and one")
    return {
        "valid_area_m2": float(valid.size * pixel_area_m2),
        "score_weighted_area_m2": float(valid.sum(dtype=np.float64) * pixel_area_m2),
        **{f"area_ge_{t:g}_m2": float(np.count_nonzero(valid >= t) * pixel_area_m2)
           for t in thresholds},
    }


def neighborhood_summary(scores: np.ndarray, pixel_size_m: float, threshold=0.35,
                         max_gap_m=2.0, max_angle_deg=30.0):
    """Measure local support and propose aligned links without filling gaps.

    Each connected component remains in the inventory. Candidate links use
    endpoint Euclidean distance, component orientation and gap alignment.
    Short components without a reliable direction may attach to a directed
    component. A greedy endpoint matching prevents branching at an endpoint.
    """
    a = np.asarray(scores)
    if a.ndim != 2 or pixel_size_m <= 0:
        raise ValueError("Expected a 2D grid with positive pixel size")
    valid = np.isfinite(a)
    mask = valid & (a >= threshold)
    labels, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    neighbors = ndimage.convolve(mask.astype(np.uint8), kernel, mode="constant", cval=0)
    support = float(np.mean(neighbors[mask] >= 2)) if mask.any() else 0.0
    nodes = []
    for ident, sl in enumerate(ndimage.find_objects(labels), 1):
        if sl is None:
            continue
        rr, cc = np.nonzero(labels[sl] == ident)
        pts = np.column_stack((cc + sl[1].start + 0.5, rr + sl[0].start + 0.5)) * pixel_size_m
        center = pts.mean(axis=0)
        direction = None
        ends = np.stack((center, center))
        if len(pts) >= 3:
            centered = pts - center
            eigenvalues, vectors = np.linalg.eigh(centered.T @ centered / len(pts))
            axis = vectors[:, -1]
            projection = centered @ axis
            ends = np.stack((pts[np.argmin(projection)], pts[np.argmax(projection)]))
            length = float(projection.max() - projection.min())
            ratio = math.sqrt(float(eigenvalues[-1] / max(eigenvalues[0], 1e-12)))
            if length >= 0.5 and ratio >= 2:
                direction = axis
        nodes.append((center, ends, direction))
    result = {"components": int(n), "neighbor_support": support, "proposed_links": 0,
              "linked_components": 0, "linked_component_fraction": 0.0}
    if n < 2:
        return result
    endpoints = np.concatenate([node[1] for node in nodes])
    tree = cKDTree(endpoints)
    # Limit each endpoint to its nearest neighbors in dense scenes.
    distances, indices = tree.query(endpoints, k=min(16, len(endpoints)),
                                    distance_upper_bound=max_gap_m)
    cos_limit = math.cos(math.radians(max_angle_deg))
    candidates = []
    for i in range(len(endpoints)):
        for dist, j in zip(distances[i, 1:], indices[i, 1:]):
            j = int(j)
            if j >= len(endpoints) or j <= i or i // 2 == j // 2 or dist <= 1e-9:
                continue
            di, dj = nodes[i // 2][2], nodes[j // 2][2]
            if di is None and dj is None:
                continue
            gap = (endpoints[j] - endpoints[i]) / dist
            if any(abs(float(axis @ gap)) < cos_limit for axis in (di, dj) if axis is not None):
                continue
            if di is not None and dj is not None and abs(float(di @ dj)) < cos_limit:
                continue
            # The gap must extend outwards from each directed endpoint.
            ok = True
            for k, axis, toward in ((i, di, gap), (j, dj, -gap)):
                if axis is not None:
                    outward = endpoints[k] - nodes[k // 2][0]
                    if float(outward @ toward) <= 0:
                        ok = False
            if ok:
                candidates.append((float(dist), i, j))
    parent = list(range(len(nodes)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    used, linked, count = set(), set(), 0
    for _, i, j in sorted(candidates):
        a_id, b_id = i // 2, j // 2
        if i in used or j in used or root(a_id) == root(b_id):
            continue
        parent[root(a_id)] = root(b_id)
        used.update((i, j))
        linked.update((a_id, b_id))
        count += 1
    result.update(proposed_links=count, linked_components=len(linked),
                  linked_component_fraction=len(linked) / len(nodes))
    return result
