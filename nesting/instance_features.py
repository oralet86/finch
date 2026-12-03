"""Extract static problem features and placed-layout features for 2D strip packing.

Input JSON files describe a 2D irregular strip-packing problem with a fixed
``strip_height`` and polygon ``items`` (each with ``demand``, ``shape.data``, and
allowed ``orientation.rotation``). Solution JSON files add ``solution.strip_width``
(x-axis strip length) and ``solution.layout.placed_items``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient

from .runner import REPOSITORY_ROOT

DEFAULT_INPUT_DIR = REPOSITORY_ROOT / "vendor" / "sparrow-src" / "data" / "input"

FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "scale_count": (
        "n_items",
        "n_types",
        "items_per_type",
        "strip_aspect_lb",
        "mean_area_rel_h2",
        "max_diam_rel_h",
        "mean_diam_rel_h",
        "max_obb_short_rel_h",
    ),
    "homogeneity": (
        "max_group_count_share",
        "max_group_area_share",
        "hhi_count",
        "hhi_area",
        "entropy_norm_count",
        "entropy_norm_area",
    ),
    "size_hierarchy": (
        "area_ratio_log10",
        "area_cv",
        "area_gini",
        "large_kick_count_share",
        "small_filler_share",
    ),
    "concavity_interlock": (
        "concavity_area_w",
        "concavity_max",
        "concavity_cv",
        "reflex_vertex_frac",
        "pocket_depth_w",
        "pocket_count_mean",
        "interlock_index",
    ),
    "shape_geometry": (
        "vertices_mean",
        "vertices_max",
        "rectangularity_w",
        "elongation_w",
        "rectilinearity_w",
        "isoperimetric_w",
    ),
    "orientation": (
        "rot_n_angles_log2",
        "rot_has_90deg",
        "rot_is_continuous",
    ),
}

LAYOUT_FEATURES: tuple[str, ...] = (
    "start_density",
    "headroom_1_minus_d",
    "x_fill_std",
    "x_fill_cv",
    "x_fill_front_back_diff",
    "x_fill_tail20_deficit",
    "x_fill_min_slice",
    "bbox_overlap_pairs_per_item",
)


def _polygon_from_pts(pts: Sequence[Sequence[float]]) -> Polygon:
    poly = Polygon(pts)
    if not poly.is_valid:
        # buffer(0) repairs self-touching rings in Shapely.
        poly = poly.buffer(0.0)
        if not isinstance(poly, Polygon):
            # Keep largest component if repair splits a degenerate touch.
            poly = max(poly.geoms, key=lambda g: g.area)  # type: ignore[attr-defined]
    # Enforce CCW ring order so negative cross products mark reflex corners.
    return orient(poly, sign=1.0)


def _hull_diameter(hull: Polygon) -> float:
    # Drop Shapely's repeated closing vertex before computing pairwise distances.
    coords = np.asarray(hull.exterior.coords[:-1], dtype=float)
    if len(coords) < 2:
        return 0.0
    diff = coords[:, None, :] - coords[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return float(math.sqrt(float(np.max(d2))))


def _obb_metrics(poly: Polygon) -> tuple[float, float, float, float]:
    """Return oriented bounding box (area, long_side, short_side, long_edge_angle)."""
    mrr = poly.minimum_rotated_rectangle
    if not isinstance(mrr, Polygon):
        minx, miny, maxx, maxy = poly.bounds
        w, h = max(maxx - minx, 1e-9), max(maxy - miny, 1e-9)
        return w * h, max(w, h), min(w, h), 0.0
    pts = np.asarray(mrr.exterior.coords[:-1], dtype=float)
    if len(pts) < 4:
        minx, miny, maxx, maxy = poly.bounds
        w, h = max(maxx - minx, 1e-9), max(maxy - miny, 1e-9)
        return w * h, max(w, h), min(w, h), 0.0
    e0 = pts[1] - pts[0]
    e1 = pts[2] - pts[1]
    l0 = float(np.linalg.norm(e0))
    l1 = float(np.linalg.norm(e1))
    if l0 >= l1:
        long_s, short_s = l0, max(l1, 1e-9)
        angle = float(math.atan2(e0[1], e0[0]))
    else:
        long_s, short_s = l1, max(l0, 1e-9)
        angle = float(math.atan2(e1[1], e1[0]))
    return max(float(mrr.area), 1e-9), long_s, short_s, angle


def _vertex_and_edge_metrics(
    poly: Polygon, hull: Polygon, diam: float, obb_angle: float
) -> tuple[int, float, float, int, float]:
    """Return (n_verts, reflex_frac, pocket_depth, n_pockets, rectilinearity)."""
    coords = np.asarray(poly.exterior.coords[:-1], dtype=float)
    n = len(coords)
    if n < 3:
        return n, 0.0, 0.0, 0, 1.0

    prev_pts = np.roll(coords, 1, axis=0)
    next_pts = np.roll(coords, -1, axis=0)
    v1 = coords - prev_pts
    v2 = next_pts - coords
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    # Counter-clockwise rings give negative cross products at concave (reflex) vertices.
    tol = 1e-9 * (diam * diam + 1.0)
    is_reflex = cross < -tol
    reflex_frac = float(np.mean(is_reflex))

    # Count distinct concave pockets by rising False->True transitions around the ring.
    if not np.any(is_reflex):
        n_pockets = 0
    elif np.all(is_reflex):
        n_pockets = 1
    else:
        shifted = np.roll(is_reflex, 1)
        n_pockets = int(np.sum(is_reflex & (~shifted)))

    # Maximum inward distance from a reflex vertex to the convex hull, over diameter.
    hull_boundary = hull.boundary
    max_depth = 0.0
    if diam > 1e-9 and np.any(is_reflex):
        for idx in np.flatnonzero(is_reflex):
            d = float(hull_boundary.distance(Point(coords[idx, 0], coords[idx, 1])))
            if d > max_depth:
                max_depth = d
    pocket_depth = max_depth / max(diam, 1e-9)

    # Perimeter fraction aligned within 5 deg of the oriented bounding box axes.
    edges = next_pts - coords
    lengths = np.linalg.norm(edges, axis=1)
    total_len = float(np.sum(lengths))
    if total_len <= 1e-9:
        rectilinearity = 1.0
    else:
        angles = np.arctan2(edges[:, 1], edges[:, 0]) - obb_angle
        # Fold relative edge angles modulo pi/2 to measure deviation from box axes.
        mod_half_pi = np.abs(
            ((angles + math.pi / 4.0) % (math.pi / 2.0)) - math.pi / 4.0
        )
        aligned = mod_half_pi <= math.radians(5.0)
        rectilinearity = float(np.sum(lengths[aligned]) / total_len)

    return n, reflex_frac, pocket_depth, n_pockets, rectilinearity


def _gini(values: np.ndarray) -> float:
    """Compute the Gini inequality index in [0, 1] for non-negative values."""
    if len(values) == 0 or float(np.sum(values)) <= 0.0:
        return 0.0
    s = np.sort(values)
    n = len(s)
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * np.sum(idx * s) / (n * np.sum(s))) - (n + 1.0) / n)


def _rotation_stats(orientation: Mapping[str, Any]) -> tuple[float, float, float]:
    """Return (log2_allowed_angles, allows_90deg, is_continuous)."""
    rot = orientation.get("rotation", {})
    mode = str(rot.get("mode", "discrete"))
    if mode == "continuous":
        # Use 1-degree steps (360 angles) as a finite proxy for continuous rotation.
        return math.log2(360.0), 1.0, 1.0
    if mode == "stepped":
        step = max(float(rot.get("step", 90.0)), 1.0)
        n_ang = max(1.0, 360.0 / step)
        has_90 = 1.0 if abs((90.0 / step) - round(90.0 / step)) < 1e-6 else 0.0
        return math.log2(n_ang), has_90, 0.0
    angles = [float(a) % 360.0 for a in rot.get("angles", [0.0])]
    n_ang = max(len(set(round(a, 4) for a in angles)), 1)
    has_90 = (
        1.0
        if any(abs(a - 90.0) < 1e-3 or abs(a - 270.0) < 1e-3 for a in angles)
        else 0.0
    )
    return math.log2(float(n_ang)), has_90, 0.0


def extract_instance_features(instance_path: Path) -> dict[str, float]:
    """Compute 35 static geometric and structural features for one problem JSON.

    Feature keys suffixed with ``_w`` are weighted by piece area; ``hhi_*`` are
    Herfindahl-Hirschman concentration indices over piece types.
    """
    raw = json.loads(instance_path.read_text(encoding="utf-8"))
    strip_h = float(raw["strip_height"])
    items = raw["items"]

    # Expand per-type descriptors by demand so averages weight each placed copy equally.
    type_demands: list[int] = []
    type_areas: list[float] = []
    type_hull_areas: list[float] = []

    item_areas: list[float] = []
    item_diams: list[float] = []
    item_obb_shorts: list[float] = []
    item_concavities: list[float] = []
    item_reflex_fracs: list[float] = []
    item_pocket_depths: list[float] = []
    item_pocket_counts: list[float] = []
    item_verts: list[float] = []
    item_rectangularities: list[float] = []
    item_elongations: list[float] = []
    item_rectilinearities: list[float] = []
    item_isoperimetrics: list[float] = []
    item_rot_log2: list[float] = []
    item_rot_90: list[float] = []
    item_rot_cont: list[float] = []

    for it in items:
        demand = int(it.get("demand", 1))
        poly = _polygon_from_pts(it["shape"]["data"])
        area = max(float(poly.area), 1e-9)
        perim = max(float(poly.length), 1e-9)
        hull = poly.convex_hull
        hull_area = max(float(hull.area), area)
        diam = _hull_diameter(hull) if isinstance(hull, Polygon) else 0.0
        obb_area, long_s, short_s, obb_angle = _obb_metrics(poly)
        n_v, r_frac, p_depth, n_pock, rectil = _vertex_and_edge_metrics(
            poly, hull if isinstance(hull, Polygon) else poly, diam, obb_angle
        )
        conc = max(0.0, 1.0 - area / hull_area)
        rectang = min(1.0, area / obb_area)
        elong = long_s / max(short_s, 1e-9)
        isop = min(1.0, 4.0 * math.pi * area / (perim * perim))
        r_log2, r_90, r_cont = _rotation_stats(it.get("orientation", {}))

        type_demands.append(demand)
        type_areas.append(area)
        type_hull_areas.append(hull_area)

        for _ in range(demand):
            item_areas.append(area)
            item_diams.append(diam)
            item_obb_shorts.append(short_s)
            item_concavities.append(conc)
            item_reflex_fracs.append(r_frac)
            item_pocket_depths.append(p_depth)
            item_pocket_counts.append(float(n_pock))
            item_verts.append(float(n_v))
            item_rectangularities.append(rectang)
            item_elongations.append(elong)
            item_rectilinearities.append(rectil)
            item_isoperimetrics.append(isop)
            item_rot_log2.append(r_log2)
            item_rot_90.append(r_90)
            item_rot_cont.append(r_cont)

    n_items = float(sum(type_demands))
    n_types = float(len(type_demands))
    areas_arr = np.asarray(item_areas, dtype=float)
    total_area = float(np.sum(areas_arr))
    area_weights = areas_arr / max(total_area, 1e-9)

    def wmean(vals: Sequence[float]) -> float:
        return float(np.sum(np.asarray(vals, dtype=float) * area_weights))

    # Normalize type entropy by log(n_items) so repeated copies lower the score.
    p_count = np.asarray(type_demands, dtype=float) / max(n_items, 1.0)
    t_area_tot = np.asarray(type_demands, dtype=float) * np.asarray(
        type_areas, dtype=float
    )
    p_area = t_area_tot / max(float(np.sum(t_area_tot)), 1e-9)
    log_n = math.log(max(n_items, 2.0))
    ent_count = float(-np.sum(p_count * np.log(np.maximum(p_count, 1e-12)))) / log_n
    ent_area = float(-np.sum(p_area * np.log(np.maximum(p_area, 1e-12)))) / log_n

    # Fraction of pieces in the largest hull-area types covering 75% of total hull area.
    hull_order = sorted(
        range(len(type_demands)),
        key=lambda i: type_hull_areas[i],
        reverse=True,
    )
    total_hull = sum(type_demands[i] * type_hull_areas[i] for i in hull_order)
    acc_hull = 0.0
    large_count = 0
    for i in hull_order:
        large_count += type_demands[i]
        acc_hull += type_demands[i] * type_hull_areas[i]
        if acc_hull >= 0.75 * total_hull:
            break

    # Share of small filler pieces whose area is below one quarter of the median area.
    med_area = float(np.median(areas_arr))
    small_filler = float(np.mean(areas_arr < 0.25 * med_area))
    conc_arr = np.asarray(item_concavities, dtype=float)
    conc_w = wmean(item_concavities)
    pocket_w = wmean(item_pocket_depths)

    return {
        # Scale and count (strip_aspect_lb is lower-bound length/height at 100% fill).
        "n_items": n_items,
        "n_types": n_types,
        "items_per_type": n_items / max(n_types, 1.0),
        "strip_aspect_lb": total_area / max(strip_h * strip_h, 1e-9),
        "mean_area_rel_h2": float(np.mean(areas_arr)) / max(strip_h * strip_h, 1e-9),
        "max_diam_rel_h": float(np.max(item_diams)) / max(strip_h, 1e-9),
        "mean_diam_rel_h": wmean(item_diams) / max(strip_h, 1e-9),
        "max_obb_short_rel_h": float(np.max(item_obb_shorts)) / max(strip_h, 1e-9),
        # Homogeneity (HHI = Herfindahl-Hirschman Index).
        "max_group_count_share": float(np.max(p_count)),
        "max_group_area_share": float(np.max(p_area)),
        "hhi_count": float(np.sum(p_count * p_count)),
        "hhi_area": float(np.sum(p_area * p_area)),
        "entropy_norm_count": ent_count,
        "entropy_norm_area": ent_area,
        # Size hierarchy.
        "area_ratio_log10": math.log10(
            float(np.max(areas_arr)) / max(float(np.min(areas_arr)), 1e-9)
        ),
        "area_cv": float(np.std(areas_arr) / max(float(np.mean(areas_arr)), 1e-9)),
        "area_gini": _gini(areas_arr),
        "large_kick_count_share": float(large_count) / max(n_items, 1.0),
        "small_filler_share": small_filler,
        # Concavity and interlocking (combines concavity, fillers, and pockets).
        "concavity_area_w": conc_w,
        "concavity_max": float(np.max(conc_arr)),
        "concavity_cv": float(np.std(conc_arr) / max(float(np.mean(conc_arr)), 1e-9))
        if float(np.mean(conc_arr)) > 1e-6
        else 0.0,
        "reflex_vertex_frac": float(np.mean(item_reflex_fracs)),
        "pocket_depth_w": pocket_w,
        "pocket_count_mean": float(np.mean(item_pocket_counts)),
        "interlock_index": conc_w * (1.0 + small_filler) * (1.0 + pocket_w),
        # Shape geometry.
        "vertices_mean": float(np.mean(item_verts)),
        "vertices_max": float(np.max(item_verts)),
        "rectangularity_w": wmean(item_rectangularities),
        "elongation_w": wmean(item_elongations),
        "rectilinearity_w": wmean(item_rectilinearities),
        "isoperimetric_w": wmean(item_isoperimetrics),
        # Allowed orientations.
        "rot_n_angles_log2": float(np.mean(item_rot_log2)),
        "rot_has_90deg": float(np.mean(item_rot_90)),
        "rot_is_continuous": float(np.mean(item_rot_cont)),
    }


def extract_layout_features(
    solution_path: Path, *, n_slices: int = 10
) -> dict[str, float]:
    """Compute density, x-slice fill profile, and bbox overlap for a solution JSON.

    Assumes placed polygons are non-overlapping; keys like ``start_density`` and
    ``headroom_1_minus_d`` treat the loaded solution as a starting layout.
    """
    raw = json.loads(solution_path.read_text(encoding="utf-8"))
    strip_h = float(raw["strip_height"])
    sol = raw["solution"]
    strip_w = float(sol["strip_width"])
    items_by_id = {
        int(it["id"]): _polygon_from_pts(it["shape"]["data"]) for it in raw["items"]
    }

    placed_polys: list[Polygon] = []
    bboxes: list[tuple[float, float, float, float]] = []
    total_area = 0.0
    for placed in sol["layout"]["placed_items"]:
        base = items_by_id[int(placed["item_id"])]
        tf = placed["transformation"]
        rot_deg = float(tf["rotation"])
        tx, ty = float(tf["translation"][0]), float(tf["translation"][1])
        # Solver transform: rotate about (0, 0) in degrees, then translate by (tx, ty).
        poly = affinity.rotate(base, rot_deg, origin=(0.0, 0.0), use_radians=False)
        poly = affinity.translate(poly, xoff=tx, yoff=ty)
        placed_polys.append(poly)
        bboxes.append(poly.bounds)
        total_area += float(poly.area)

    density = total_area / max(strip_h * strip_w, 1e-9)

    # Local fill density across n_slices equal vertical strips along x.
    slice_w = strip_w / float(n_slices)
    slice_area = max(slice_w * strip_h, 1e-9)
    slice_fills = np.zeros(n_slices, dtype=float)
    for poly, (minx, _, maxx, _) in zip(placed_polys, bboxes, strict=True):
        s_lo = max(0, math.floor(minx / slice_w))
        s_hi = min(n_slices - 1, math.floor(maxx / slice_w))
        for s in range(s_lo, s_hi + 1):
            sl_box = box(s * slice_w, 0.0, (s + 1) * slice_w, strip_h)
            slice_fills[s] += float(poly.intersection(sl_box).area) / slice_area

    # Mean number of axis-aligned bounding-box neighbors overlapping each placed item.
    n_p = len(bboxes)
    b_arr = np.asarray(bboxes, dtype=float)
    if n_p > 1:
        x_ov = (b_arr[:, None, 0] < b_arr[None, :, 2]) & (
            b_arr[None, :, 0] < b_arr[:, None, 2]
        )
        y_ov = (b_arr[:, None, 1] < b_arr[None, :, 3]) & (
            b_arr[None, :, 1] < b_arr[:, None, 3]
        )
        ov_mat = x_ov & y_ov
        np.fill_diagonal(ov_mat, False)
        bbox_ov_per_item = float(np.sum(ov_mat)) / float(n_p)
    else:
        bbox_ov_per_item = 0.0

    half = n_slices // 2
    tail_k = max(1, n_slices // 5)
    mean_fill = float(np.mean(slice_fills))
    return {
        "start_density": density,
        "headroom_1_minus_d": 1.0 - density,
        "x_fill_std": float(np.std(slice_fills)),
        "x_fill_cv": float(np.std(slice_fills) / max(mean_fill, 1e-9)),
        "x_fill_front_back_diff": float(
            np.mean(slice_fills[:half]) - np.mean(slice_fills[half:])
        ),
        "x_fill_tail20_deficit": mean_fill - float(np.mean(slice_fills[-tail_k:])),
        "x_fill_min_slice": float(np.min(slice_fills)),
        "bbox_overlap_pairs_per_item": bbox_ov_per_item,
    }


def extract_all_instances(
    input_dir: Path = DEFAULT_INPUT_DIR, *, include_continuous_variants: bool = False
) -> dict[str, dict[str, float]]:
    """Extract static features for every problem JSON in ``input_dir``.

    Skips files ending in ``_c.json`` (continuous-rotation copies of discrete
    benchmarks) unless ``include_continuous_variants=True``.
    """
    out: dict[str, dict[str, float]] = {}
    for p in sorted(input_dir.glob("*.json")):
        if not include_continuous_variants and p.stem.endswith("_c"):
            continue
        out[p.stem] = extract_instance_features(p)
    return out
