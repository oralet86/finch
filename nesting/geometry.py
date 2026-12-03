"""Load Sparrow solution JSONs and verify overlap and density bounds.

Reads ``strip_height`` (y-axis), ``solution.strip_width`` (x-axis length),
``items``, and ``solution.layout.placed_items``.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon

# Dimensionless area ratio (overlap / total piece area) allowed in valid layouts.
MAX_OVERLAP_TOL = 1e-9
# Maximum difference (in density percentage points, 0-100) between log and JSON.
DENSITY_PARITY_TOL = 0.01


@dataclass
class Layout:
    """Placed 2D strip-packing layout loaded from a solver solution JSON.

    ``length`` is the strip extent along x (JSON ``solution.strip_width``) and
    ``width`` is the fixed strip height along y (JSON ``strip_height``).
    """

    length: float
    width: float
    kinds: np.ndarray
    polygons: list[Polygon]

    @property
    def density(self) -> float:
        """Total polygon area divided by strip area, as a fraction in [0, 1]."""
        return sum(p.area for p in self.polygons) / (self.length * self.width)

    def centres(self) -> np.ndarray:
        """Polygon centroids divided by strip height ``width``."""
        return np.array([p.centroid.coords[0] for p in self.polygons]) / self.width


def solution_layout(solution: Path) -> Layout:
    """Load placed polygons from a solver solution JSON.

    Each piece is rotated counter-clockwise in degrees about (0, 0), then
    translated by its ``transformation.translation`` vector.
    """
    data = json.loads(solution.read_text(encoding="utf-8"))
    shapes = {i["id"]: shapely.Polygon(i["shape"]["data"]) for i in data["items"]}
    kinds: list[int] = []
    placed: list[Polygon] = []
    for item in data["solution"]["layout"]["placed_items"]:
        move = item["transformation"]
        # Shapely's rotate() uses degrees by default (use_radians=False).
        turned = affinity.rotate(
            shapes[item["item_id"]], move["rotation"], origin=(0, 0)
        )
        kinds.append(item["item_id"])
        placed.append(affinity.translate(turned, *move["translation"]))
    # Solver JSON calls the x-axis strip length strip_width and y-axis strip_height.
    return Layout(
        float(data["solution"]["strip_width"]),
        float(data["strip_height"]),
        np.array(kinds),
        placed,
    )


def overlap_share(solution: Path) -> float:
    """Return out-of-strip area plus pairwise overlap divided by total piece area.

    Sums out-of-strip area and every intersecting pair separately, so multi-way
    overlaps are counted per pair as a conservative upper bound.
    """
    picture = solution_layout(solution)
    # Repair float32 self-touching vertices so GEOS intersection calls do not crash.
    placed = [p if p.is_valid else shapely.make_valid(p) for p in picture.polygons]
    strip = shapely.box(0.0, 0.0, picture.length, picture.width)
    wrong = sum(p.area - p.intersection(strip).area for p in placed)
    tree = shapely.STRtree(placed)
    # Shapely 2 STRtree.query returns a (2, N) index array; keep first < second once.
    for first, second in tree.query(placed, predicate="intersects").T:
        if first < second:
            wrong += placed[first].intersection(placed[second]).area
    return float(wrong / sum(p.area for p in placed))


def verify_solutions(
    rows: Sequence[dict[str, Any]],
    *,
    repo_root: Path,
    cold_start: bool = False,
    record: str = "",
) -> dict[str, float]:
    """Check feasibility, overlap, log-vs-JSON density agreement, and cold-start flag.

    Each dict in ``rows`` must contain ``key``, ``feasible``, ``solution`` (path
    relative to ``repo_root``), and ``density`` (in percent, 0-100), plus ``warm``
    when ``cold_start=True`` (meaning runs must start from scratch, not from a saved
    layout). Raises ``ValueError`` on geometry or density failures and
    ``RuntimeError`` if any warm-started run is present under ``cold_start=True``.
    """
    prefix = f"{record}: " if record else ""
    invalid = [str(r["key"]) for r in rows if not r.get("feasible", False)]
    if invalid:
        raise ValueError(f"{prefix}{len(invalid)} invalid runs, e.g. {invalid[:3]}")
    max_overlap = 0.0
    max_dens_err = 0.0
    for row in rows:
        sol_path = repo_root / str(row["solution"])
        ov = float(overlap_share(sol_path))
        if ov >= MAX_OVERLAP_TOL:
            raise ValueError(
                f"{prefix}run {row['key']} failed geometric overlap check: {ov:.3e}"
            )
        # Convert Layout.density fraction in [0, 1] to percent to match logged density.
        recomputed = 100.0 * solution_layout(sol_path).density
        err = abs(float(row["density"]) - recomputed)
        if err > DENSITY_PARITY_TOL:
            raise ValueError(
                f"{prefix}run {row['key']} density mismatch: "
                f"log={row['density']:.4f}, json={recomputed:.4f}"
            )
        max_overlap = max(max_overlap, ov)
        max_dens_err = max(max_dens_err, err)

    # Every invalid row raises above, so reaching this return means 100% valid.
    meta: dict[str, float] = {
        "runs": float(len(rows)),
        "valid_share": 1.0,
        "max_overlap_share": max_overlap,
        "max_density_error": max_dens_err,
    }
    if cold_start:
        warm_count = sum(1 for r in rows if r.get("warm"))
        meta["warm_runs"] = float(warm_count)
        if warm_count > 0:
            raise RuntimeError(f"{prefix}warm-start runs detected: {meta}")
    return meta
