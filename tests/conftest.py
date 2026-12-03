"""Shared pytest fixtures for 2D irregular strip-packing (nesting) unit tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

# Minimal valid 2D strip-packing solution JSON: two 4x4 squares in a 20x10 strip.
TOY_SOLUTION: dict[str, Any] = {
    "name": "toy",
    "strip_height": 10.0,
    "items": [
        {
            "id": 0,
            "demand": 2,
            "orientation": {"rotation": {"mode": "discrete", "angles": [0]}},
            "shape": {
                "type": "simple_polygon",
                "data": [[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]],
            },
        }
    ],
    "solution": {
        "strip_width": 20.0,
        "layout": {
            "container_id": 0,
            "placed_items": [
                {
                    "item_id": 0,
                    "transformation": {"rotation": 0, "translation": [0, 0]},
                },
                {
                    "item_id": 0,
                    "transformation": {"rotation": 0, "translation": [5, 0]},
                },
            ],
        },
    },
}


@pytest.fixture
def bank(tmp_path: Path) -> dict[tuple[str, int], Path]:
    """Return 5 toy warm-start JSON paths per problem across 3 benchmark names.

    Keys are ``(problem_name, layout_seed)`` with 1-based seeds 1..5; all files
    share ``TOY_SOLUTION`` because job-builder tests only need valid distinct files.
    """
    paths: dict[tuple[str, int], Path] = {}
    for name in ("gardeyn4", "shirts", "swim"):
        for seed in range(1, 6):
            path = tmp_path / f"{name}-{seed}.json"
            path.write_text(json.dumps(TOY_SOLUTION), encoding="utf-8")
            paths[(name, seed)] = path
    return paths
