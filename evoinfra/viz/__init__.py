"""Built-in self-contained HTML + inline SVG visualization engine for EvoInfra."""
from __future__ import annotations

from evoinfra.viz.dashboard import (
    render_comparison_dashboard,
    render_run_dashboard,
    render_run_dashboard_from_dir,
)

__all__ = [
    "render_run_dashboard",
    "render_run_dashboard_from_dir",
    "render_comparison_dashboard",
]
