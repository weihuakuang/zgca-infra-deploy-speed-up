"""Pluggable evolutionary archives: Pareto, MAP-Elites Island, and HERO Sub-Edit Recombiner."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from evoinfra.contracts import VERDICT_OK, ArchiveProtocol, TaskSpec, TrajectoryRecord


def _dominates(a: Dict[str, Any], b: Dict[str, Any], objectives: Dict[str, str]) -> bool:
    better_in_one = False
    for metric, direction in objectives.items():
        va = a.get(metric)
        vb = b.get(metric)
        if va is None or vb is None:
            continue
        if direction == "min":
            if va > vb:
                return False
            if va < vb:
                better_in_one = True
        else:
            if va < vb:
                return False
            if va > vb:
                better_in_one = True
    return better_in_one


class ParetoArchive:
    """Multi-objective Pareto archive anchored on baseline."""

    name: str = "pareto"

    def __init__(self, task: TaskSpec, baseline_payload: Dict[str, Any]) -> None:
        self.task = task
        self.objectives = {task.primary_metric: task.primary_direction}
        self.objectives.update(task.secondary_metrics)
        self.entries: List[Dict[str, Any]] = [
            {
                "id": "baseline",
                "payload": dict(baseline_payload),
                "metrics": dict(task.baseline_metrics),
                "reward": 0.0,
            }
        ]

    def add(self, trajectory: TrajectoryRecord) -> None:
        if trajectory.verdict != VERDICT_OK:
            return
        metrics = trajectory.verify_result.get("metrics") or {}
        if not metrics:
            return
        self.entries.append(
            {
                "id": trajectory.candidate.get("candidate_id", trajectory.trajectory_id),
                "payload": dict(trajectory.candidate.get("payload") or {}),
                "metrics": dict(metrics),
                "reward": float(trajectory.reward),
            }
        )

    def frontier(self, limit: int = 5) -> List[Dict[str, Any]]:
        nd: List[Dict[str, Any]] = []
        for i, item in enumerate(self.entries):
            dominated = False
            for j, other in enumerate(self.entries):
                if i != j and _dominates(other["metrics"], item["metrics"], self.objectives):
                    dominated = True
                    break
            if not dominated:
                nd.append(item)
        nd.sort(key=lambda x: x.get("reward", 0.0), reverse=True)
        return nd[:limit]

    def select_anchor(self, round_idx: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        front = self.frontier(limit=8)
        # Never regress back to raw baseline once positive-reward verified elites exist
        elites = [e for e in front if e.get("id") != "baseline" and float(e.get("reward", 0.0)) > 0.0]
        pool = elites if elites else front
        chosen = pool[round_idx % len(pool)] if pool else self.entries[0]
        return chosen["id"], dict(chosen["payload"]), dict(chosen["metrics"])


class IslandArchive(ParetoArchive):
    """MAP-Elites behavioral island grid (latency tier x VRAM tier)."""

    name: str = "island"

    def __init__(self, task: TaskSpec, baseline_payload: Dict[str, Any]) -> None:
        super().__init__(task, baseline_payload)
        self.cells: Dict[Tuple[int, int], Dict[str, Any]] = {(1, 1): self.entries[0]}

    def _cell_key(self, metrics: Dict[str, Any]) -> Tuple[int, int]:
        base_lat = float(self.task.baseline_metrics.get("e2e_p99", 5000.0) or 5000.0)
        base_mem = float(self.task.baseline_metrics.get("vram_peak_gb", 68.0) or 68.0)
        lat = float(metrics.get("e2e_p99", base_lat) or base_lat)
        mem = float(metrics.get("vram_peak_gb", base_mem) or base_mem)
        lat_bin = 0 if lat < base_lat * 0.85 else (1 if lat <= base_lat * 1.02 else 2)
        mem_bin = 0 if mem < base_mem * 0.95 else (1 if mem <= base_mem * 1.02 else 2)
        return (lat_bin, mem_bin)

    def add(self, trajectory: TrajectoryRecord) -> None:
        super().add(trajectory)
        if trajectory.verdict != VERDICT_OK:
            return
        entry = self.entries[-1]
        key = self._cell_key(entry["metrics"])
        incumbent = self.cells.get(key)
        if incumbent is None or entry["reward"] > incumbent["reward"]:
            self.cells[key] = entry

    def select_anchor(self, round_idx: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        elites = sorted(self.cells.values(), key=lambda x: x["reward"], reverse=True)
        chosen = elites[round_idx % len(elites)] if elites else self.entries[0]
        return chosen["id"], dict(chosen["payload"]), dict(chosen["metrics"])


class HeroRecombinerArchive(ParetoArchive):
    """HERO-style fine-grained sub-edit recombiner (tracks winning knob/file deltas)."""

    name: str = "hero"

    def __init__(self, task: TaskSpec, baseline_payload: Dict[str, Any]) -> None:
        super().__init__(task, baseline_payload)
        self.baseline_payload = dict(baseline_payload)
        self.winning_sub_edits: Dict[str, Tuple[Any, float]] = {}

    def add(self, trajectory: TrajectoryRecord) -> None:
        super().add(trajectory)
        if trajectory.verdict != VERDICT_OK or trajectory.reward <= 0.0:
            return
        payload = trajectory.candidate.get("payload") or {}
        for k, v in payload.items():
            if k in self.baseline_payload and self.baseline_payload[k] != v:
                prev = self.winning_sub_edits.get(k)
                if prev is None or trajectory.reward > prev[1]:
                    self.winning_sub_edits[k] = (v, float(trajectory.reward))

    def select_anchor(self, round_idx: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        # Every other round, synthesize a recombined anchor from independent winning sub-edits
        if round_idx > 0 and round_idx % 2 == 1 and len(self.winning_sub_edits) >= 2:
            recombined = dict(self.baseline_payload)
            for k, (v, _) in self.winning_sub_edits.items():
                recombined[k] = v
            top = self.frontier(limit=1)[0]
            return f"hero_recomb_r{round_idx}", recombined, dict(top["metrics"])
        return super().select_anchor(round_idx)


class UniformSubEditArchive(ParetoArchive):
    """D8 control: ordinary uniform sub-edit crossover across two verified parents (non-HERO)."""

    name: str = "uniform_subedit"

    def __init__(self, task: TaskSpec, baseline_payload: Dict[str, Any]) -> None:
        super().__init__(task, baseline_payload)
        self.baseline_payload = dict(baseline_payload)

    def select_anchor(self, round_idx: int) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        elites = [e for e in self.frontier(limit=6) if e.get("id") != "baseline"]
        if round_idx > 0 and round_idx % 2 == 1 and len(elites) >= 2:
            pa = elites[0]["payload"]
            pb = elites[1]["payload"]
            mixed = dict(self.baseline_payload)
            keys = sorted(set(pa.keys()) | set(pb.keys()))
            for i, k in enumerate(keys):
                src = pa if (i + round_idx) % 2 == 0 else pb
                if k in src:
                    mixed[k] = src[k]
            return f"uniform_xover_r{round_idx}", mixed, dict(elites[0]["metrics"])
        return super().select_anchor(round_idx)


def make_archive(strategy: str, task: TaskSpec, baseline_payload: Dict[str, Any]) -> ArchiveProtocol:
    if strategy == "pareto":
        return ParetoArchive(task, baseline_payload)
    if strategy == "island":
        return IslandArchive(task, baseline_payload)
    if strategy == "hero":
        return HeroRecombinerArchive(task, baseline_payload)
    if strategy == "uniform_subedit":
        return UniformSubEditArchive(task, baseline_payload)
    raise ValueError(f"Unknown archive strategy: {strategy!r}")
