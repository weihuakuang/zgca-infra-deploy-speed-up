"""Unified CLI for EvoInfra (`python3 -m evoinfra ...`)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from evoinfra.config import (
    ABLATION_PRESETS,
    EvoInfraConfig,
    apply_ablation_preset,
    default_hardware_for_profile,
    default_server_54153,
    default_task_for_workload,
)
from evoinfra.contracts import ARTIFACT_PARAM_S1, ARTIFACT_PATCH_S2
from evoinfra.demo.run_demo import run_minimal_demo
from evoinfra.evolution import export_dpo_jsonl, export_grpo_jsonl, export_sft_jsonl
from evoinfra.memory import ExperimentStore
from evoinfra.runner import EvoInfraRunner
from evoinfra.stages import ALL_STAGES, STAGE_SPECS, evaluate_stage_readiness
from evoinfra.vianet.acceptance import DEFAULT_LADDER_RUNGS, VianetAcceptanceSpec
from evoinfra.vianet.runner import run_vianet_benchmark
from evoinfra.viz import render_comparison_dashboard, render_run_dashboard_from_dir


def _build_config_from_args(args: argparse.Namespace) -> EvoInfraConfig:
    if getattr(args, "config", ""):
        cfg = EvoInfraConfig.from_json_file(args.config)
        if getattr(args, "run_name", None) and args.run_name != "evoinfra_demo":
            cfg.run_name = args.run_name
        if getattr(args, "out", None) and args.out != "evoinfra/runs/demo":
            cfg.output_dir = args.out
    else:
        hw_profile = getattr(args, "hardware_profile", None)
        if not hw_profile and getattr(args, "workload", "").startswith("vianet_1m"):
            hw_profile = "vianet_8xh20"
        cfg = EvoInfraConfig(
            run_name=args.run_name,
            stage=getattr(args, "stage", None) or "training_free",
            output_dir=args.out,
            task=default_task_for_workload(args.workload, artifact_kind=args.artifact_kind),
            hardware=default_hardware_for_profile(hw_profile or "default"),
            server=default_server_54153() if hw_profile == "server_54153" else EvoInfraConfig().server,
        )
    if getattr(args, "stage", None):
        cfg.stage = args.stage
    if getattr(args, "hardware_profile", None) == "server_54153" and not cfg.server.ssh_host:
        cfg.server = default_server_54153()
    if getattr(args, "small_backend", None):
        cfg.small_model.backend = args.small_backend
    if getattr(args, "small_model", None):
        cfg.small_model.model = args.small_model
    if getattr(args, "small_url", None):
        cfg.small_model.base_url = args.small_url
    if getattr(args, "generation", None) is not None:
        cfg.small_model.generation = args.generation
    if getattr(args, "large_backend", None):
        cfg.large_executor.backend = args.large_backend
    if getattr(args, "large_model", None):
        cfg.large_executor.model = args.large_model
    if getattr(args, "verifier", None):
        cfg.verifier.backend = args.verifier
    if getattr(args, "archive", None):
        cfg.loop.archive_strategy = args.archive
    if getattr(args, "rounds", None) is not None:
        cfg.loop.rounds = args.rounds
    if getattr(args, "candidates", None) is not None:
        cfg.loop.candidates_per_round = args.candidates
    if getattr(args, "ablation", None):
        cfg = apply_ablation_preset(cfg, args.ablation)
    return cfg


def cmd_run(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)
    summary = EvoInfraRunner(cfg).run()
    print(json.dumps(
        {
            "run_name": summary["run_name"],
            "stop_reason": summary["stop_reason"],
            "best_reward": summary["best_reward"],
            "stats": summary["stats"],
            "costs": summary["costs"]["totals"],
            "report": str(Path(cfg.output_dir) / "report.md"),
            "dashboard": summary.get("dashboard", str(Path(cfg.output_dir) / "dashboard.html")),
            "db_path": summary["db_path"],
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


def cmd_ablate(args: argparse.Namespace) -> int:
    base_cfg = _build_config_from_args(args)
    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    results = []
    for arm in arms:
        arm_cfg = apply_ablation_preset(base_cfg, arm)
        arm_cfg.run_name = f"{base_cfg.run_name}_{arm}"
        arm_cfg.output_dir = str(Path(base_cfg.output_dir) / arm)
        arm_cfg.db_path = ""
        summary = EvoInfraRunner(arm_cfg).run()
        results.append(
            {
                "arm": arm,
                "best_reward": summary["best_reward"],
                "verified": summary["stats"]["verified_candidates"],
                "strict_ok": summary["stats"]["strict_ok"],
                "revisions": summary["stats"]["critique_revisions"],
                "rejects": summary["stats"]["critique_rejects"],
                "gpu_seconds": summary["costs"]["totals"]["gpu_seconds"],
                "usd": summary["costs"]["totals"]["usd_estimate"],
            }
        )
    out_file = Path(base_cfg.output_dir) / "ablation_summary.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    run_pairs = [(arm, Path(base_cfg.output_dir) / arm) for arm in arms]
    dash_path = render_comparison_dashboard(
        run_pairs,
        out_path=Path(base_cfg.output_dir) / "ablation_dashboard.html",
        title=f"EvoInfra Ablation · {base_cfg.run_name}",
    )
    print(json.dumps({"results": results, "dashboard": str(dash_path)}, indent=2, ensure_ascii=False))
    return 0


def cmd_export_data(args: argparse.Namespace) -> int:
    store = ExperimentStore(args.db)
    out_dir = Path(args.out_dir)
    n_sft = export_sft_jsonl(store, out_dir / "sft.jsonl", min_reward=args.min_reward, workload=args.workload)
    n_dpo = export_dpo_jsonl(store, out_dir / "dpo.jsonl", min_margin=args.min_margin, workload=args.workload)
    n_grpo = export_grpo_jsonl(store, out_dir / "grpo.jsonl", workload=args.workload)
    print(json.dumps(
        {
            "db": args.db,
            "out_dir": str(out_dir),
            "sft_rows": n_sft,
            "dpo_pairs": n_dpo,
            "grpo_rows": n_grpo,
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    store = ExperimentStore(args.db)
    trajs = store.list_trajectories(workload=args.workload, limit=500)
    lessons = store.list_lessons(limit=20)
    top = sorted(trajs, key=lambda t: t.reward, reverse=True)[:5]
    print(json.dumps(
        {
            "db": args.db,
            "total_trajectories": len(trajs),
            "costs": store.cost_summary(),
            "hard_guardrails": store.hard_guardrails(),
            "top_trajectories": [
                {
                    "id": t.trajectory_id,
                    "verdict": t.verdict,
                    "reward": t.reward,
                    "delta": (t.verify_result or {}).get("delta_vs_baseline", {}),
                }
                for t in top
            ],
            "lessons_count": len(lessons),
        },
        indent=2,
        ensure_ascii=False,
    ))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    res = run_minimal_demo(
        out_dir=Path(args.out),
        include_vianet=not args.no_vianet,
        live=args.live,
        small_url=args.small_url,
        small_model=args.small_model,
        large_backend=args.large_backend,
        large_model=args.large_model,
        rounds=args.rounds,
        candidates_per_round=args.candidates,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


def cmd_visualize(args: argparse.Namespace) -> int:
    if args.runs:
        pairs = []
        for spec in args.runs:
            if "=" in spec:
                lbl, p = spec.split("=", 1)
            else:
                p = spec
                lbl = Path(spec).name
            pairs.append((lbl.strip(), Path(p.strip())))
        out = Path(args.out) if args.out else Path("evoinfra/runs/comparison_dashboard.html")
        dash = render_comparison_dashboard(pairs, out_path=out, title=args.title)
        print(json.dumps({"dashboard": str(dash), "runs": len(pairs)}, indent=2, ensure_ascii=False))
        return 0
    if args.run_dir:
        dash = render_run_dashboard_from_dir(args.run_dir, out_path=args.out or None)
        print(json.dumps({"dashboard": str(dash)}, indent=2, ensure_ascii=False))
        return 0
    raise SystemExit("Provide either --run-dir <dir> or --runs [label=]dir ...")


def cmd_stage_status(args: argparse.Namespace) -> int:
    if args.db:
        store = ExperimentStore(args.db)
        out = evaluate_stage_readiness(store, current_stage=args.stage, workload=args.workload)
    else:
        out = {
            "stages": [STAGE_SPECS[s].to_dict() for s in ALL_STAGES],
            "server_54153": default_server_54153().to_dict() if hasattr(default_server_54153(), "to_dict") else default_server_54153().__dict__,
        }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_vianet_bench(args: argparse.Namespace) -> int:
    rungs = [int(x.strip()) for x in args.rungs.split(",") if x.strip()] or list(DEFAULT_LADDER_RUNGS)
    hw = default_hardware_for_profile(args.hardware_profile)
    spec = VianetAcceptanceSpec(
        model_name=args.model,
        gpu_model=hw.gpu_model,
        gpu_count=hw.gpu_count,
        target_input_tokens=max(rungs),
        scenario=args.scenario,
        rounds=args.rounds,
        ttft_sla_ms=args.sla_ms,
        sla_mode=args.sla_mode,
    )
    summary = run_vianet_benchmark(
        mode=args.mode,
        spec=spec,
        rungs=rungs,
        docs_per_rung=args.docs_per_rung,
        out_dir=Path(args.out),
        base_url=args.base_url,
        reset_cache_url=args.reset_cache_url,
        api_key=args.api_key,
        hardware_profile=args.hardware_profile,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evoinfra", description="EvoInfra: Small-Model Infra-LoRA x Large Coding Agent Framework")
    sub = p.add_subparsers(dest="command", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--config", default="", help="Optional JSON config file")
        sp.add_argument("--run-name", default="evoinfra_demo")
        sp.add_argument("--stage", default=None, choices=list(ALL_STAGES))
        sp.add_argument("--out", default="evoinfra/runs/demo")
        sp.add_argument(
            "--workload",
            default="agent_tool",
            choices=["agent_tool", "short_chat", "long_context", "vianet_1m", "vianet_1m_followup"],
        )
        sp.add_argument("--hardware-profile", default=None, choices=["default", "server_54153", "vianet_8xh20", "vianet_8xh100"])
        sp.add_argument("--artifact-kind", default=ARTIFACT_PARAM_S1, choices=[ARTIFACT_PARAM_S1, ARTIFACT_PATCH_S2])
        sp.add_argument("--small-backend", choices=["slm_http", "heuristic", "null", "fake"])
        sp.add_argument("--small-model", default=None)
        sp.add_argument("--small-url", default=None)
        sp.add_argument("--generation", type=int, default=None)
        sp.add_argument("--large-backend", choices=["codex", "agy", "noop", "fake"])
        sp.add_argument("--large-model", default=None)
        sp.add_argument("--verifier", choices=["fake", "autotune_bridge", "worktree_s2", "remote_ssh"])
        sp.add_argument("--archive", choices=["pareto", "island", "hero"])
        sp.add_argument("--rounds", type=int, default=None)
        sp.add_argument("--candidates", type=int, default=None)

    sp_run = sub.add_parser("run", help="Run an EvoInfra co-evolution loop")
    _add_common(sp_run)
    sp_run.add_argument("--ablation", choices=list(ABLATION_PRESETS), default=None)
    sp_run.set_defaults(func=cmd_run)

    sp_ab = sub.add_parser("ablate", help="Run multiple ablation arms side-by-side")
    _add_common(sp_ab)
    sp_ab.add_argument("--arms", default="full,large_only,small_only,no_critique")
    sp_ab.set_defaults(func=cmd_ablate)

    sp_exp = sub.add_parser("export-data", help="Export SFT / DPO / GRPO JSONL from Experiment Memory")
    sp_exp.add_argument("--db", required=True)
    sp_exp.add_argument("--out-dir", required=True)
    sp_exp.add_argument("--workload", default="")
    sp_exp.add_argument("--min-reward", type=float, default=0.02)
    sp_exp.add_argument("--min-margin", type=float, default=0.05)
    sp_exp.set_defaults(func=cmd_export_data)

    sp_ins = sub.add_parser("inspect", help="Inspect trajectories, guardrails, and costs in a memory DB")
    sp_ins.add_argument("--db", required=True)
    sp_ins.add_argument("--workload", default="")
    sp_ins.set_defaults(func=cmd_inspect)

    sp_st = sub.add_parser("stage-status", help="Show 3-stage roadmap (training_free/sft/rl) or evaluate DB promotion gate")
    sp_st.add_argument("--stage", choices=list(ALL_STAGES), default="training_free")
    sp_st.add_argument("--db", default="")
    sp_st.add_argument("--workload", default="")
    sp_st.set_defaults(func=cmd_stage_status)

    sp_viz = sub.add_parser("visualize", help="Generate offline HTML + SVG dashboard for a run or multi-run comparison")
    sp_viz.add_argument("--run-dir", default="", help="Single EvoInfra run directory (with summary.json + memory.db)")
    sp_viz.add_argument("--runs", nargs="+", default=[], help="Multiple runs to compare, e.g. 'Case1_Codex=dir1' 'Case2_S2=dir2'")
    sp_viz.add_argument("--out", default="", help="Output HTML file path")
    sp_viz.add_argument("--title", default="EvoInfra Multi-Run Comparison")
    sp_viz.set_defaults(func=cmd_visualize)

    sp_vn = sub.add_parser("vianet-bench", help="Run Vianet 8-GPU 1M-context ladder or dual-scenario acceptance suite")
    sp_vn.add_argument("--mode", choices=["ladder", "dual"], default="ladder")
    sp_vn.add_argument("--scenario", choices=["first_read", "follow_up"], default="first_read")
    sp_vn.add_argument("--base-url", default="")
    sp_vn.add_argument("--reset-cache-url", default="")
    sp_vn.add_argument("--api-key", default="")
    sp_vn.add_argument("--model", default="GLM-5.3-Flash")
    sp_vn.add_argument("--hardware-profile", choices=["vianet_8xh20", "vianet_8xh100"], default="vianet_8xh20")
    sp_vn.add_argument("--rungs", default="32768,131072,524288,1000000")
    sp_vn.add_argument("--docs-per-rung", type=int, default=3)
    sp_vn.add_argument("--rounds", type=int, default=1)
    sp_vn.add_argument("--sla-ms", type=float, default=5000.0)
    sp_vn.add_argument("--sla-mode", choices=["p95", "per_request"], default="p95")
    sp_vn.add_argument("--out", default="evoinfra/runs/vianet_1m")
    sp_vn.add_argument("--dry-run", action="store_true")
    sp_vn.set_defaults(func=cmd_vianet_bench)

    sp_demo = sub.add_parser("demo", help="Run the self-contained minimal S2 + Export + Vianet 1M end-to-end demo")
    sp_demo.add_argument("--out", default="evoinfra/runs/minimal_demo")
    sp_demo.add_argument("--no-vianet", action="store_true", help="Skip companion Vianet 1M dry-run report")
    sp_demo.add_argument("--live", action="store_true", help="Use live SLM HTTP endpoint + local Codex/AGY CLI")
    sp_demo.add_argument("--small-url", default="http://127.0.0.1:18000/v1")
    sp_demo.add_argument("--small-model", default="Qwen/Qwen3-4B")
    sp_demo.add_argument("--large-backend", choices=["codex", "agy"], default="codex")
    sp_demo.add_argument("--large-model", default="auto")
    sp_demo.add_argument("--rounds", type=int, default=2)
    sp_demo.add_argument("--candidates", type=int, default=2)
    sp_demo.set_defaults(func=cmd_demo)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
