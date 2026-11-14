#!/usr/bin/env python3
"""autotune MVP CLI。

用法：
  python -m autotune seeds   --from results --db autotune/runs/mvp.db
  python -m autotune propose --workload short_chat --n 24 --top 5 --seed 42
  python -m autotune run     --workload short_chat --gpu 1 --port 8010 --budget-min 90
  python -m autotune run     --workload short_chat --gpu 1 --preset short_chat_strict_safe_m78
  python -m autotune presets --workload short_chat
  python -m autotune report  --db autotune/runs/mvp.db --out autotune/runs/report.md
  python -m autotune mvp     --workload short_chat --gpu 1 --budget-min 90 --seed 42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from autotune import config
from autotune.contracts import Candidate, EvalResult, Policy, RunRecord


def _print_candidates(cands: List[Candidate], limit: int = 10) -> None:
    print(f"[info] {len(cands)} candidates")
    print(f"{'id':<6}{'src':<10}{'block':>6}{'seqs':>6}{'batch':>8}{'mem':>7}{'prefix':>8}{'offload':>8}  reason")
    for c in cands[:limit]:
        p = c.policy
        print(
            f"{c.id:<6}{c.source:<10}{p.block_size:>6}{p.max_num_seqs:>6}"
            f"{p.max_num_batched_tokens:>8}{p.gpu_memory_utilization:>7.2f}"
            f"{str(p.enable_prefix_caching):>8}{p.kv_offloading_size_gib:>8.0f}  {c.reason[:48]}"
        )


def _meta(args: argparse.Namespace, fake: bool = False) -> Dict[str, Any]:
    name = getattr(args, "workload", config.DEFAULT_WORKLOAD)
    try:
        from autotune.workloads import load_workload

        profile = load_workload(name)
        workload = {
            "name": profile.name,
            "mode": profile.mode,
            "concurrency": profile.concurrency,
            "limit": profile.limit,
            "trace": profile.trace,
            "repeat": 1,
        }
    except Exception:  # noqa: BLE001 - 未知 workload 时退回默认元数据
        workload = {**config.WORKLOAD, "name": name}
    return {
        "date": "2026-11-14",
        "seed": getattr(args, "seed", config.DEFAULT_SEED),
        "budget_min": getattr(args, "budget_min", config.DEFAULT_BUDGET_MIN),
        "fake": fake,
        "engine": config.ENGINE,
        "machine": config.MACHINE,
        "workload": workload,
        "search_space": config.SEARCH_SPACE,
    }


def cmd_seeds(args: argparse.Namespace) -> int:
    from autotune.memory import seed_database

    path = Path(args.db)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = seed_database(path, args.results_root)
    print(f"[ok] imported/updated {n} seed rows -> {path}")
    return 0


def cmd_propose(args: argparse.Namespace) -> int:
    from autotune.memory import init_db, query_runs
    from autotune.propose import build_candidates, rank_candidates, save_candidates

    db = Path(args.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    init_db(db)
    cands = build_candidates(db, args.workload, args.n, args.seed)
    rows = query_runs(db, args.workload, k=64)
    top = rank_candidates(cands, rows, args.top)
    save_candidates(cands, args.out)
    _print_candidates(top)
    print(f"[ok] all candidates -> {args.out}")
    return 0


def _load_candidates(args: argparse.Namespace, db: Path) -> List[Candidate]:
    from autotune.memory import query_runs
    from autotune.propose import build_candidates, load_candidates, rank_candidates

    if args.candidates and Path(args.candidates).exists():
        cands = load_candidates(args.candidates)
        print(f"[info] loaded {len(cands)} candidates from {args.candidates}")
    else:
        cands = build_candidates(db, args.workload, args.n, args.seed)
        print(f"[info] built {len(cands)} candidates (seed={args.seed})")
    rows = query_runs(db, args.workload, k=64)
    cands = rank_candidates(cands, rows, args.top)
    extra_names = list(getattr(args, "preset", []) or [])
    if extra_names:
        from autotune import presets as presets_mod

        extra = presets_mod.as_candidates(args.workload, extra_names)
        seen = {c.policy.canonical() for c in cands}
        added = [c for c in extra if c.policy.canonical() not in seen]
        if added:
            print(f"[info] appended {len(added)} preset candidate(s): "
                  + ", ".join(c.id for c in added))
            cands = added + cands
    return cands


def _baseline_policies(workload: str) -> List[str]:
    """返回“baseline”口径的 canonical 列表（默认策略 + 该 workload 的 baseline anchor）。

    报告里的 Δ 必须跟同批 baseline 比；agent_tool / long_context 的 baseline anchor
    不是全局默认策略（block/seqs/max_model_len 不同），只按默认策略判断会全部变成 n/a。
    """
    from autotune.space import anchors

    out = {Policy().canonical()}
    try:
        out.add(anchors(workload)[0].canonical())
    except Exception:  # noqa: BLE001 - 未知 workload 时只认默认策略
        pass
    return sorted(out)


def _workload_meta(workload: str) -> Dict[str, Any]:
    """取该 workload 的真实 profile 元数据（写进 RunRecord）。

    以前统一写 ``config.WORKLOAD``（short_chat），导致 agent_tool / long_context 的记录
    在库里也标成 short_chat，报告无法识别它们的 baseline anchor。
    """
    try:
        from autotune.workloads import load_workload

        profile = load_workload(workload)
        return {
            "name": profile.name,
            "mode": profile.mode,
            "concurrency": profile.concurrency,
            "trace": profile.trace,
            "limit": profile.limit,
            "repeat": 1,
        }
    except Exception:  # noqa: BLE001 - 未知 workload 退回默认元数据但保留名字
        return {**config.WORKLOAD, "name": workload}


def _persist(
    db: Path,
    cands: List[Candidate],
    results: List[EvalResult],
    workload: str = config.DEFAULT_WORKLOAD,
) -> List[RunRecord]:
    """把本轮结果写入 SQLite，并返回本轮 RunRecord（报告只渲染这一批）。"""
    from autotune.memory import insert_run, make_record

    by_id = {c.id: c for c in cands}
    baseline_policies = set(_baseline_policies(workload))
    workload_meta = _workload_meta(workload)
    records: List[RunRecord] = []
    for r in results:
        c = by_id.get(r.candidate_id)
        if c is None:
            continue
        artifacts = dict(r.artifacts or {})
        artifacts.setdefault("candidate_id", c.id)
        artifacts.setdefault("source", c.source)
        if c.policy.canonical() in baseline_policies or c.source == "baseline":
            artifacts["baseline"] = True
        r.artifacts = artifacts
        record = make_record(c, r, workload_meta, config.MACHINE)
        insert_run(db, record)
        records.append(record)
    return records


def cmd_run(args: argparse.Namespace) -> int:
    from autotune.evaluate import run_candidates
    from autotune.memory import init_db
    from autotune.report import render_report

    db = Path(args.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    init_db(db)
    cands = _load_candidates(args, db)
    results = run_candidates(
        db,
        cands,
        workload=args.workload,
        gpu=args.gpu,
        port=args.port,
        budget_min=args.budget_min,
        trace=args.trace or None,
        limit=args.limit or None,
        concurrency=args.concurrency or None,
        fake=args.fake,
        model=args.model,
        vllm_bin=args.vllm_bin,
        root=args.root,
        sanity=not args.no_sanity,
    )
    records = _persist(db, cands, results, workload=args.workload)
    print(f"[ok] persisted {len(records)} run records -> {db}")

    out = Path(args.report_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    render_report(records, str(out), _meta(args, fake=args.fake))
    print(f"[ok] report -> {out}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    from autotune.report import load_records_from_db, render_report

    db = Path(args.db)
    records = load_records_from_db(db, prefix=args.prefix)
    fake = any(isinstance(r.artifacts, dict) and r.artifacts.get("fake") for r in records)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    render_report(records, str(out), _meta(args, fake=fake))
    print(f"[ok] {len(records)} records -> {out}")
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    """列出已验证的 preset（可按 workload 过滤）。"""
    from autotune import presets as presets_mod

    names = (
        [p.name for p in presets_mod.recommended(args.workload)]
        if args.workload
        else sorted(presets_mod.PRESETS)
    )
    if not names:
        print(f"[info] {args.workload!r} 没有已验证的 preset")
        return 0
    rows = [presets_mod.get(n) for n in names]
    if args.json:
        print(json.dumps([p.to_dict() for p in rows], ensure_ascii=False, indent=2))
        return 0
    for p in rows:
        print(presets_mod.describe(p))
        print(f"  policy: block={p.policy.block_size} seqs={p.policy.max_num_seqs} "
              f"batch={p.policy.max_num_batched_tokens} mem={p.policy.gpu_memory_utilization:.2f} "
              f"prefix={p.policy.enable_prefix_caching} max_len={p.policy.max_model_len}")
        print(f"  note: {p.note}")
    return 0


def cmd_mvp(args: argparse.Namespace) -> int:
    from autotune.evaluate import run_candidates
    from autotune.memory import init_db, query_runs
    from autotune.propose import build_candidates, rank_candidates, save_candidates
    from autotune.report import render_report

    db = Path(args.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    init_db(db)
    print("[1/4] propose")
    cands = build_candidates(db, args.workload, args.n, args.seed)
    rows = query_runs(db, args.workload, k=64)
    top = rank_candidates(cands, rows, args.top)
    save_candidates(cands, args.candidates_out)
    _print_candidates(top)

    print("[2/4] run")
    results = run_candidates(
        db,
        top,
        workload=args.workload,
        gpu=args.gpu,
        port=args.port,
        budget_min=args.budget_min,
        trace=args.trace or None,
        limit=args.limit or None,
        concurrency=args.concurrency or None,
        fake=args.fake,
        model=args.model,
        vllm_bin=args.vllm_bin,
        root=args.root,
        sanity=not args.no_sanity,
    )
    records = _persist(db, top, results, workload=args.workload)
    print(f"[ok] persisted {len(records)} run records")

    print("[3/4] report")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    render_report(records, str(out), _meta(args, fake=args.fake))
    print(f"[4/4] done -> {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autotune", description="LLM 部署中间层自主搜索 MVP")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--db", default=str(config.DEFAULT_DB))
        sp.add_argument("--workload", default=config.DEFAULT_WORKLOAD)
        sp.add_argument("--seed", type=int, default=config.DEFAULT_SEED)
        sp.add_argument("--top", type=int, default=config.DEFAULT_TOP_K)
        sp.add_argument("--trace", default="", help="空 = 用 workload profile 的 trace")
        sp.add_argument("--limit", type=int, default=0, help="0 = 用 workload profile 的 limit")
        sp.add_argument("--concurrency", type=int, default=0, help="0 = 用 workload profile 的并发")
        sp.add_argument("--budget-min", type=int, default=config.DEFAULT_BUDGET_MIN)
        sp.add_argument("--gpu", type=int, default=config.DEFAULT_GPU)
        sp.add_argument("--port", type=int, default=config.DEFAULT_PORT)
        sp.add_argument("--model", default=config.MODEL_NAME)
        sp.add_argument("--vllm-bin", default="")
        sp.add_argument("--root", default="")
        sp.add_argument("--fake", action="store_true", help="用 fake evaluator，不碰 GPU")
        sp.add_argument("--no-sanity", action="store_true",
                        help="跳过 4 条 sanity 无损检查（首轮真机建议先关，避免批组成误报）")

    sp = sub.add_parser("seeds", help="导入历史实验到 SQLite")
    sp.add_argument("--from", dest="results_root", default="results")
    sp.add_argument("--db", default=str(config.DEFAULT_DB))
    sp.set_defaults(func=cmd_seeds)

    sp = sub.add_parser("propose", help="生成候选并排序")
    add_common(sp)
    sp.add_argument("--n", type=int, default=config.DEFAULT_N)
    sp.add_argument("--out", default=str(config.DEFAULT_CANDIDATES))
    sp.set_defaults(func=cmd_propose)

    sp = sub.add_parser("run", help="真跑 top-k（或 fake）")
    add_common(sp)
    sp.add_argument("--n", type=int, default=config.DEFAULT_N)
    sp.add_argument("--candidates", default="")
    sp.add_argument("--preset", action="append", default=[],
                    help="追加已验证 preset（可多次；名字见 `autotune presets`）")
    sp.add_argument("--report-out", default=str(config.RUNS_DIR / "report.md"))
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("presets", help="列出已验证的推荐配置")
    sp.add_argument("--workload", default="", help="空 = 全部 workload")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_presets)

    sp = sub.add_parser("report", help="从 SQLite 生成报告")
    add_common(sp)
    sp.add_argument("--out", default=str(config.RUNS_DIR / "report.md"))
    sp.add_argument("--prefix", default="")
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("mvp", help="一条命令跑完 propose → run → report")
    add_common(sp)
    sp.add_argument("--n", type=int, default=config.DEFAULT_N)
    sp.add_argument("--candidates-out", default=str(config.DEFAULT_CANDIDATES))
    sp.add_argument("--out", default=str(config.RUNS_DIR / "report.md"))
    sp.set_defaults(func=cmd_mvp)

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("[abort] interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
