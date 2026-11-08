#!/usr/bin/env python3
"""把 τ-bench 的真实任务/动作序列转成统一 agent_tool trace。

数据来源（本地 clone）：https://github.com/sierra-research/tau-bench
  tau_bench/envs/retail/{data/*.json,tasks_test.py}
  tau_bench/envs/airline/{data/*.json,tasks_test.py}

做法：
- 真实任务 instruction + 真实标注动作序列（gold actions）；
- 动作在本地 JSON 数据库上执行，得到**真实工具观测**（read-only 工具）；
- assistant 的工具调用文本来自 gold 动作（不是模型生成），前缀严格扩展；
- 每条轨迹 3 轮，轮间工具等待 2/4/8s。

用法：
  python3 bench/data/build_tau_bench_traces.py --tau-root /tmp/tau-bench-main \
      --out data/agent_tool_tau_20x3.jsonl --per-domain 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench.records.schema import Arrival, InputSegment, RequestRecord, dump_jsonl  # noqa: E402

TASK_VARS = ("TASKS_TEST", "TASKS", "TASKS_DEV")


def load_tasks(path: Path):
    src = path.read_text(encoding="utf-8")
    stub = (
        "class Action:\n"
        "    def __init__(self, name, kwargs):\n"
        "        self.name = name\n"
        "        self.kwargs = kwargs\n\n"
        "class Task:\n"
        "    def __init__(self, user_id, actions, instruction, outputs=None, **kw):\n"
        "        self.user_id = user_id\n"
        "        self.actions = actions\n"
        "        self.instruction = instruction\n"
    )
    src = src.replace("from tau_bench.types import Task, Action", "")
    src = src.replace("from tau_bench.types import Action, Task", "")
    ns: Dict[str, Any] = {}
    exec(stub + src, ns)  # noqa: S102 - 只读本地受信数据
    for var in TASK_VARS:
        if var in ns:
            return ns[var]
    raise RuntimeError(f"{path} 中找不到任务列表")


class RetailDB:
    def __init__(self, root: Path):
        d = root / "tau_bench/envs/retail/data"
        self.orders = json.loads((d / "orders.json").read_text(encoding="utf-8"))
        self.users = json.loads((d / "users.json").read_text(encoding="utf-8"))
        self.products = json.loads((d / "products.json").read_text(encoding="utf-8"))

    def call(self, name: str, kw: Dict[str, Any]) -> str:
        try:
            if name == "find_user_id_by_name_zip":
                for uid, u in self.users.items():
                    if (u["name"]["first_name"] == kw["first_name"]
                            and u["name"]["last_name"] == kw["last_name"]
                            and u["address"]["zip"] == kw["zip"]):
                        return uid
                return "Error: user not found"
            if name == "get_user_details":
                return json.dumps(self.users.get(kw["user_id"], "Error: user not found"))
            if name == "get_order_details":
                return json.dumps(self.orders.get(kw["order_id"], "Error: order not found"))
            if name == "get_product_details":
                return json.dumps(self.products.get(kw["product_id"], "Error: product not found"))
            if name == "list_all_product_types":
                return json.dumps(sorted({p["name"] for p in self.products.values()}))
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
        return f"Observation: {name} executed (write/unknown tool, replay marked)"


class AirlineDB:
    def __init__(self, root: Path):
        d = root / "tau_bench/envs/airline/data"
        self.users = json.loads((d / "users.json").read_text(encoding="utf-8"))
        self.reservations = json.loads((d / "reservations.json").read_text(encoding="utf-8"))
        self.flights = json.loads((d / "flights.json").read_text(encoding="utf-8"))

    def call(self, name: str, kw: Dict[str, Any]) -> str:
        try:
            if name == "get_user_details":
                return json.dumps(self.users.get(kw["user_id"], "Error: user not found"))
            if name == "get_reservation_details":
                return json.dumps(self.reservations.get(kw["reservation_id"], "Error: reservation not found"))
            if name == "get_flight_details":
                return json.dumps(self.flights.get(kw["flight_number"], "Error: flight not found"))
            if name == "list_all_airports":
                return json.dumps(sorted({f["origin"] for f in self.flights.values()}))
            if name == "search_direct_flight":
                out = [f for f in self.flights.values()
                       if f["origin"] == kw.get("origin") and f["destination"] == kw.get("destination")]
                return json.dumps(out[:3])
        except Exception as e:  # noqa: BLE001
            return f"Error: {e}"
        return f"Observation: {name} executed (write/unknown tool, replay marked)"


RETAIL_SYSTEM = """You are a customer-service agent for an online retail store.
Domain rules:
- Authenticate the user before any write action.
- Only exchange delivered order items; pending orders can be modified or cancelled.
- Prices are in USD; totals must be recalculated.
- Use tools to look up users, orders, products; never invent data.
- When done, reply with a concise summary; do not call more tools.

Available tools (JSON schema):
[{"name":"find_user_id_by_name_zip","required":["first_name","last_name","zip"]},
 {"name":"get_user_details","required":["user_id"]},
 {"name":"get_order_details","required":["order_id"]},
 {"name":"get_product_details","required":["product_id"]},
 {"name":"list_all_product_types","required":[]},
 {"name":"exchange_delivered_order_items","required":["order_id","item_ids","new_item_ids","payment_method_id"]},
 {"name":"modify_pending_order_items","required":["order_id","item_ids","new_item_ids","payment_method_id"]},
 {"name":"cancel_pending_order","required":["order_id","reason"]}]
"""

AIRLINE_SYSTEM = """You are a customer-service agent for an airline.
Domain rules:
- Authenticate the user before any write action.
- Basic economy: flights can be cancelled within 24h; changes not allowed after 24h.
- Baggage: one free carry-on; checked bags cost $35 per bag.
- Always confirm the reservation details with the user before booking/cancelling.
- Use tools to look up users, reservations, flights; never invent data.

Available tools (JSON schema):
[{"name":"get_user_details","required":["user_id"]},
 {"name":"get_reservation_details","required":["reservation_id"]},
 {"name":"get_flight_details","required":["flight_number"]},
 {"name":"search_direct_flight","required":["origin","destination","date"]},
 {"name":"list_all_airports","required":[]},
 {"name":"cancel_reservation","required":["reservation_id"]},
 {"name":"book_reservation","required":["user_id","origin","destination","flight_type","cabin","flights","passengers","payment_methods","total_baggages","nonfree_baggages","insurance"]}]
"""


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def tool_call_text(action) -> str:
    return json.dumps({"tool": action.name, "arguments": action.kwargs}, ensure_ascii=False)


def build_domain(domain: str, tau_root: Path, tasks, per_domain: int, start_index: int) -> List[RequestRecord]:
    db = RetailDB(tau_root) if domain == "retail" else AirlineDB(tau_root)
    system = RETAIL_SYSTEM if domain == "retail" else AIRLINE_SYSTEM
    # 官方 policy（wiki.md）属于真实 system prompt 的一部分
    wiki_path = tau_root / f"tau_bench/envs/{domain}/wiki.md"
    if wiki_path.exists():
        system = wiki_path.read_text(encoding="utf-8").strip() + "\n\n" + system
    recs: List[RequestRecord] = []
    picked = tasks[:per_domain]
    for idx, task in enumerate(picked):
        sid = f"{domain}{start_index + idx:02d}"
        instruction = task.instruction.strip()
        prompt1 = f"{system}\n\nUser: {instruction}\nAssistant:"
        # 用前两个动作做两轮工具调用（真实观测）
        calls = list(task.actions)[:2]
        obs = []
        for a in calls:
            obs.append(db.call(a.name, a.kwargs))
        segs: List[InputSegment] = []

        def make_turn(turn: int, prompt: str, parent: str | None, wait_ms: int) -> RequestRecord:
            r = RequestRecord(
                request_id=f"{sid}/t{turn}",
                source={"数据集": f"tau-bench/{domain}", "版本": "tasks_test@2026-11",
                        "原始ID": f"{domain}-{idx}", "划分": "dev", "负载类型": "agent_tool"},
                inputs=[InputSegment("text", "prompt", prompt, est_tokens(prompt))],
                arrival=Arrival(ms=0, session=sid, turn=turn, parent=parent),
                output_limit={"最大新token": 128, "停止串": [], "温度": 0, "贪心": True, "截止毫秒": 60000},
                dependency={"前置": [parent] if parent else [], "工具等待毫秒": wait_ms},
                cache_hint={"前缀token数": 0 if turn == 1 else est_tokens(prompt1) if turn == 2 else
                            est_tokens(prompt2), "复用": "exact"},
            )
            r.validate()
            return r

        wait = [0, 2000, 4000][ (start_index + idx) % 3 ]
        prompt2 = prompt1
        if calls:
            prompt2 = (prompt1 + "\n" + tool_call_text(calls[0]) + "\nObservation: " + obs[0][:1500]
                       + "\nUser: Continue with the next step.\nAssistant:")
        prompt3 = prompt2
        if len(calls) > 1:
            prompt3 = (prompt2 + "\n" + tool_call_text(calls[1]) + "\nObservation: " + obs[1][:1500]
                       + "\nUser: Finish the task and summarize.\nAssistant:")
        r1 = make_turn(1, prompt1, None, 0)
        r2 = make_turn(2, prompt2, r1.request_id, wait if wait else 2000)
        r3 = make_turn(3, prompt3, r2.request_id, wait if wait else 4000)
        recs.extend([r1, r2, r3])
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-domain", type=int, default=10)
    args = ap.parse_args()
    root = Path(args.tau_root)

    retail_tasks = load_tasks(root / "tau_bench/envs/retail/tasks_test.py")
    airline_tasks = load_tasks(root / "tau_bench/envs/airline/tasks_test.py")
    print(f"retail tasks={len(retail_tasks)} airline tasks={len(airline_tasks)}")

    records = []
    records += build_domain("retail", root, retail_tasks, args.per_domain, 0)
    records += build_domain("airline", root, airline_tasks, args.per_domain, args.per_domain)

    # 严格前缀扩展自检
    by_session: Dict[str, List[RequestRecord]] = {}
    for r in records:
        by_session.setdefault(r.arrival.session, []).append(r)
    bad = 0
    for sid, turns in by_session.items():
        turns.sort(key=lambda r: r.arrival.turn)
        for a, b in zip(turns, turns[1:]):
            if not b.prompt.startswith(a.prompt):
                bad += 1
                print(f"[FAIL] 前缀不连续 {a.request_id} -> {b.request_id}")
    print(f"sessions={len(by_session)} records={len(records)} 前缀断裂={bad}")

    dump_jsonl(args.out, records)
    from bench.records.schema import load_jsonl
    back = load_jsonl(args.out)
    for r in back:
        r.validate()
    toks = sorted(r.prompt_tokens for r in back)
    print(f"wrote {args.out}: {len(back)} 条, token p50={toks[len(toks)//2]}, max={toks[-1]}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())