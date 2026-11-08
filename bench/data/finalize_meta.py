"""补齐 DATA_META：产物文件 SHA256/字节数、原始数据哈希与下载时间、到达序列统计。

build_*.py 负责“生成 + 到达模型参数”，本脚本负责把**产物自身的指纹**和**到达统计**
写回 DATA_META.json（重跑构建后跑一次即可，不需要重新生成数据）。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

from bench.data import common
from bench.records.schema import load_jsonl


def file_info(path: str) -> Dict[str, Any]:
    p = Path(path)
    st = p.stat()
    return {
        "文件名": p.name,
        "路径": str(p),
        "字节数": st.st_size,
        "SHA256": common.sha256_file(path),
        "mtime": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime(st.st_mtime)),
    }


def patch(meta_path: str, load_key: str, data_path: str) -> None:
    meta: Dict[str, Any] = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    recs = load_jsonl(data_path)
    arrivals = [r.arrival.ms for r in recs]
    stats = common.arrival_stats(arrivals)
    entry = meta.setdefault(load_key, {})
    am = entry.setdefault("到达模型", {})
    am.pop("平均间隔毫秒", None)
    am["统计"] = stats
    entry["产物"] = file_info(data_path)
    Path(meta_path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[{load_key}] {len(recs)} 条, 到达间隔 p50={stats['间隔p50毫秒']}ms "
          f"p95={stats['间隔p95毫秒']}ms CV={stats['间隔变异系数CV']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", required=True)
    ap.add_argument("--short-chat", default="")
    ap.add_argument("--agent-tool", default="")
    ap.add_argument("--raw", nargs="*", default=[], help="原始数据文件路径，写 SHA256/字节数/下载时间")
    a = ap.parse_args()

    if a.short_chat:
        patch(a.meta, "short_chat", a.short_chat)
    if a.agent_tool:
        patch(a.meta, "agent_tool", a.agent_tool)

    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    if a.raw:
        meta["原始数据"] = {
            Path(p).name: {
                **file_info(p),
                "说明": "服务器 raw_download 目录下的原始文件；下载时间取文件 mtime",
            }
            for p in a.raw
            if Path(p).exists()
        }
    meta["schema"] = {
        "文件": "bench/records/schema.py",
        "SHA256": common.sha256_file(str(common.REPO_ROOT / "bench/records/schema.py")),
        "校验": "每条记录都过 RequestRecord.from_json + validate()；见 bench/data/verify_data.py",
    }
    meta["复现"] = {
        "构建脚本": ["bench/data/build_short_chat.py", "bench/data/build_agent_tool.py",
                 "bench/data/finalize_meta.py", "bench/data/verify_data.py"],
        "命令": "见 bench/data/README.md",
        "随机种子": 20261101,
        "环境": "vLLM 0.30.0 / transformers 5.10.4 / tokenizers 0.22.2 / Qwen3-8B-ms tokenizer",
    }
    Path(a.meta).write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[meta] 写回 {a.meta}")


if __name__ == "__main__":
    main()