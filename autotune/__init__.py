"""autotune: LLM 部署中间层自主搜索 MVP。

边界：
- 只读复用 bench/ 与 engine/runtime/；
- 只写 autotune/runs/** 与 configs/engine/mvp_*.json；
- 不修改 bench/**、data/**、configs/taskspec/**、engine/runtime/**。
"""
from __future__ import annotations

import sys

# 冻结校验会把 bench/ 与 engine/ 下的 __pycache__ 当成“新增文件”，
# 这里从进程级禁写字节码；子进程由 runtime_guard.no_bytecode_env() 继承。
sys.dont_write_bytecode = True

__version__ = "0.1.0"
