"""autotune: LLM 部署中间层自主搜索 MVP。

边界：
- 只读复用 bench/ 与 engine/runtime/；
- 只写 autotune/runs/** 与 configs/engine/mvp_*.json；
- 不修改 bench/**、data/**、configs/taskspec/**、engine/runtime/**。
"""
from __future__ import annotations

__version__ = "0.1.0"
