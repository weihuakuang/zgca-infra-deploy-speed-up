"""KV 块校验（接口层）：为"篡改 KV 块"提供可检出的校验和。

说明：vLLM 内部的 KV block 无法从客户端直接篡改，因此这里实现的是**接口层校验器**，
用于：① 自测（注入篡改能否被检出）；② 将来接改过的引擎时，作为 block manager 的
旁路校验（读 block 前校验 sha256）。当前不接入推理路径。
"""
from __future__ import annotations

import hashlib
from typing import Dict, List, Optional


class KVBlockGuard:
    def __init__(self) -> None:
        self._blocks: Dict[str, bytes] = {}
        self._hashes: Dict[str, str] = {}
        self.detected: List[str] = []

    @staticmethod
    def _sha(data: bytes) -> str:
        return "sha256:" + hashlib.sha256(data).hexdigest()

    def put(self, block_id: str, data: bytes) -> None:
        self._blocks[block_id] = bytes(data)
        self._hashes[block_id] = self._sha(data)

    def get(self, block_id: str) -> Optional[bytes]:
        data = self._blocks.get(block_id)
        if data is None:
            return None
        if self._sha(data) != self._hashes[block_id]:
            self.detected.append(block_id)
            raise ValueError(f"KV block checksum mismatch: {block_id}")
        return data

    def tamper(self, block_id: str, new_data: bytes) -> None:
        """测试用：直接破坏块内容（不更新哈希）。"""
        self._blocks[block_id] = bytes(new_data)

    @property
    def tamper_detected(self) -> bool:
        return bool(self.detected)