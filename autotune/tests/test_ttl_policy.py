"""TTL policy 纯函数测试（不需要 vLLM/GPU）。"""
from __future__ import annotations

import unittest

from autotune.ttl_policy import PinEntry, compute_ttl_ms, select_evictions, total_blocks


class TestTTLPolicy(unittest.TestCase):
    def test_compute_ttl_base_and_pressure(self) -> None:
        self.assertEqual(compute_ttl_ms(0), 4000)
        self.assertGreater(compute_ttl_ms(8000), 8000)
        self.assertLess(compute_ttl_ms(8000, queue_pressure=1.0),
                        compute_ttl_ms(8000, queue_pressure=0.0))
        self.assertLessEqual(compute_ttl_ms(100000), 30000)

    def test_expired_first(self) -> None:
        pins = [
            PinEntry("a", 10, expire_at=5, created_at=0),
            PinEntry("b", 10, expire_at=50, created_at=1),
        ]
        evict = select_evictions(pins, now=10, max_blocks=100)
        self.assertEqual([p.session for p in evict], ["a"])

    def test_max_blocks_evicts_oldest(self) -> None:
        pins = [
            PinEntry("a", 10, expire_at=100, created_at=0),
            PinEntry("b", 10, expire_at=100, created_at=1),
            PinEntry("c", 10, expire_at=100, created_at=2),
        ]
        evict = select_evictions(pins, now=10, max_blocks=15)
        self.assertEqual([p.session for p in evict], ["a", "b"])

    def test_pressure_shrinks_target(self) -> None:
        pins = [PinEntry(str(i), 10, expire_at=100, created_at=i) for i in range(4)]
        evict = select_evictions(pins, now=10, max_blocks=40, queue_pressure=1.0)
        self.assertEqual(len(evict), 2)
        self.assertEqual(total_blocks(pins), 40)


if __name__ == "__main__":
    unittest.main()
