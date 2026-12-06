# EvoDeploy — Consistency & Pivot Audit Log

> 每次运行 `rh report --predictions harness.json` 后在此追加一笔人工研判结论。

| 日期 / Arm | `PRED_ID` | 系统判定 (`verdict`) | 实测 vs 预期摘要 | 偏差诊断与下一步动作 |
| :--- | :--- | :--- | :--- | :--- |
| `2026-12-05 / evodeploy-guided-dsl (2xA100)` | `PRED-M2-DSL` | `CONSISTENT` | `agent_tool` 自由 Chat 4B reward `+0.0125` → `guided_json` DSL `+0.3576`（TTFT p99 `-80.5%`, E2E p99 `-38.2%`, 0-GPU Critique 拦截 R0）；但 `Heuristic-Only` S1 达 `+0.3645` | 证实 M2 语法受限彻底修复 4B 幻觉；同时证实 S1 平台期规则即可打平，必须以 S2 中间层代码演化作为 Paper 1 主战场。 |
| `2026-12-05 / evodeploy-s2-gateway (2xA100)` | `PRED-M1-S2` | `CONSISTENT` | Infrathon `Concurrent Agent Serving` + ServerBench `dollars/$`：5 轮 GPU0 4B 演化（每轮独立 seed，100% 1-to-1 审计）将 `valid_steps/min` 提至 `574.81`（`1.84×`）、`dollars/$` 提至 `$4.2193`（`25.0×`）、Prefix Hit `0.73%→73.05%` | 解耦 `K_prog=24 / K_inf=16` + 优先级调度显著优于耦合手调 `K=16/16`（`357.7` steps/min）；下一步将策略扩展为源码级 AST 补丁演化并与 `openevolve-deploy-matched` 公平对抗。 |
| `2026-12-05 / lmcache-v006 (2xA100)` | `EXT-INFRATHON` | `CONSISTENT` | 官方 155-case 全集 × 3 trials 位精确：`43.95 → 62.71`（`+42.7%`），`overlap 2.58×`（前景损耗 `0.00`）、`host-duplex +60.2%` | 真机画像暴露多对象串行核在 `overlap` 排队与 `4–14 MiB` DMA 门槛，驱动 `v002→v006` 闭环提分；可作为 Paper 1 跨层泛化（算子/搬运核）强支撑案例。 |
| `2026-12-05 / inferencebench-c-d (2xA100)` | `EXT-IB-CD` | `PARTIAL -> CONSISTENT` | Scenario C 初版误关 `prefix_caching` 跌 `-4.9%`（复现原论文 Agent 陷阱）；修正后 BF16 无损 `1.8552`（3 profile 全胜）、FP8 `1.8840`（`+2.23%`）；Scenario D BF16 无损 `3.3838`（`+1.92%`, 4/4 greedy）反超默认与 FP8 | 教训：严禁把未经验证的静态先验硬塞进 SLM Prompt，必须由真机 Profiling 遥测自动发现跨 profile 前缀复用。 |
| `2026-12-06 / evodeploy_dev_v1 (offline_sim)` | `PRED-M3-PARITY` | `FALSIFIED (sim-only)` | `rh` 全链路机械验证（`init → freeze → triage → candidate → report → brief`）跑通；`FakeVerifier` 离线模拟不区分真实 S2 代码演化收益（`evodeploy-full` HV `0.0524` vs `openevolve-deploy-matched` `0.0571`） | 确认 `rh` 协议锁、门禁与全栈计费通路无误；离线模拟仅作机械验收，下一步在 54153 `2×A100` 停掉 `gpu_keepalive.py` 后启动 `mode=live_54153` 真机评测以检验 Kill Criteria 1–3。 |
