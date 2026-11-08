# 如何恢复（2026-11-07 为跑 Qwen3-8B 基线而停）
1) vLLM: 见 vllm_cmdline.txt（PID 80081，端口 8000，TP=2，LoRA）
2) 编排器: 见 orchestrator_cmdline.txt（PID 80077）
3) 监控: tmux new-session -d -s af-stage2-monitor 'bash /vepfs-mlp2/xts001/400119/autofigure_repro/output/stage2_monitor_20261107/launch.sh'
4) 蒸馏采集: 见 state_before.txt 中 two_stage_distill.py collect-critic 命令行
注意：monitor 会按 40 分钟周期检查并在需要时恢复 job，恢复前先确认端口 8000 空闲。
