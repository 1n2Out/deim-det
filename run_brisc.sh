#!/usr/bin/env bash
# BRISC 后台训练一键脚本（Linux 服务器用）
# 用法:
#   bash run_brisc.sh                # 默认: GPU 0 + configs/brisc2025/deim_brisc2025.yml
#   bash run_brisc.sh 2              # 用 nvidia-smi 的 2 号卡
#   bash run_brisc.sh 0 别的.yml     # 指定卡号 + 其他配置(消融)
#   BRISC_CPU_CORES=4 bash run_brisc.sh 0  # CPU 上限改为 4 个逻辑核（默认 2）
#   bash run_brisc.sh log            # 实时查看最近一次训练日志
#   bash run_brisc.sh stop           # 停止最近一次训练
cd "$(dirname "$0")" || exit 1
mkdir -p nohup_logs
STATE=nohup_logs/last_run

if [ "$1" = "log" ]; then
  [ -f "$STATE" ] || { echo "还没有训练记录"; exit 1; }
  LOG=$(sed -n 2p "$STATE")
  echo "日志: $LOG  (Ctrl+C 只退出查看, 不影响训练)"
  tail -f "$LOG"; exit 0
fi
if [ "$1" = "stop" ]; then
  [ -f "$STATE" ] || { echo "还没有训练记录"; exit 1; }
  PID=$(sed -n 1p "$STATE")
  if kill -0 "$PID" 2>/dev/null; then
    kill "$PID" && echo "已停止 PID=$PID (每轮已存 last.pth, 可续训)"
  else
    echo "PID=$PID 已不在运行"
  fi
  exit 0
fi

GPU=${1:-0}
CFG=${2:-configs/brisc2025/deim_brisc2025.yml}
[ -f "$CFG" ] || { echo "配置文件不存在: $CFG"; exit 1; }

CPU_LIMIT=${BRISC_CPU_CORES:-2}
[[ "$CPU_LIMIT" =~ ^[1-9][0-9]*$ ]] || { echo "BRISC_CPU_CORES 必须是正整数" >&2; exit 1; }
command -v taskset >/dev/null || { echo "限制 CPU 核数需要 taskset" >&2; exit 1; }
CPU_LIST=$(python -c '
import os
import sys

limit = int(sys.argv[1])
cpus = sorted(os.sched_getaffinity(0))[:limit]
print(",".join(str(cpu) for cpu in cpus))
' "$CPU_LIMIT") || exit 1
IFS=, read -r -a CPU_IDS <<< "$CPU_LIST"
CPU_THREADS=${#CPU_IDS[@]}

NAME=$(basename "$CFG" .yml)
LOG="nohup_logs/${NAME}_$(date +%m%d_%H%M).log"

CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU \
  OMP_NUM_THREADS=$CPU_THREADS MKL_NUM_THREADS=$CPU_THREADS \
  OPENBLAS_NUM_THREADS=$CPU_THREADS OPENCV_FOR_THREADS_NUM=$CPU_THREADS \
  nohup taskset --cpu-list "$CPU_LIST" python train.py -c "$CFG" --seed 0 > "$LOG" 2>&1 &
PID=$!
printf "%s\n%s\n" "$PID" "$LOG" > "$STATE"

echo "=============================================="
echo "后台训练已启动"
echo "  GPU       : nvidia-smi 的 $GPU 号卡"
echo "  CPU       : 最多 $CPU_THREADS 个逻辑核"
echo "  配置      : $CFG"
echo "  PID       : $PID"
echo "  控制台日志: $LOG"
echo "=============================================="
echo "看日志 : bash run_brisc.sh log"
echo "停训练 : bash run_brisc.sh stop"
echo "实际输出目录请看日志开头 output_dir: 那一行"
