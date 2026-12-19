#!/usr/bin/env bash
# 在项目根目录运行 bash run_brisc_deimv2_n.sh <物理 GPU 序号>
set -euo pipefail
cd "$(dirname "$0")"
export PATH="/home/hzh/anaconda3/envs/hwh-deim/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:?GPU index required}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2
export MPLBACKEND=Agg
cfg=configs/brisc2025/deimv2_hgnetv2_n_brisc2025
out=outputs/brisc2025/deimv2_hgnetv2_n
mkdir -p nohup_logs
log=nohup_logs/deimv2_n_brisc2025_$(date +%Y%m%d_%H%M%S)
exec >> "$log.log" 2>&1
trap 'echo "Exit code $? at $(date -Is)"' EXIT
echo "Start $(date -Is), GPU $CUDA_VISIBLE_DEVICES, PID $$"
test ! -e "$out" && test ! -e "${out}_eval" || { echo "Output already exists"; exit 1; }
python -u train.py -c "$cfg.yml" --seed 0

# 对照完整的逐轮验证记录，检查两个阶段保存的 EMA 权重。
weight=$(python - "$out" <<'PY'
import json
import math
from pathlib import Path
import sys
import torch

folder = Path(sys.argv[1])
rows = [json.loads(line) for line in (folder / "log.txt").read_text().splitlines() if line.strip()]
if [row["epoch"] for row in rows] != list(range(160)):
    sys.exit("Incomplete validation history")
best = max(rows, key=lambda row: row["test_coco_eval_bbox"][0])
ap = best["test_coco_eval_bbox"][0]
for path in sorted(folder.glob("best_stg*.pth")):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    stats = state["best_stat"]
    if (stats["epoch"] == best["epoch"] and math.isclose(stats["coco_eval_bbox"], ap)
            and state["ema"]["module"]):
        print("Best validation epoch", best["epoch"], "AP", ap, file=sys.stderr)
        print(path)
        break
else:
    sys.exit("No EMA checkpoint matches the best validation epoch")
PY
)
test ! -e "${out}_eval"
echo "Testing $weight at $(date -Is), see ${log}_test.log"
python -u train.py -c "${cfg}_test.yml" --seed 0 --test-only -r "$weight" > "${log}_test.log" 2>&1
test -s "${out}_eval/eval.pth"
test -s "${out}_eval/pred_bbox.json"
echo "Test complete at $(date -Is)"
