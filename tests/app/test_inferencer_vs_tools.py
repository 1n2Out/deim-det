"""覆盖测试：app 界面推理引擎（app/inferencer.py）与 tools/inference 各任务脚本结果一致性对比。

任务类型与测试数据来自 app/app_test_model/，共 9 个任务：

    detect / obb / segment                    —— 单模态，对比 detect/obb/segment 的 torch_inf.py
    detect-mm / detect-mm-ov                  —— 多模态 npy，对比 mutilmodality/torch_inf.py
    obb-mm / obb-mm-ov                        —— 多模态图片，对比 mutilmodality/torch_inf.py
    segment-mm-ov / dfine-ov                  —— 多模态 npy（OV），对比 mutilmodality/torch_inf.py

对比口径：与脚本保持一致——仅按置信度阈值过滤（app 侧 IOU 置 1.0 关闭 NMS），
同一阈值下两边的检测数量、类别、框坐标、置信度应一一对应。

运行（项目 conda 环境）：
    python tests/app/test_inferencer_vs_tools.py [--thrh 0.2] [--device cuda] [--tasks detect,obb]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_DIR = PROJECT_ROOT / "app"
for p in (str(PROJECT_ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from inferencer import Inferencer  # noqa: E402
from engine.core import YAMLConfig  # noqa: E402
from engine.prune.checkpoint import load_model_checkpoint  # noqa: E402
from tools.inference.mutilmodality.torch_inf import build_multimodal_sample  # noqa: E402
from tools.inference.obb.torch_inf import build_image_sample as build_obb_sample  # noqa: E402
from tools.inference.obb.torch_inf import get_eval_size as get_obb_eval_size  # noqa: E402
from tools.inference.obb.torch_inf import get_normalize_transform as get_obb_normalize  # noqa: E402

TEST_ROOT = PROJECT_ROOT / "app" / "app_test_model"


@dataclass
class TaskCase:
    name: str
    model_dir: str
    config: str
    checkpoint: str
    kind: str  # plain / mm-npy / mm-image
    samples: list[tuple[str, str | None]] = field(default_factory=list)  # (rgb, modality or None)


def _collect_plain(d: Path, config: str, checkpoint: str) -> TaskCase:
    images = sorted(p.name for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return TaskCase(d.name, str(d.relative_to(PROJECT_ROOT)), config, checkpoint, "plain",
                    [(img, None) for img in images[:2]])


def _collect_plain_npy(d: Path, config: str, checkpoint: str) -> TaskCase:
    """单流模型，输入图像以 npy 形式存放（如 dfine-ov）。"""
    images = sorted(p.name for p in d.iterdir() if p.suffix.lower() in (".npy", ".npz"))
    return TaskCase(d.name, str(d.relative_to(PROJECT_ROOT)), config, checkpoint, "plain",
                    [(img, None) for img in images[:2]])


def _collect_mm_npy(d: Path, config: str, checkpoint: str) -> TaskCase:
    exts = (".npy", ".npz")
    samples = []
    for p in sorted(d.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        mod = next((d / f"{p.stem}{e}" for e in exts if (d / f"{p.stem}{e}").exists()), None)
        if mod is not None:
            samples.append((p.name, mod.name))
    return TaskCase(d.name, str(d.relative_to(PROJECT_ROOT)), config, checkpoint, "mm-npy", samples[:2])


def _collect_mm_image(d: Path, config: str, checkpoint: str) -> TaskCase:
    samples = []
    for p in sorted(d.iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png") or p.name.startswith("modality_"):
            continue
        mod = d / f"modality_{p.name}"
        if mod.exists():
            samples.append((p.name, mod.name))
    return TaskCase(d.name, str(d.relative_to(PROJECT_ROOT)), config, checkpoint, "mm-image", samples[:2])


def collect_tasks() -> list[TaskCase]:
    return [
        _collect_plain(TEST_ROOT / "detect", "dfine.yml", "model.pth"),
        _collect_plain(TEST_ROOT / "obb", "dfine-obb.yml", "model.pth"),
        _collect_plain(TEST_ROOT / "segment", "dfine-seg.yml", "model.pth"),
        _collect_mm_npy(TEST_ROOT / "detect-mm", "dfine-mm.yml", "model.pth"),
        _collect_mm_npy(TEST_ROOT / "detect-mm-ov", "dfine-mm-ov.yml", "model.pth"),
        _collect_mm_image(TEST_ROOT / "obb-mm", "dfine-obb-mm.yml", "model.pth"),
        _collect_mm_image(TEST_ROOT / "obb-mm-ov", "dfine-obb-mm-ov.yml", "model.pth"),
        _collect_mm_npy(TEST_ROOT / "segment-mm-ov", "dfine-seg-mm-ov.yml", "model.pth"),
        _collect_plain_npy(TEST_ROOT / "dfine-ov", "dfine-ov.yml", "best_stg1.pth"),
    ]


# ---------------------------------------------------------------------- #
# 参考引擎：与 tools/inference 各脚本的 main() 完全一致地构建模型与预处理
# ---------------------------------------------------------------------- #
class _ReferenceModel(nn.Module):
    """复刻各 torch_inf.py 脚本里的 Model 包装类。"""

    def __init__(self, config_path: str, checkpoint_path: str, with_resize_pad: bool):
        super().__init__()
        cfg = YAMLConfig(config_path, resume=checkpoint_path)
        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
        model, _ = load_model_checkpoint(checkpoint_path, model=cfg.model)
        cfg._model = model
        self.with_resize_pad = with_resize_pad
        self.model = cfg.model.deploy()
        self.postprocessor = cfg.postprocessor.deploy()
        self.yaml_cfg = cfg.yaml_cfg

    def forward(self, sample, orig_size, resize_pad=None):
        outputs = self.model(sample)
        if self.with_resize_pad:
            return self.postprocessor(outputs, orig_size, resize_pad=resize_pad)
        return self.postprocessor(outputs, orig_size)


def build_reference(task: TaskCase, device: torch.device) -> _ReferenceModel:
    cfg_path = str(PROJECT_ROOT / task.model_dir / task.config)
    ckpt_path = str(PROJECT_ROOT / task.model_dir / task.checkpoint)
    return _ReferenceModel(cfg_path, ckpt_path, with_resize_pad=(task.kind == "plain" and "obb" in task.name)).to(device).eval()


def run_reference(task: TaskCase, ref: _ReferenceModel, device: torch.device,
                  rgb_path: Path, mod_path: Path | None, thrh: float):
    """按脚本逻辑预处理 + 前向 + 阈值过滤（无 NMS，与 draw 内部过滤一致），返回 [(label, score, box...)]。"""
    with torch.no_grad():
        if task.kind == "plain" and "obb" not in task.name:
            # tools/inference/detect|segment/torch_inf.py：Resize(640,640) + ToTensor
            im_pil = load_rgb(rgb_path)
            w, h = im_pil.size
            orig_size = torch.tensor([[w, h]], device=device)
            im_data = T.Compose([T.Resize((640, 640)), T.ToTensor()])(im_pil).unsqueeze(0).to(device)
            output = ref(im_data, orig_size)
        elif task.kind == "plain":
            # tools/inference/obb/torch_inf.py：letterbox + normalize + resize_pad
            im_pil = load_rgb(rgb_path)
            input_size = get_obb_eval_size(ref.yaml_cfg)
            normalize = get_obb_normalize(ref.yaml_cfg)
            _, im_data, orig_size, resize_pad = build_obb_sample(im_pil, device, input_size, normalize)
            output = ref(im_data, orig_size, resize_pad)
        else:
            # tools/inference/mutilmodality/torch_inf.py
            modality_format = "image" if task.kind == "mm-image" else "npy"
            _, sample, orig_size = build_multimodal_sample(str(rgb_path), str(mod_path), device,
                                                           modality_format=modality_format)
            output = ref(sample, orig_size)

    labels, boxes, scores = output[0], output[1], output[2]
    keep = scores[0] > thrh
    det = []
    for lab, scr, box in zip(labels[0][keep].cpu().tolist(), scores[0][keep].cpu().tolist(),
                             boxes[0][keep].cpu().tolist()):
        det.append((int(lab), float(scr), [float(v) for v in box]))
    return det


def load_rgb(path: Path) -> Image.Image:
    """加载 RGB 输入；npy/npz 形式存储的图像（如 dfine-ov 的样本）转为 PIL。"""
    if path.suffix.lower() in (".npy", ".npz"):
        import numpy as np
        arr = np.load(path, allow_pickle=True)
        if isinstance(arr, np.lib.npyio.NpzFile):
            arr = arr[arr.files[0]]
        return Image.fromarray(arr.astype("uint8")).convert("RGB")
    return Image.open(path).convert("RGB")


def run_app(inf: Inferencer, task: TaskCase, rgb_path: Path, mod_path: Path | None, thrh: float):
    """app 引擎端到端推理（DETR 系模型无 NMS，与脚本过滤口径一致）。"""
    pil = load_rgb(rgb_path)
    npy_path = None
    modality_image = None
    if mod_path is not None:
        if task.kind == "mm-image":
            modality_image = Image.open(mod_path).convert("L")
        else:
            npy_path = str(mod_path)
    _, rows, _ = inf.predict(pil, thrh, npy_path=npy_path, modality_image=modality_image)
    # rows: [类别名, score, coords...] → (类别索引, score, coords)
    name2idx = {n: i for i, n in enumerate(inf.class_names)}
    return [(name2idx.get(str(r[0]), -1), float(r[1]), [float(v) for v in r[2:]]) for r in rows]


def match_count(app_dets, ref_dets, coord_tol: float = 0.15, score_tol: float = 1e-3) -> int:
    """贪心匹配两边检测：类别相同且分数、所有坐标差均在容差内记为同一目标，返回匹配数。"""
    used = [False] * len(ref_dets)
    matched = 0
    for lab_a, scr_a, box_a in app_dets:
        best, best_err = -1, None
        for i, (lab_r, scr_r, box_r) in enumerate(ref_dets):
            if used[i] or lab_a != lab_r:
                continue
            if len(box_a) != len(box_r):
                continue
            err = max([abs(scr_a - scr_r)] + [abs(x - y) for x, y in zip(box_a, box_r)])
            if err <= max(coord_tol, score_tol) and (best_err is None or err < best_err):
                best, best_err = i, err
        if best >= 0:
            used[best] = True
            matched += 1
    return matched


def run_task(task: TaskCase, device: torch.device, thrh: float) -> tuple[bool, str]:
    cfg_path = str(PROJECT_ROOT / task.model_dir / task.config)
    ckpt_path = str(PROJECT_ROOT / task.model_dir / task.checkpoint)
    if not Path(cfg_path).exists() or not Path(ckpt_path).exists():
        return False, f"缺配置或权重：{task.model_dir}"
    if not task.samples:
        return False, "无可用测试样本"

    inf = Inferencer(cfg_path, ckpt_path, str(device))
    ref = build_reference(task, device)

    details = []
    ok = True
    for rgb_name, mod_name in task.samples:
        rgb_path = PROJECT_ROOT / task.model_dir / rgb_name
        mod_path = PROJECT_ROOT / task.model_dir / mod_name if mod_name else None
        app_dets = run_app(inf, task, rgb_path, mod_path, thrh)
        ref_dets = run_reference(task, ref, device, rgb_path, mod_path, thrh)
        matched = match_count(app_dets, ref_dets)
        sample_ok = matched == len(app_dets) == len(ref_dets)
        ok &= sample_ok
        details.append(f"{rgb_name}: app={len(app_dets)} ref={len(ref_dets)} 匹配={matched}"
                       + ("" if sample_ok else "  <-- 不一致"))
    return ok, "；".join(details)


def main():
    parser = argparse.ArgumentParser(description="app 推理引擎 vs tools 脚本覆盖一致性测试")
    parser.add_argument("--thrh", type=float, default=0.2, help="对比用置信度阈值（脚本默认 0.2）")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--tasks", type=str, default="", help="只跑指定任务，逗号分隔；默认全部")
    args = parser.parse_args()

    device = torch.device("cpu" if args.device == "cpu" or not torch.cuda.is_available() else args.device)

    tasks = collect_tasks()
    if args.tasks:
        wanted = set(args.tasks.split(","))
        tasks = [t for t in tasks if t.name in wanted]
    if not tasks:
        print("无匹配任务")
        sys.exit(1)

    failed = []
    for task in tasks:
        try:
            ok, msg = run_task(task, device, args.thrh)
        except Exception as e:  # noqa: BLE001
            ok, msg = False, f"异常：{e}"
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {task.name:<16} {msg}")
        if not ok:
            failed.append(task.name)

    print("-" * 60)
    if failed:
        print(f"共 {len(tasks)} 个任务，失败 {len(failed)} 个：{', '.join(failed)}")
        sys.exit(1)
    print(f"全部 {len(tasks)} 个任务一致 ✅")


if __name__ == "__main__":
    main()
