"""统一推理封装：detect / OBB / 实例分割 / 多模态 RGB+第二模态。

按任务类型复用 tools/inference/ 下各 torch_inf.py 的预处理与后处理逻辑，
对外提供 Inferencer 类：predict(单张图片) / predict_video(视频)。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.core import YAMLConfig
from engine.prune.checkpoint import load_model_checkpoint
from engine.misc.modality_utils import normalize_tensor_minmax_per_sample
from tools.inference.utils import draw
from tools.inference.mutilmodality.torch_inf import load_npy_tensor, load_image_modality

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
NPY_EXTENSIONS = (".npy", ".npz")


class InferencerError(Exception):
    """带中文说明的业务异常，供 UI 直接展示。"""


class Inferencer:
    """加载一个 DEIM/DFINE 模型并提供图片/视频推理。"""

    def __init__(self, config_path: str, checkpoint_path: str, device: str = "cuda"):
        self.config_path = str(config_path)
        self.checkpoint_path = str(checkpoint_path)

        if not Path(self.config_path).exists():
            raise InferencerError(f"配置文件不存在：{self.config_path}")
        if not Path(self.checkpoint_path).exists():
            raise InferencerError(f"权重文件不存在：{self.checkpoint_path}")

        if device == "cpu" or not torch.cuda.is_available():
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device if device.startswith("cuda") else f"cuda:{device}")

        try:
            cfg = YAMLConfig(self.config_path, resume=self.checkpoint_path)
        except Exception as e:  # noqa: BLE001
            raise InferencerError(f"解析配置文件失败：{e}") from e

        if "HGNetv2" in cfg.yaml_cfg:
            cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

        self.input_size = self._get_eval_size(cfg.yaml_cfg)
        self.task, self.base_task, self.is_multimodal, self.modality_kinds = self._detect_task(cfg.yaml_cfg)

        try:
            model, checkpoint = load_model_checkpoint(self.checkpoint_path, model=cfg.model)
        except Exception as e:  # noqa: BLE001
            raise InferencerError(f"加载模型权重失败：{e}") from e

        self.class_names = self._resolve_class_names(checkpoint, cfg.yaml_cfg)
        cfg._model = model  # YAMLConfig.model 为只读 property，直接写底层属性

        inferencer = self

        class _Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.model = cfg.model.deploy()
                self.postprocessor = cfg.postprocessor.deploy()

            def forward(self, images, orig_target_sizes, resize_pad=None):
                outputs = self.model(images)
                if resize_pad is not None:
                    outputs = self.postprocessor(outputs, orig_target_sizes, resize_pad=resize_pad)
                else:
                    outputs = self.postprocessor(outputs, orig_target_sizes)
                return outputs

        try:
            self.model = _Wrapper().to(self.device).eval()
        except Exception as e:  # noqa: BLE001
            raise InferencerError(f"模型部署到设备 {self.device} 失败：{e}") from e

        self.text_cache_info = self._get_text_cache_info()

        self.box_format = "xywhr" if self.base_task == "obb" else "xyxy"
        self.with_masks = self.base_task == "seg"
        self.use_letterbox = self.base_task == "obb" and not self.is_multimodal
        self.normalize = self._get_normalize_transform(cfg.yaml_cfg) if self.use_letterbox else None

    # ------------------------------------------------------------------ #
    # 配置解析
    # ------------------------------------------------------------------ #
    @staticmethod
    def _get_eval_size(yaml_cfg) -> tuple[int, int]:
        size = yaml_cfg.get("eval_spatial_size", (640, 640))
        if isinstance(size, int):
            return (size, size)
        if isinstance(size, (list, tuple)) and len(size) == 2:
            return (int(size[0]), int(size[1]))
        raise InferencerError(f"eval_spatial_size 配置异常：{size}")

    @staticmethod
    def _detect_task(yaml_cfg) -> tuple[str, str, bool, tuple[str, ...]]:
        """返回 (task, base_task, is_multimodal, modality_kinds)。

        base_task ∈ {detect, obb, seg} 决定输出格式；is_multimodal 决定是否需要第二模态输入；
        modality_kinds ⊆ {"image", "npy"} 表示支持的第二模态输入形式（图-图 / 图-npy）。
        """
        postprocessor = str(yaml_cfg.get("postprocessor", ""))
        model_name = str(yaml_cfg.get("model", ""))

        is_mm = False
        kinds: list[str] = []
        model_section = yaml_cfg.get(model_name, {})
        inner_yaml = model_section.get("yaml_path") if isinstance(model_section, dict) else None
        if inner_yaml and Path(str(inner_yaml)).exists():
            try:
                inner_text = Path(str(inner_yaml)).read_text(encoding="utf-8")
                if "GetRGBModalityTensor" in inner_text:
                    is_mm = True
                    kinds.append("image")
                if "GetNPYModalityTensor" in inner_text:
                    is_mm = True
                    kinds.append("npy")
            except OSError:
                pass

        if "SegPostProcessor" in postprocessor:
            base = "seg"
        elif "OBBPostProcessor" in postprocessor:
            base = "obb"
        else:
            base = "detect"

        task = "mm" if is_mm else base
        return task, base, is_mm, tuple(kinds)

    def _get_text_cache_info(self) -> dict | None:
        """从 OV 模型中提取 text cache 信息：嵌入形状、类别、提示词模板与提示词列表。"""
        core = getattr(self.model, "model", None)
        feats = getattr(core, "text_feats", None)
        try:
            if feats is None or feats.numel() == 0:
                return None
            info = {"shape": tuple(int(d) for d in feats.shape)}
            for attr, key in (("text_categories", "categories"), ("prompt_template", "prompt_template"),
                              ("text_prompts", "prompts")):
                value = getattr(core, attr, None)
                if value:
                    info[key] = list(value) if isinstance(value, (list, tuple)) else str(value)
            return info
        except AttributeError:
            return None

    @staticmethod
    def _resolve_class_names(checkpoint, yaml_cfg) -> list[str]:
        ckpt_names = checkpoint.get("name") if isinstance(checkpoint, dict) else None
        if ckpt_names:
            if isinstance(ckpt_names, dict):
                return [str(ckpt_names[k]) for k in sorted(ckpt_names)]
            if isinstance(ckpt_names, (list, tuple)):
                return [str(n) for n in ckpt_names]
            return [str(ckpt_names)]

        data_yaml = None
        dataset_cfg = yaml_cfg.get("val_dataloader", {}).get("dataset", {})
        if isinstance(dataset_cfg, dict):
            data_yaml = dataset_cfg.get("data_yaml")
        if data_yaml and Path(str(data_yaml)).exists():
            with open(data_yaml, "r", encoding="utf-8") as f:
                names = yaml.safe_load(f).get("names", None)
            if isinstance(names, dict):
                return [str(names[k]) for k in sorted(names)]
            if isinstance(names, list):
                return [str(n) for n in names]

        return [f"class_{i}" for i in range(int(yaml_cfg.get("num_classes", 80)))]

    @staticmethod
    def _get_normalize_transform(yaml_cfg):
        dataset_cfg = yaml_cfg.get("val_dataloader", {}).get("dataset", {})
        transforms_cfg = dataset_cfg.get("transforms", {}) if isinstance(dataset_cfg, dict) else {}
        for op in transforms_cfg.get("ops", []):
            if isinstance(op, dict) and op.get("type") == "Normalize":
                return T.Normalize(mean=op["mean"], std=op["std"])
        return None

    # ------------------------------------------------------------------ #
    # 样本构建（按任务分派预处理）
    # ------------------------------------------------------------------ #
    def _letterbox(self, image: Image.Image) -> tuple[Image.Image, dict]:
        target_w, target_h = self.input_size
        old_w, old_h = image.size
        scale = min(target_w / old_w, target_h / old_h)
        new_w = max(1, int(round(old_w * scale)))
        new_h = max(1, int(round(old_h * scale)))
        resized = image.resize((new_w, new_h), Image.BILINEAR)
        canvas = Image.new("RGB", (target_w, target_h), color=(0, 0, 0))
        canvas.paste(resized, (0, 0))
        resize_pad = {
            "padding": torch.tensor([[0.0, 0.0, float(target_w - new_w), float(target_h - new_h)]], dtype=torch.float32),
            "size": torch.tensor([[float(target_w), float(target_h)]], dtype=torch.float32),
        }
        return canvas, resize_pad

    def _build_rgb_tensor(self, image: Image.Image) -> tuple[torch.Tensor, dict | None]:
        if self.use_letterbox:
            canvas, resize_pad = self._letterbox(image)
            ops = [T.ToTensor()]
            if self.normalize is not None:
                ops.append(self.normalize)
            tensor = T.Compose(ops)(canvas).unsqueeze(0).to(self.device)
            return tensor, {k: v.to(self.device) for k, v in resize_pad.items()}
        tensor = T.Compose([T.Resize(self.input_size), T.ToTensor()])(image).unsqueeze(0).to(self.device)
        return tensor, None

    def _build_modality_tensor(
        self,
        image: Image.Image,
        npy_path: str | None = None,
        modality_image: Image.Image | None = None,
    ) -> torch.Tensor:
        w, h = image.size
        if npy_path is not None:
            try:
                npy_tensor = load_npy_tensor(npy_path)
            except InferencerError:
                raise
            except Exception as e:  # noqa: BLE001
                raise InferencerError(f"读取第二模态文件失败：{npy_path}，错误：{e}") from e
            npy_h, npy_w = npy_tensor.shape[-2:]
            if (npy_h, npy_w) != (h, w):
                raise InferencerError(
                    f"第二模态与 RGB 尺寸不一致：npy=({npy_w}×{npy_h})，rgb=({w}×{h})，请检查数据是否对齐"
                )
            data = F.interpolate(npy_tensor.unsqueeze(0), size=self.input_size, mode="bilinear", align_corners=False)
        elif modality_image is not None:
            modality = modality_image.convert("L")
            if modality.size != (w, h):
                raise InferencerError(
                    f"第二模态图片与 RGB 尺寸不一致：modality={modality.size}，rgb=({w}, {h})"
                )
            data = T.Compose([T.Resize(self.input_size), T.ToTensor()])(modality).unsqueeze(0)
        else:
            raise InferencerError("多模态任务需要提供第二模态输入（.npy/.npz 文件或灰度图片）")
        return normalize_tensor_minmax_per_sample(data).to(self.device)

    def _build_sample(self, image, npy_path=None, modality_image=None):
        w, h = image.size
        orig_size = torch.tensor([[w, h]], dtype=torch.float32, device=self.device)
        rgb_tensor, resize_pad = self._build_rgb_tensor(image)
        if self.is_multimodal:
            sample = {"rgb": rgb_tensor, "npy": self._build_modality_tensor(image, npy_path, modality_image)}
            return sample, orig_size, resize_pad
        return rgb_tensor, orig_size, resize_pad

    # ------------------------------------------------------------------ #
    # 后处理：置信度阈值过滤（DETR 系模型无 NMS）
    # ------------------------------------------------------------------ #
    def _filter(self, labels, boxes, scores, masks, thrh: float):
        """置信度过滤，返回过滤后的张量。"""
        keep = scores[0] > thrh
        labels_f = labels[0][keep]
        boxes_f = boxes[0][keep]
        scores_f = scores[0][keep]
        masks_f = masks[0][keep] if masks is not None else None
        return labels_f, boxes_f, scores_f, masks_f

    def _rows_from(self, labels_f, boxes_f, scores_f) -> list[list]:
        rows = []
        use_deg = self.box_format == "xywhr"
        for lab, box, scr in zip(labels_f.cpu().tolist(), boxes_f.cpu().tolist(), scores_f.cpu().tolist()):
            name = self.class_names[int(lab)] if int(lab) < len(self.class_names) else f"class_{int(lab)}"
            if use_deg:
                cx, cy, bw, bh, ang = box
                rows.append([name, round(scr, 4), round(cx, 1), round(cy, 1), round(bw, 1), round(bh, 1), round(ang, 4)])
            else:
                x1, y1, x2, y2 = box
                rows.append([name, round(scr, 4), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
        return rows

    @property
    def table_columns(self) -> list[str]:
        if self.box_format == "xywhr":
            return ["类别", "置信度", "cx", "cy", "w", "h", "角度(rad)"]
        return ["类别", "置信度", "x1", "y1", "x2", "y2"]

    # ------------------------------------------------------------------ #
    # 图片推理
    # ------------------------------------------------------------------ #
    def _modality_display_pil(self, image: Image.Image, npy_path: str | None = None,
                              modality_image: Image.Image | None = None) -> Image.Image | None:
        """把第二模态输入渲染成与 RGB 同尺寸的灰度 PIL 图（用于多模态结果对比展示）。"""
        w, h = image.size
        if npy_path is not None:
            arr = load_npy_tensor(npy_path).detach().cpu().float().numpy()
            if arr.ndim == 3:
                arr = arr[0]
            mn, mx = float(arr.min()), float(arr.max())
            arr = (arr - mn) / (mx - mn + 1e-6) * 255.0
            return Image.fromarray(arr.astype("uint8"), mode="L").resize((w, h), Image.BILINEAR)
        if modality_image is not None:
            return modality_image.convert("L")
        return None

    def predict(self, pil_image: Image.Image, thrh: float = 0.2,
                npy_path: str | None = None, modality_image: Image.Image | None = None,
                return_modality: bool = False):
        """返回 (结果 PIL 图, 表格行, 统计字典)。

        return_modality=True 且为多模态图片推理时，额外返回
        (第二模态原图 PIL, 第二模态检测结果 PIL)。
        """
        if not isinstance(pil_image, Image.Image):
            raise InferencerError("请先上传 RGB 图片")

        sample, orig_size, resize_pad = self._build_sample(pil_image, npy_path, modality_image)

        t0 = time.perf_counter()
        with torch.inference_mode():
            output = self.model(sample, orig_size, resize_pad) if resize_pad is not None else self.model(sample, orig_size)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if len(output) == 3:
            labels, boxes, scores = output
            masks = None
        elif len(output) == 4:
            labels, boxes, scores, masks = output
        else:
            raise InferencerError(f"模型输出长度异常：{len(output)}")

        labels_f, boxes_f, scores_f, masks_f = self._filter(labels, boxes, scores, masks, thrh)

        result_pil = draw(
            [pil_image], [labels_f.unsqueeze(0)], [boxes_f.unsqueeze(0)], [scores_f.unsqueeze(0)],
            masks=[masks_f.unsqueeze(0)] if masks_f is not None else None,
            thrh=0.0, class_name=self.class_names, box_format=self.box_format,
        )

        mod_viz = None
        if return_modality and self.is_multimodal:
            mod_orig = self._modality_display_pil(pil_image, npy_path, modality_image)
            if mod_orig is not None:
                mod_result = draw(
                    [mod_orig.convert("RGB")], [labels_f.unsqueeze(0)], [boxes_f.unsqueeze(0)], [scores_f.unsqueeze(0)],
                    thrh=0.0, class_name=self.class_names, box_format=self.box_format,
                )
                mod_viz = (mod_orig, mod_result)

        rows = self._rows_from(labels_f, boxes_f, scores_f)
        stats = self._stats_from(labels_f, scores_f, elapsed_ms)
        if return_modality:
            return result_pil, rows, stats, mod_viz
        return result_pil, rows, stats

    @staticmethod
    def _stats_from(labels_f, scores_f, elapsed_ms: float) -> dict:
        n = int(labels_f.numel())
        stats = {
            "对象数": n,
            "类别数": int(torch.unique(labels_f).numel()) if n else 0,
            "处理时间(ms)": round(elapsed_ms, 1),
            "平均置信度": round(float(scores_f.mean().item()), 4) if n else 0.0,
        }
        return stats

    # ------------------------------------------------------------------ #
    # 视频推理
    # ------------------------------------------------------------------ #
    def predict_video(self, video_path: str, thrh: float, output_path: str,
                      progress_cb=None, npy_dir: str | None = None, modality_video: str | None = None):
        """逐帧推理写 mp4。返回 (输出视频路径, 统计字典)。"""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise InferencerError(f"无法打开视频：{video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        out = None
        for codec in ("avc1", "mp4v"):
            out = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*codec), fps, (orig_w, orig_h))
            if out.isOpened():
                break
            out.release()
            out = None
        if out is None:
            cap.release()
            raise InferencerError("无法创建视频输出文件（编码器不可用）")

        mm_ctx = None
        if self.is_multimodal:
            if modality_video:
                mm_ctx = ("video", cv2.VideoCapture(str(modality_video)))
                if not mm_ctx[1].isOpened():
                    cap.release()
                    raise InferencerError(f"无法打开第二模态视频：{modality_video}")
            elif npy_dir:
                mm_ctx = ("dir", Path(npy_dir))
                if not mm_ctx[1].exists():
                    cap.release()
                    raise InferencerError(f"第二模态目录不存在：{npy_dir}")
            else:
                cap.release()
                out.release()
                raise InferencerError("多模态视频推理需要提供第二模态视频或第二模态目录（npy_dir）")

        stem = Path(str(video_path)).stem
        skipped = 0
        n_frames = 0
        det_count = 0
        t_start = time.perf_counter()
        idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                npy_path = None
                modality_image = None
                if self.is_multimodal:
                    modality = self._modality_for_frame(mm_ctx, stem, idx, frame_pil)
                    if modality is None:
                        skipped += 1
                        idx += 1
                        continue
                    kind, value = modality
                    if kind == "npy":
                        npy_path = value
                    else:
                        modality_image = value

                sample, orig_size, resize_pad = self._build_sample(frame_pil, npy_path, modality_image)
                with torch.inference_mode():
                    if resize_pad is not None:
                        output = self.model(sample, orig_size, resize_pad)
                    else:
                        output = self.model(sample, orig_size)
                if len(output) == 3:
                    labels, boxes, scores = output
                    masks = None
                else:
                    labels, boxes, scores, masks = output
                labels_f, boxes_f, scores_f, masks_f = self._filter(labels, boxes, scores, masks, thrh)
                det_count += int(labels_f.numel())

                frame_pil = draw(
                    [frame_pil], [labels_f.unsqueeze(0)], [boxes_f.unsqueeze(0)], [scores_f.unsqueeze(0)],
                    masks=[masks_f.unsqueeze(0)] if masks_f is not None else None,
                    thrh=0.0, class_name=self.class_names, box_format=self.box_format,
                )
                out.write(cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR))

                n_frames += 1
                idx += 1
                if progress_cb and total > 0:
                    elapsed = time.perf_counter() - t_start
                    progress_cb(min(idx / total, 1.0), n_frames / max(elapsed, 1e-6))
        finally:
            cap.release()
            out.release()
            if mm_ctx and mm_ctx[0] == "video":
                mm_ctx[1].release()

        if self.is_multimodal and n_frames == 0:
            raise InferencerError("没有任何一帧找到配对的第二模态数据，请检查配对规则（文件名需与视频帧对应）")

        elapsed = time.perf_counter() - t_start
        stats = {
            "处理帧数": n_frames,
            "跳过帧数": skipped,
            "检出对象总数": det_count,
            "耗时(s)": round(elapsed, 2),
            "平均FPS": round(n_frames / max(elapsed, 1e-6), 2),
        }
        if skipped:
            stats["提示"] = f"有 {skipped} 帧因找不到配对的第二模态数据被跳过"
        return str(output_path), stats

    def _modality_for_frame(self, mm_ctx, stem: str, idx: int, frame_pil: Image.Image):
        """为第 idx 帧查找第二模态。返回 ("npy", path) / ("image", PIL) / None。"""
        kind, source = mm_ctx
        if kind == "video":
            ret, frame = source.read()
            if not ret:
                return None
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return "image", Image.fromarray(gray)

        # 目录模式：先按 stem+序号命名，再按目录内排序索引
        exts = NPY_EXTENSIONS
        for name in (f"{stem}_{idx:06d}", f"{stem}_{idx}", f"{idx:06d}", f"{idx}"):
            for ext in exts:
                cand = source / f"{name}{ext}"
                if cand.exists():
                    return "npy", str(cand)

        files = sorted(p for p in source.iterdir() if p.suffix.lower() in exts) if source.is_dir() else []
        if idx < len(files):
            if files[idx].suffix.lower() in NPY_EXTENSIONS:
                return "npy", str(files[idx])
            return "image", load_image_modality(str(files[idx]))
        return None


BASE_TASK_LABELS = {
    "detect": "目标检测",
    "obb": "旋转目标检测",
    "seg": "实例分割",
}


def model_info(inferencer: "Inferencer") -> dict:
    base_label = BASE_TASK_LABELS.get(inferencer.base_task, inferencer.base_task)
    if inferencer.is_multimodal:
        task_label = f"图图多模态（{base_label}）"
    else:
        task_label = base_label
    info = {
        "任务类型": task_label,
        "类别数": len(inferencer.class_names),
        "类别名": ", ".join(inferencer.class_names[:30]) + (" ..." if len(inferencer.class_names) > 30 else ""),
        "输入尺寸": f"{inferencer.input_size[0]}×{inferencer.input_size[1]}",
        "设备": str(inferencer.device),
        "配置": inferencer.config_path,
        "权重": inferencer.checkpoint_path,
    }
    tc = getattr(inferencer, "text_cache_info", None)
    if tc:
        shape = tc.get("shape")
        if shape and len(shape) == 2:
            info["类别嵌入"] = f"{shape[0]} 类 × {shape[1]} 维"
        elif shape:
            info["类别嵌入"] = " × ".join(str(d) for d in shape)
        if tc.get("prompt_template"):
            info["提示词模板"] = str(tc["prompt_template"])
        if tc.get("prompts"):
            prompts = [str(p) for p in tc["prompts"]]
            info["文本提示"] = "；".join(prompts[:20]) + ("；..." if len(prompts) > 20 else "")
    return info
