"""DEIM 可视化检测界面（Gradio）。

启动：
    python app/app.py [--port 6001] [--share] [--device cuda]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import gradio as gr

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from inferencer import Inferencer, InferencerError, model_info  # noqa: E402

DEFAULT_DEVICE = "cuda"
TMP_DIR = Path(tempfile.mkdtemp(prefix="deim_app_"))

CONFIG_EXTS = (".yml", ".yaml")
CKPT_EXTS = (".pth",)

CUSTOM_CSS = """
.deim-banner {
    padding: 28px 32px;
    border-radius: 14px;
    background: linear-gradient(120deg, #1e2a5a 0%, #3b2d7a 55%, #6d3b9e 100%);
    color: #ffffff;
    margin-bottom: 16px;
}
.deim-banner h1 {
    margin: 0 0 6px 0;
    font-size: 28px;
    font-weight: 700;
    color: #ffffff;
    border: none;
}
.deim-banner p {
    margin: 0;
    font-size: 14px;
    color: rgba(255, 255, 255, 0.82);
}
.gradio-container {
    max-width: 1280px !important;
}
.deim-panel {
    border-radius: 12px;
    padding: 14px;
}
.deim-panel > .panel-header {
    font-size: 16px;
    font-weight: 600;
    margin-bottom: 8px;
}
"""


# ---------------------------------------------------------------------- #
# 工具函数
# ---------------------------------------------------------------------- #
def _as_path(value):
    """把 gr.Video / gr.File 的返回值统一成文件路径字符串。"""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return _as_path(value[0]) if value else None
    if isinstance(value, dict):
        return value.get("path") or value.get("name")
    return getattr(value, "path", None) or getattr(value, "name", None)


def _check_suffix(path: str | None, exts: tuple[str, ...], kind: str) -> str | None:
    """校验文件后缀，非法时返回错误文案，合法返回 None。"""
    if path is None:
        return f"请上传{kind}"
    if not Path(path).suffix.lower() in exts:
        return f"{kind}格式不正确：{Path(path).name}，支持 {', '.join(exts)}"
    return None


def _stats_md(stats: dict, title: str = "统计") -> str:
    lines = [f"**{title}**", ""]
    for k, v in stats.items():
        lines.append(f"- {k}：**{v}**")
    return "\n".join(lines)


# ---------------------------------------------------------------------- #
# 事件处理
# ---------------------------------------------------------------------- #
def on_load_model(config_file, ckpt_file, device: str):
    """返回 (状态 Markdown, Inferencer 或 None, 第二模态输入区显隐, 第二模态视频框显隐)。"""
    config_path = _as_path(config_file)
    ckpt_path = _as_path(ckpt_file)

    err = _check_suffix(config_path, CONFIG_EXTS, "配置文件") or _check_suffix(ckpt_path, CKPT_EXTS, "权重文件")
    if err:
        return f"❌ {err}", None, gr.update(visible=False), gr.update(visible=False)
    if not Path(config_path).exists():
        return f"❌ 配置文件不存在：{config_path}", None, gr.update(visible=False), gr.update(visible=False)
    if not Path(ckpt_path).exists():
        return f"❌ 权重文件不存在：{ckpt_path}", None, gr.update(visible=False), gr.update(visible=False)

    try:
        inferencer = Inferencer(config_path, ckpt_path, device or DEFAULT_DEVICE)
    except InferencerError as e:
        return f"❌ 模型加载失败：{e}", None, gr.update(visible=False), gr.update(visible=False)
    except Exception as e:  # noqa: BLE001
        return f"❌ 模型加载失败（未知错误）：{e}", None, gr.update(visible=False), gr.update(visible=False)

    info = model_info(inferencer)
    lines = ["✅ 模型加载成功", ""]
    for k, v in info.items():
        lines.append(f"- {k}：**{v}**")
    mm_visible = inferencer.is_multimodal
    return ("\n".join(lines), inferencer,
            gr.update(visible=mm_visible), gr.update(visible=mm_visible))


def on_detect(state, image, video, npy_file, modality_image, modality_type, modality_video, thrh,
              progress=gr.Progress()):
    if state is None:
        raise gr.Error("请先加载模型")
    inferencer: Inferencer = state

    video_path = None if image is not None else _as_path(video)
    if image is None and video_path is None:
        raise gr.Error("请上传图片或视频")

    npy_path = _as_path(npy_file) if modality_type == "npy 文件 (.npy/.npz)" else None
    mod_image = modality_image if modality_type == "灰度图片" else None

    if inferencer.is_multimodal:
        if video_path is None:
            if modality_type == "npy 文件 (.npy/.npz)" and npy_path is None:
                raise gr.Error("请选择第二模态 .npy/.npz 文件")
            if modality_type == "灰度图片" and mod_image is None:
                raise gr.Error("请上传第二模态灰度图片")
        elif not npy_path and not _as_path(modality_video):
            raise gr.Error("多模态视频推理需要填写「第二模态视频路径」，或在 npy 文件框上传任一第二模态目录内的文件（将按其所在目录配对）")

    try:
        if image is not None:
            if inferencer.is_multimodal:
                result_pil, rows, stats, mod_viz = inferencer.predict(
                    image, thrh, npy_path=npy_path, modality_image=mod_image, return_modality=True,
                )
                mod_orig, mod_result = mod_viz if mod_viz else (None, None)
                mod_row_upd = gr.update(visible=mod_orig is not None)
                mod_orig_upd = gr.update(value=mod_orig)
                mod_result_upd = gr.update(value=mod_result)
            else:
                result_pil, rows, stats = inferencer.predict(image, thrh)
                mod_row_upd = gr.update(visible=False)
                mod_orig_upd = gr.update(value=None)
                mod_result_upd = gr.update(value=None)
            out_file = TMP_DIR / f"result_{int(__import__('time').time() * 1000)}.png"
            result_pil.save(out_file)
            stats_md = _stats_md(stats, "统计（图片）")
            return (
                image, result_pil,
                mod_row_upd, mod_orig_upd, mod_result_upd,
                gr.update(headers=inferencer.table_columns, value=rows),
                stats_md,
                gr.update(value=None),
                gr.update(value=str(out_file)),
            )

        # 视频
        out_video = TMP_DIR / f"result_{int(__import__('time').time() * 1000)}.mp4"

        def cb(percent, fps):
            progress(percent, desc=f"处理视频中，FPS={fps:.1f}")

        out_path, stats = inferencer.predict_video(
            video_path, thrh, str(out_video),
            progress_cb=cb,
            npy_dir=str(Path(npy_path).parent) if npy_path else None,
            modality_video=_as_path(modality_video),
        )
        stats_md = _stats_md(stats, "统计（视频）")
        return (
            gr.update(value=None), gr.update(value=None),
            gr.update(visible=False), gr.update(value=None), gr.update(value=None),
            gr.update(headers=inferencer.table_columns, value=[]),
            stats_md,
            gr.update(value=out_path),
            gr.update(value=out_path),
        )
    except InferencerError as e:
        raise gr.Error(str(e)) from e
    except Exception as e:  # noqa: BLE001
        raise gr.Error(f"推理失败（未知错误）：{e}") from e


def _redeliver_modality(state, mod_orig, mod_result):
    """检测完成后重投第二模态结果。

    Gradio 6 前端在容器首次由隐藏转为可见的同一轮更新里会丢失子组件的值
    （表现为第一次检测第二模态结果空白、再点一次才正常）；此时组件已挂载，
    重投等效于用户再点一次检测，但由 .then 自动完成。
    """
    visible = bool(state is not None and state.is_multimodal and mod_orig is not None)
    return gr.update(visible=visible), gr.update(value=mod_orig), gr.update(value=mod_result)


def on_reset(default_device: str):
    """重置全部界面状态：模型、上传文件、参数、输入与检测结果。"""
    return (
        None,                                                  # model_state
        gr.update(value=None), gr.update(value=None),          # config_file / ckpt_file
        gr.update(value=default_device),                       # device_dd
        "尚未加载模型",                                          # load_status
        gr.update(value=0.2),                                # thrh_sl
        gr.update(value=None), gr.update(value=None),          # image_in / video_in
        gr.update(value=None), gr.update(value=None),          # npy_in / modality_img_in
        gr.update(value="npy 文件 (.npy/.npz)"),                # modality_type
        gr.update(value="", visible=False),                    # mm_video_tb
        gr.update(visible=False),                              # mm_col
        None, None,                                            # orig_out / result_out
        gr.update(visible=False),                              # mm_result_row
        gr.update(value=None), gr.update(value=None),          # mod_orig_out / mod_result_out
        gr.update(value=[]),                                   # table_out
        "",                                                    # stats_out
        None, None,                                            # video_out / download_out
    )


# ---------------------------------------------------------------------- #
# 界面
# ---------------------------------------------------------------------- #
def build_app(default_device: str = "cuda") -> gr.Blocks:
    with gr.Blocks(title="DEIM 可视化检测", css=CUSTOM_CSS) as demo:
        gr.HTML(
            """
            <div class="deim-banner">
                <h1>DEIM 可视化检测平台</h1>
                <p>支持目标检测 / 旋转框 OBB / 实例分割 / 多模态（RGB + 第二模态）——上传配置与权重即可开始推理</p>
            </div>
            """
        )

        model_state = gr.State(None)

        with gr.Row(equal_height=False):
            # ------------------------------------------------- 左栏：模型与参数
            with gr.Column(scale=2, min_width=380):
                with gr.Group(elem_classes=["deim-panel"]):
                    gr.Markdown("### 🧩 模型加载")
                    gr.Markdown(
                        "上传配置文件（.yml/.yaml）与权重文件（.pth，支持拖拽）。"
                        "多模态开放词汇配置如需 text cache，请确保项目内相对路径文件存在。"
                    )
                    config_file = gr.File(file_types=[".yml", ".yaml"], label="配置文件 (.yml/.yaml)")
                    ckpt_file = gr.File(file_types=[".pth"], label="权重文件 (.pth)")
                    device_dd = gr.Dropdown(
                        ["cuda", "cpu"], value=default_device if default_device in ("cuda", "cpu") else "cuda",
                        label="设备",
                    )
                    load_btn = gr.Button("加载模型", variant="primary", size="lg")
                    load_status = gr.Markdown("尚未加载模型")

                with gr.Group(elem_classes=["deim-panel"]):
                    gr.Markdown("### ⚙️ 推理参数")
                    thrh_sl = gr.Slider(0.05, 0.95, value=0.2, step=0.05, label="置信度阈值（DETR 系模型无 NMS）")

            # ------------------------------------------------- 右栏：输入
            with gr.Column(scale=3, min_width=480):
                with gr.Group(elem_classes=["deim-panel"]):
                    gr.Markdown("### 🖼️ 输入")
                    with gr.Row():
                        image_in = gr.Image(type="pil", label="RGB 图片")
                        video_in = gr.Video(label="视频（可选，优先处理图片）")
                    with gr.Column(visible=False) as mm_col:
                        gr.Markdown("**多模态第二模态输入（二选一）**：.npy/.npz 文件或灰度图片，尺寸须与 RGB 一致")
                        modality_type = gr.Radio(["npy 文件 (.npy/.npz)", "灰度图片"], value="npy 文件 (.npy/.npz)", label="第二模态类型")
                        with gr.Row():
                            npy_in = gr.File(file_types=[".npy", ".npz"], label="第二模态 .npy/.npz")
                            modality_img_in = gr.Image(type="pil", label="第二模态灰度图片")
                    mm_video_tb = gr.Textbox(visible=False, label="第二模态视频路径（多模态视频推理时填写）")

                with gr.Row():
                    detect_btn = gr.Button("🚀 开始检测", variant="primary", size="lg", scale=3)
                    reset_btn = gr.Button("🔄 重置", size="lg", scale=1)

        with gr.Accordion("📊 检测结果", open=True):
            with gr.Row():
                orig_out = gr.Image(label="RGB 原图")
                result_out = gr.Image(label="RGB 检测结果")
            with gr.Row(visible=False) as mm_result_row:
                mod_orig_out = gr.Image(label="第二模态原图")
                mod_result_out = gr.Image(label="第二模态检测结果")
            table_out = gr.Dataframe(headers=["类别", "置信度", "x1", "y1", "x2", "y2"], interactive=False, label="检测框列表")
            stats_out = gr.Markdown("")
            with gr.Row():
                video_out = gr.Video(label="结果视频")
                download_out = gr.File(label="下载结果（图片时为 PNG）", visible=True)

        # 事件绑定
        load_btn.click(
            on_load_model,
            inputs=[config_file, ckpt_file, device_dd],
            outputs=[load_status, model_state, mm_col, mm_video_tb],
        )

        detect_btn.click(
            on_detect,
            inputs=[model_state, image_in, video_in, npy_in, modality_img_in, modality_type, mm_video_tb, thrh_sl],
            outputs=[orig_out, result_out, mm_result_row, mod_orig_out, mod_result_out,
                     table_out, stats_out, video_out, download_out],
        ).then(
            _redeliver_modality,
            inputs=[model_state, mod_orig_out, mod_result_out],
            outputs=[mm_result_row, mod_orig_out, mod_result_out],
        )

        reset_outputs = [
            model_state, config_file, ckpt_file, device_dd, load_status,
            thrh_sl, image_in, video_in, npy_in, modality_img_in,
            modality_type, mm_video_tb, mm_col,
            orig_out, result_out, mm_result_row, mod_orig_out, mod_result_out,
            table_out, stats_out, video_out, download_out,
        ]
        reset_btn.click(
            lambda: on_reset(default_device),
            inputs=None,
            outputs=reset_outputs,
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="DEIM 可视化检测界面")
    parser.add_argument("--port", type=int, default=6001)
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE)
    args = parser.parse_args()

    demo = build_app(default_device=args.device)
    demo.queue(default_concurrency_limit=1).launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        allowed_paths=[str(TMP_DIR)],
    )


if __name__ == "__main__":
    main()
