# DEIM 可视化检测界面（Gradio）

基于 Gradio 6 的 DEIM / DFINE 目标检测可视化界面，支持四种任务：

| 任务 | 说明 | 预处理特点 |
|---|---|---|
| 目标检测 | 常规水平框检测 | 拉伸 Resize + ToTensor |
| 旋转框 OBB | 旋转四边形框（xywhr） | letterbox 等比例缩放 + resize_pad |
| 实例分割 | 检测框 + 实例 mask | 同检测，输出叠加 mask |
| 多模态 | RGB + 第二模态（.npy/.npz 或灰度图，含 OV 开放词汇配置） | RGB 拉伸 Resize；第二模态插值到输入尺寸 + min-max 归一化 |

## 启动

使用项目 conda 环境（PyTorch 2.8.0）：

```bash
conda run -p /root/code/conda/env/pytorch_2_8_0_py311 --no-capture-output python app/app.py
```

或直接激活环境后运行：

```bash
source /root/code/conda/bin/activate /root/code/conda/env/pytorch_2_8_0_py311
python app/app.py
```

启动参数：

```bash
python app/app.py [--port 6001] [--share] [--device cuda]
```

- `--port`：服务端口，默认 **6001**，浏览器访问 `http://127.0.0.1:6001`
- `--share`：生成公网共享链接（Gradio tunnel）
- `--device`：推理设备，默认 `cuda`（也可 `cuda:0` / `cpu`）

## 使用流程

1. **上传配置文件与权重文件**（左侧「模型加载」面板，支持拖拽）：
   - 配置文件：`.yml` / `.yaml`
   - 权重文件：`.pth`
   - 配置文件内部的相对路径引用（如内部 `yaml_path`、`text_cache_file`）按项目根目录解析，
     请从项目根目录启动 app；多模态开放词汇配置需确保项目内 text cache 文件存在
2. 点击 **加载模型**，状态区会显示识别到的任务类型（多模态显示为「图图多模态（目标检测/实例分割/旋转目标检测）」）、
   类别数、类别名、类别嵌入长度与文本提示（开放词汇模型，如 `4 类 × 768 维`）、输入尺寸、设备。
   任务类型完全由配置 + 权重自动识别（`SegPostProcessor`→实例分割、`OBBPostProcessor`→旋转目标检测、
   模型/内部 yaml 含多模态标记→图图多模态），加载多模态模型后第二模态输入区会自动弹出
3. 调整 **置信度阈值**（默认 0.2，与 tools/inference 脚本一致）。DETR 系模型本身无 NMS，界面不再提供 IOU/NMS 选项
4. 上传输入并点击 **开始检测**：
   - 检测 / 旋转框 / 分割：上传图片（`gr.Image`）或视频（`gr.Video`）
   - 多模态：上传 RGB 图片 + 第二模态（`.npy/.npz` 文件或灰度图片，二选一），
     第二模态原始宽高必须与 RGB 一致
5. 结果区展示：RGB 原图 vs RGB 检测结果对比、检测框表格（列随任务变化：xyxy 或 cx,cy,w,h,角度）、
   统计信息（对象数 / 类别数 / 耗时 / 平均置信度）、结果视频播放与文件下载。
   **多模态图片推理**时额外展示第二模态的原图与检测结果对比（npy 输入会按 min-max 归一化渲染成灰度图）
6. 点击 **🔄 重置**：一键清空已加载模型、上传的配置/权重/输入文件、推理参数与全部检测结果

## 多模态视频推理

多模态视频需额外提供第二模态：

- **第二模态视频**：在「第二模态视频路径」文本框填写视频路径，按帧序号逐帧配对（取灰度）
- **第二模态目录**：在 npy 文件框上传第二模态目录内任意一个文件，将按该目录配对
  （优先查找 `视频名_帧号.npy` 等命名，其次按目录内文件排序按索引配对）；
  找不到配对帧的帧会被跳过，结束后在统计中提示

## 常用配置 / 权重组合（示例）

下表为项目内现成文件，使用时需在界面中**手动上传**对应文件：

| 任务 | 配置文件 | 权重文件 |
|---|---|---|
| 检测 | `configs_easy/deim.yml` | `outputs/dfine/best_stg2.pth` |
| 旋转框 | `configs_easy/deim-obb.yml` | `outputs_tests/dfine_obb/best_stg1.pth` |
| 分割 | `configs_easy/deim-seg.yml` | `outputs_tests/dfine_seg/best_stg1.pth` |
| 多模态 | `configs_easy/dfine-mm-ov.yml` | `outputs_tests/dfine_mm_ov/best_stg1.pth` |

## 常见问题

- **加载模型很慢**：模型构建 + 权重加载本身耗时较长，加载完成前请勿点击检测
- **多模态报错「尺寸不一致」**：第二模态原始宽高必须与 RGB 图片完全一致
- **视频输出黑屏**：容器缺少 H.264 编码器时自动回退 mp4v；如仍失败请检查 OpenCV 安装
- **`configs_easy/dfine-mm-ov.yml` 加载报错 `text_embedding/tips_v2_text_cache.pth` 不存在**：
  该配置引用的 text cache 文件不在仓库中，属配置本身问题；请改用 `tools/tests/dfine-mm-ov.yml`
  （引用 `tips_v2_FLIR_text_cache.pth`，FLIR 数据可用），或改用手填其他 `*mm*-ov.yml` 配置

## 覆盖一致性测试

`tests/app/test_inferencer_vs_tools.py` 对比 app 推理引擎与 `tools/inference` 各任务脚本
（detect / obb / segment / mutilmodality 的 torch_inf.py）在同一阈值下的输出，
数据用 `app/app_test_model/` 的 9 个任务样例（含各自配置、权重、图片/第二模态）：

```bash
python tests/app/test_inferencer_vs_tools.py            # 全部 9 个任务
python tests/app/test_inferencer_vs_tools.py --tasks obb,detect-mm --thrh 0.3
```

判定口径与脚本一致：仅按置信度阈值过滤（DETR 系模型无 NMS），
两边检测数量、类别、框坐标、置信度须一一匹配。
