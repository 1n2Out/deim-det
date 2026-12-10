# PROJECT_CONTEXT.md

## 1. 项目概览

本节帮助接手的 AI 先判断项目定位和当前工作区状态，再选择要阅读的实现。本文依据 **2026-10-17 的本地源码、配置、测试及说明文档**整理；配置与接口变化后应同步更新本文，具体行为以当前源码为准。BRISC 主线配置已于 2026-12-08 按当前研究目标同步精简。

### 项目定位与背景

- 本项目是 **DEIM / D-FINE 系列目标检测研究与实验框架**，使用 PyTorch 训练 DETR 类模型。根目录 `README.md` 保留上游 DEIM 介绍；`UserGuide.md`、`UserGuide-Easy.md`、`UpdateLog.md` 和大量扩展源码体现了本工作区的二次开发范围。
- 核心能力包括水平框检测、实例分割、旋转框检测（OBB）、图图多模态、图文类别特征融合，以及蒸馏、结构化剪枝、模型导出和可视化推理；也包含 RT-DETRv2、DINOv3 / DEIMv2 等配置与实现分支。
- 用户已明确当前科研任务为：**使用 DEIM 开展 BRISC2025 脑肿瘤多类别目标检测**。类别固定为 `0=glioma（胶质瘤）`、`1=meningioma（脑膜瘤）`、`2=pituitary（垂体瘤）`，`no_tumor` 为无框负样本；后续训练、评估与可视化须保留类别，不合并成单一 `tumor` 类。推理框按类别显示红、绿、蓝和类别名称。三项模块命名已确认为 MS-HG Block、MS-C2f、ESCUB（消融配置见下文）；当前基线确认为 DEIM-D-FINE-N（HGNetv2-B0）；论文题目和实验结论仍未确认；三类标签不应被擅自解释为良恶性或分级标签。
- 这是以文件配置和脚本为中心的研究工程。可视化应用是 Gradio；未发现业务数据库、独立 REST 后端或账号权限系统。`OV` 路径使用文本编码器产生的类别特征，不等同于聊天 LLM 服务，也不能仅凭名称认定已完成开放类别泛化实验。

### 接手时的最短阅读路径

1. 先取得本次任务实际使用的 **训练配置、其引用的模型图 YAML、数据路径和权重**；未指定时，`configs_easy/dfine.yml` 可用来理解结构，但不是可直接运行的本机实验配置。
2. 阅读 `train.py` → `engine/core/yaml_config.py` → `engine/solver/det_solver.py`，理解配置如何创建组件、训练如何调度。
3. 根据配置中的 `model` 分流：`DEIM` 看 `engine/deim/deim.py`；`DEIM_MG` / `OVDEIM_MG` 看 `engine/extre_module/tasks.py` 及 `yaml_path` 指向的图结构文件。
4. 修改模型后沿着 dataset / transforms → model → criterion / matcher → postprocessor / evaluator 检查接口，并选择第 2 节对应测试。
5. 需要教程时优先看 `UserGuide-Easy.md` 与本地 `docs/` 专题文档；上游 README 中部分工具路径已经不适用于本工作区。

### 当前工作区事实

- 本地 `dataset/{train,val,test}/annotations/data.json` 分别含 **70 / 10 / 20 张图像记录、100 / 16 / 26 个实例**；类别均为 `id=0, name=ship`，对应 `classes.txt` 为 `ship`。这些是标注文件统计，不能据此推断当前论文只研究船舶检测。
- 当前脑肿瘤研究数据存放在工作区的 `datasets/det/brisc2025_detection/`，从 DEIM 项目根目录使用 `../datasets/det/brisc2025_detection/`。这是独立转换的三类 COCO 检测数据。项目旧目录保留版本化标注和审计文件，本机的图像链接供历史实验配置使用。推荐 train/val/test 图像数为 **4491/500/1000**，框数为 **3531/393/860**；原始 BRISC 目录未改动。当前训练主入口为 `configs/brisc2025/deim_brisc2025.yml`，采用对象式 DEIM-D-FINE-N/B0，三个创新模块默认全开，直接在该文件切换三个开关开展基线及消融（全关为基线）；轮数、batch size、学习率、阶段分界及输出目录等常用参数均在同一文件调整。独立消融配置已移除；`deim_brisc2025_test.yml` 继承主入口的模块组合与输出目录，仅将评估集切到 test。固定模型和训练策略复用 `configs/deim/deim_hgnetv2_n_custom.yml`，训练与测试共享同一 N 基线，已移除旧 easy/S 模型引用；切换说明见 `docs/MS模块消融实验.md`。划分、阈值提框、重复图像处理和完整性验证见数据集 `README.md`、`conversion_report.json`、`validation_report.json`。
- `configs_easy/dfine.yml` 和 `deim.yml` 实际默认引用 **VisDrone 外部 Linux 路径、10 类、D-FINE-S 模型图**；`configs/dataset/custom_detection.yml` 虽是 1 类，也引用外部 Linux 路径，并未自动连接本地 ship 数据。
- `weight/hgnetv2/` 有 `PPHGNetV2_B0_stage1.pth` 和 `PPHGNetV2_B0_stage1_MG.pth`；本次未反序列化或验证这些权重。
- 当前未见 `outputs/`、`text_embedding/`、`app/app_test_model/`；`个人科研文件夹/` 当前为空。文档中的训练结果、文本缓存、应用测试资产示例不代表本地已有对应文件。
- 当前目录没有 `.git`，`git status` 报非 Git 仓库；未发现适用的 `AGENTS.md` / `CLAUDE.md`。不要假设此副本具备提交历史或可用的 Git 回滚点。

### 主要入口

| 用途 | 入口 |
|---|---|
| 训练 / 续训 / 验证 | `train.py`，最终分派到 `TASKS['detection'] = DetSolver` |
| 按配置顺序运行多组实验 | `train_auto.py`，支持 `--dry-run`、`--stop-on-fail` |
| 蒸馏 / 剪枝 | `distill.py` / `compress.py` |
| 部署导出 | 根目录 `export.py`；底层在 `engine/extre_module/export.py` |
| 图片 / 视频推理 | `tools/inference/{detect,segment,obb,mutilmodality}/torch_inf.py`；detect / segment 还提供 ONNX、TensorRT 脚本 |
| 可视化应用 | `app/app.py` → `app/inferencer.py` |
| 训练配置 / 模型图 | `configs_easy/*.yml`、`configs/**/*.yml` / `configs/ultralytics-yaml/**/*.yaml`、`configs/mutilmodality/yaml/*.yaml` |

## 2. 技术栈与运行验证

本节区分项目声明的运行环境、实际存在的验证入口和本次执行情况。以下命令均应在项目根目录运行；涉及模型的命令须先在合适的 Python 环境中准备数据、配置和权重。

### 技术栈与依赖

- 核心：Python、PyTorch、torchvision、YAML 注册配置、NumPy / Pillow / OpenCV、SciPy Hungarian assignment，支持 CUDA、分布式训练、AMP、EMA。
- 当前 `UserGuide.md` 给出的环境是 **Python 3.11、torch 2.8.0、torchvision 0.23.0、CUDA 12.9 wheel**。根 README 的 Python 3.11.9 是上游说明；实际环境应结合要用的扩展算子确认。
- `requirements.txt` 包含 `timm==1.0.27`、`transformers==5.3.0`、`gradio==6.9.0`、TensorBoard、SwanLab、TIDE、calflops / thop、COCO 相关依赖等，**未列出 torch / torchvision 或 pytest**，不是完整锁文件。
- 评估实现导入 **`pycocoeval`**，例如 `engine/data/dataset/coco_eval.py`、`engine/solver/det_engine.py` 中的 `pycocoeval.yoloeval`；它与 requirements 中的 `pycocotools` 不能直接视为同一依赖。`export.py` 有部分 COCO 导入兼容处理，不能据此认定训练评估依赖已满足。完整评估包的安装来源未确认。
- 可选部署依赖：ONNX、ONNX Runtime、TensorRT、PyCUDA、onnxslim 等；`tools/benchmark/requirements.txt` 只覆盖部分部署 / 基准需求。
- `compile_module/` 是自定义算子及相关源码，例如 DCNv3、DCNv4、selective scan、SFS deformable attention、rational KAT、CUTLASS；按选用模块处理编译需求，不存在整个项目统一必跑的编译命令。

### 安装与常用入口

`UserGuide.md` 中的环境准备命令如下。本次仅记录，没有执行安装：

```text
conda create -n pytorch_2_8_0_py311 python=3.11
conda activate pytorch_2_8_0_py311
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
python check_torch_gpu.py
```

下面训练示例以 `configs_easy/dfine.yml` 为入口，**先修改其中的数据路径、类别数和输出目录**。`--resume/-r` 恢复训练状态，`--tuning/-t` 加载模型用于微调，两者互斥：

```text
python train.py -c configs_easy/dfine.yml --seed 0
python train.py -c configs_easy/dfine.yml -r outputs/dfine/last.pth
python train.py -c configs_easy/dfine.yml -t path/to/model.pth
python train.py -c configs_easy/dfine.yml --test-only -r path/to/model.pth
python train_auto.py -c configs_easy/dfine.yml configs_easy/deim.yml --dry-run --seed 0
python app/app.py --port 6001 --device cuda
```

- `-u key=value nested.key=value` 支持覆盖 YAML；例如 `-u epoches=100` 语法有效，但缩短训练还需同步阶段参数，见第 6 节。
- 多卡入口来自 README / UserGuide：`torchrun --nproc_per_node=4 train.py -c <配置> --seed 0`；`total_batch_size` 必须能被进程数整除。
- 当前 shell 是 PowerShell，Linux 的 `CUDA_VISIBLE_DEVICES=0 python ...` 写法不适用；可使用 `$env:CUDA_VISIBLE_DEVICES='0'` 后再运行命令。默认 Python 与项目环境应分别确认。
- `app/app.py` 默认监听 `0.0.0.0:6001`，`--share` 可创建 Gradio 共享链接；应用推理逻辑在 `Inferencer`，不在 Gradio 控件回调中实现。

配置辅助工具的真实入口：

```text
python tools/utils/show_yml_param.py -c configs_easy/dfine.yml --full
python tools/utils/compare_yml.py configs_easy/dfine.yml configs_easy/deim.yml
```

它们导入 `engine.core`，也可能受框架依赖影响；不能假设只安装 PyYAML 即可运行。`tools/utils/export_flat_yml.py` 可展开配置继承，`tools/utils/generate_afss_yml.py` 可生成 AFSS 配置，均会写文件，使用前查看参数和输出位置。

### 验证方式与测试导航

`tests/` 主要是 pytest 测试，使用函数式断言、fixture、参数化和部分 stub。未发现项目级 pytest 配置、统一 CI、Lint、类型检查或全工程构建入口；不要把这些检查写成已经存在的流程。

| 修改范围 | 优先验证的真实测试入口 |
|---|---|
| 批量训练 / 训练参数 | `tests/test_train_auto.py`、`tests/test_train_swanlab_args.py` |
| 调度、续训、AMP、记录 | `tests/engine/solver/`、`tests/engine/optim/`；含 resume、AMP fallback、metric LR reducer、baseline log、SwanLab 测试 |
| 数据类别与缓存 | `tests/engine/data/test_coco_num_classes_validation.py`、`test_coco_cache.py` |
| 增强、多模态、尺寸恢复 | `tests/engine/data/` 的 multimodal / obb / resize_pad 测试、`tests/engine/deim/test_postprocessor_resize_pad.py` |
| 图结构解析 / 新模块 | `tests/engine/extre_module/test_tasks_parse_module.py` 及对应模块测试 |
| Matcher / 损失 / 训练辅助组 | `tests/engine/deim/test_matcher.py`、`test_criterion_iou_types.py`、`test_rtdetrv3_supervision.py`、`test_o2m_c.py`、`test_rtdetrv3_deploy.py` |
| OBB | `tests/engine/obbdeim/`、`tests/engine/data/test_obb_*.py` |
| 文本类别特征 | `tests/engine/ovdeim/`、`tests/ovdeim/`、`tests/tools/test_build_*_text_cache.py` |
| AFSS | `tests/afss/`，覆盖 controller、dataset、sampler、solver、分割与状态恢复等 |
| 导出 / 运行时输入输出 | `tests/test_export_contract.py`、`tests/test_export_engine_profiles.py`、`tests/solver/` |
| 剪枝 | `tests/engine/prune/` |
| 应用与脚本推理一致性 | `tests/app/test_inferencer_vs_tools.py` 是独立 CLI 对比脚本，需额外样例配置、权重、图像 / 第二模态 |

可按修改范围运行，例如：

```text
python -m pytest -q tests/test_train_auto.py
python -m pytest -q tests/engine/data/test_coco_num_classes_validation.py
python -m pytest -q tests/engine/extre_module/test_tasks_parse_module.py
python -m pytest -q tests/test_export_contract.py tests/solver/
python tests/app/test_inferencer_vs_tools.py --tasks obb,detect-mm --thrh 0.3
```

本次验证记录：

- 默认 `python` 解析到 `D:\Dev_Env\Anaconda\python.exe`，版本 **3.14.6**；通过模块发现检查确认其中有 pytest / PyYAML，未发现 torch、torchvision、pycocoeval、pycocotools。这只说明本次默认解释器，不代表机器没有其他已配置环境。
- 已执行 `python -B -m pytest -q -p no:cacheprovider tests/test_train_auto.py`：**6 passed**。
- 已执行上面的 `train_auto.py --dry-run`：成功生成两条顺序训练命令，未启动训练。
- 未运行模型训练、推理、导出、CUDA 算子编译或全量测试；这些能力的本机可运行性未确认。应用一致性测试的 `app/app_test_model/` 资产当前缺失。

## 3. 代码导航

本节按修改意图定位实现，避免接手者遍历大量实验模块。先沿实际配置确定启用的分支，再阅读对应源码和测试；目录内存在某个模块不代表当前模型使用了它。

| 修改意图 | 优先查看 | 说明 |
|---|---|---|
| BRISC 多类别检测数据、转换与可视化约定 | `tools/dataset/convert_brisc_to_coco.py`、`../datasets/det/brisc2025_detection/README.md`、`configs/dataset/brisc2025_detection.yml`、`configs/brisc2025/` | 保留三类 category_id；胶质瘤红框、脑膜瘤绿框、垂体瘤蓝框。转换测试为 `tests/tools/dataset/test_convert_brisc_to_coco.py`；每张阳性图像当前只有一个由完整语义掩膜生成的框，不能据此假定已标注同图多种肿瘤或独立多病灶实例 |
| 训练入口、CLI 参数优先级 | `train.py::main/build_arg_parser`、`train_auto.py` | 后者以子进程顺序运行前者，并转发公共参数 |
| YAML 继承、组件注册、共享参数 | `engine/core/{yaml_utils,yaml_config,workspace,_config}.py`、`engine/__init__.py` | `__include__`、`@register`、`create`、`__inject__`、`__share__`；import 会触发注册 |
| 调整一次实验的数据、优化器、训练策略 | `configs_easy/dfine.yml`、`deim.yml`；原始方案看 `configs/dfine/`、`configs/deim/` 和 `configs/base/` | easy 文件同时给出训练组件，并另引模型图；DEIM / D-FINE 的差别也体现在增强与 MAL / VFL 等训练配置 |
| 替换主干 | `engine/backbone/hgnetv2.py`、`dinov3.py`、`dinov3_adapter.py`、对应模型图 | 原始对象式配置与图结构 YAML 使用的预训练权重键名可能不同 |
| 修改特征融合 / neck | `engine/deim/hybrid_encoder.py`；图方案看模型 YAML 的 `encoder` 及 `engine/extre_module/tasks.py` | 原始方案是完整 HybridEncoder；图方案逐层拼装，不能只改原始类就假设两条路径都生效 |
| 三项科研模块与消融 | `engine/backbone/hgnetv2.py::MS_HGBlock`、`engine/deim/research_modules.py::{MSC2f,ESCUB}`、`configs/brisc2025/deim_brisc2025.yml` | 用户命名 MS-HG Block / MS-C2f / ESCUB；开关分别为 `HGNetv2.use_ms_hg`、`HybridEncoder.use_ms_c2f`、`HybridEncoder.use_escub`；唯一训练入口默认全 true，全关为基线，任意组合用于消融；测试为 `tests/test_research_ablation.py`，尚未完成实际科研训练 |
| 在 YAML 中接入新模块 | `engine/extre_module/custom_nn/`、其 `__init__.py`、`tasks.py::parse_module/parse_model` | 需导出类名并处理通道、参数与输出形状；图语法是 `[from, module, args]`，不是标准 Ultralytics 四字段层定义 |
| 查询已有改进模块 | `ModuleList.md`、`engine/extre_module/module_images/`、`configs/ultralytics-yaml/cfg-improve/` | 索引和结构图用于定位；模块名、路径、论文表述仍需与实际源码核对 |
| 普通检测模型前向 / decoder | `engine/deim/deim.py`、`dfine_decoder.py`、`rtdetrv2_decoder.py`、`deimv2_decoder.py`；图模型入口在 `engine/extre_module/tasks.py` | 常规主链为 backbone → encoder → decoder；输出是预测字典 |
| Query 选择、DQS / DQ | `engine/deim/dqs_dfine_decoder.py`、`dq_dfine_decoder.py`、`engine/obbdeim/dqs_decoder.py` | OBB 的方法差异见 `docs/DQS-OBB_方法差异与论文写作说明.md` |
| 修改匹配或分类 / 定位损失 | `engine/deim/matcher.py`、`deim_criterion.py`、`box_ops.py`、`denoising.py` | 代价、实际 loss、配置中的 `losses` / `weight_dict` 必须一起检查 |
| 加入 RT-DETRv3 训练辅助监督 | `engine/deim/o2m_c.py`、`rtdetrv3_supervision.py`、decoder / criterion；`configs/rtdetrv3/` | `docs/RTDETRV3-训练策略流程.md` 区分 O2M-C、MGSA、O2M-T 以及当前实现与论文的差别 |
| 改变训练循环、续训或早停 | `engine/solver/_solver.py`、`det_solver.py`、`det_engine.py`、`baseline_log_monitor.py` | BaseSolver 创建状态；DetSolver 编排 epoch / checkpoint / AFSS；det_engine 执行 batch 与评估 |
| 学习率、精度策略与 EMA | `engine/optim/{lr_scheduler,amp,ema,warmup}.py`、`det_solver.py` | 注意实际键名 `lrsheduler`；FlatCosine、指标降 LR、AMP 回退有额外状态逻辑 |
| 水平框 / 分割数据与增强 | `engine/data/dataset/coco_dataset.py`、`engine/data/transforms/{container,_transforms,mosaic}.py`、`engine/data/dataloader.py` | COCO 解析、RAM 缓存、按 epoch 切换增强、MixUp / CopyBlend / 多尺度 |
| 实例分割 head / 匹配 / 后处理 | `engine/deim/dfine_decoder_seg.py`、`dqs_dfine_decoder_seg.py`、`deim_criterion.py`、`matcher.py`、`postprocessor.py::SegPostProcessor` | `configs_easy/*seg*.yml`、`configs/segment/`；mask assignment 说明在 `docs/matcher_seg_assignment.md` |
| 旋转框检测 | `engine/data/dataset/obb_dataset.py`、`engine/data/transforms/obb_transforms.py`、`engine/obbdeim/` | 对应 `configs_easy/*obb*.yml`、`configs/obb/`；流程与公式见 `docs/OBBDEIM_流程与公式说明.md` |
| RGB + 第二图像模态 | `engine/data/dataset/multimodal_coco_dataset.py`、`multimodal_obb_dataset.py`、multimodal transforms、`BatchMultimodalCollateFunction`、`engine/solver/sample_adapter.py` | 配置目录名实际拼作 `mutilmodality`；dict 中的第二模态键仍叫 `npy`，也可来自图像 |
| 文本类别特征 / 文本模板 | `engine/ovdeim/`、`tasks.py::OVDEIM_MG`、`engine/data/transforms/ov_transforms.py`、`engine/misc/ov_text_cache.py`、`tools/ov/` | 缓存构建与类别读取见 `category_loader.py`；专题是 `docs/Semantic-Aware Closed-Vocab Detection.md` |
| 自适应训练样本选择 AFSS | `engine/solver/afss.py`、`det_solver.py`、`engine/data/dataset/afss_dataset.py`、`engine/data/afss_sampler.py` | 生成工具 `tools/utils/generate_afss_yml.py`；说明 `docs/AFSS_YML_扩展示例说明.md` |
| 知识蒸馏 | `distill.py`、`DetSolver.distill`、`engine/extre_module/distill_utils.py`、`configs/distill/` | 学生 / 教师分别加载配置与权重，可做特征或逻辑蒸馏 |
| 结构化剪枝与剪枝权重加载 | `compress.py`、`DetSolver.compress`、`engine/prune/{deim_pruner,checkpoint}.py`、`engine/prune/torch_pruning/` | 内置 Torch-Pruning；剪枝后携带完整架构，细节见 `docs/compress_pruning_使用教程.md` |
| 导出 / ONNX / TensorRT 验证 | `export.py`、`engine/extre_module/export.py`、`DetSolver.val_pt_onnx_engine`、`det_engine.py::build_runtime_input_feed/parse_runtime_outputs` | 输入输出名称是共同协议；不能只按 tuple 位置或任务名猜测运行时布局 |
| 修改推理应用或可视化 | `app/app.py`、`app/inferencer.py`、`tools/inference/`、`heatmap.py`、`featuremap.py` | 应用层与 CLI 有分别的预处理入口，需要做一致性验证 |
| 日志、性能分析、论文图表 | `engine/logger_module/`、`engine/misc/`、`tools/benchmark/get_info.py`、`tools/visualization/` | `plot_coco_eval_bbox.py` 读 JSON 行日志；雷达图、热力图等有对应 `docs/` 教程 |

## 4. 核心业务流程

本节把最常改动的五条链路串起来。这里的“输入 / 输出”指脚本、数据集或模型调用，不预设 HTTP 请求或外部服务。

### 流程一：配置驱动的训练与续训

1. `train.py` 解析参数、初始化分布式环境，调用 `yaml_utils.parse_cli` 解析 `-u`，再用非 `None` 的 CLI 参数覆盖它，交给 `YAMLConfig`。
2. `load_config` 按顺序递归展开 `__include__`，再以当前文件覆盖继承项；字典递归合并，列表等值整体替换。`YAMLConfig` 通过懒加载属性调用 `create` 构造组件。
3. 模型有两条构造链：对象式 `DEIM` 通过 `__inject__` 接收 backbone / encoder / decoder；`DEIM_MG` / `OVDEIM_MG` 读取 `yaml_path`，`parse_model` 记录全局层号、`from`、需缓存的特征和 decoder 通道信息。
4. `TASKS` 创建 `DetSolver`。`BaseSolver.train` 配置设备、模型、criterion、postprocessor、EMA、优化器和 loader；微调权重在 EMA 创建前加载，续训状态在训练组件就绪后加载。
5. `DetSolver.fit` 管理 epoch、增强阶段、学习率、可选 AFSS / SwanLab / baseline monitor；`det_engine.train_one_epoch` 负责前向、matcher / criterion、反向和优化器更新。batch 数据通常是 `(samples, targets)`。
6. 每轮使用 EMA 模型（若启用）或当前模型评估。按任务调用 postprocessor / evaluator，写 `args.json`、JSON 行格式 `log.txt`、`last.pth`、阶段最佳权重和配置指定的其他产物；SwanLab 仅在启用时介入。
7. 相关验证：`tests/engine/solver/`、`tests/engine/optim/`、`tests/engine/deim/`。续训需保留训练状态，不能直接替换成仅加载参数的微调路径。

### 流程二：旋转框数据到 OBB 评估

1. `configs_easy/dfine-obb.yml` 等配置仍以 `task: detection` 进入 `DetSolver`，但 dataset / decoder / criterion / postprocessor / evaluator 全部使用 OBB 对应组件。
2. `OBBDetection` 读取 YOLO-OBB 标签：`class x1 y1 x2 y2 x3 y3 x4 y4`，默认是归一化四边形；类名来自 `data_yaml` 或 `names`。
3. OBB transforms 在多边形层面旋转、翻转、缩放并过滤无效目标，`ConvertOBBBoxes` 转成中心、宽高、角度；归一化时前四项按图像宽高处理，角度按 `angle_factor` 处理。
4. `engine/obbdeim/decoder.py` 或 DQS 分支产生五维框。`OBBHungarianMatcher`、`OBBDEIMCriterion` 使用旋转框几何与 ProbIoU 等监督，不能复用普通四维框的 GIoU 语义。
5. `OBBPostProcessor` 恢复原图像素尺度与角度；`OBBEvaluator` 计算旋转框指标。单模态 OBB 应用 / CLI 推理还有 letterbox 与 `resize_pad` 元数据恢复链，应单独检查。
6. 数据在本地标签与权重文件间读写，无必需外部 API。相关验证：`tests/engine/obbdeim/`、OBB dataset / transforms 测试、`tests/tools/inference/test_obb_torch_inf.py`。

### 流程三：图图多模态与可选文本类别融合

1. `MultimodalCocoDetection` / `MultimodalOBBDetection` 按图像配对第二模态；数据源可为二维 `.npy/.npz` 或单通道图像，统一返回 `{'rgb': ..., 'npy': ...}` 和 target。
2. multimodal transforms 同步几何增强，颜色增强按实现限定在 RGB；`NormalizeNPYMinMax` 处理第二模态数值范围。`BatchMultimodalCollateFunction` 组织两个分支并同步 batch 尺寸变化。
3. `sample_adapter.select_model_input_for_model` 判断模型是否包含 `GetRGBModalityTensor` / `GetNPYModalityTensor`：对应双分支图模型接收完整 dict，普通模型可从中选择 RGB。之后由图 YAML 指定融合位置。
4. 可选 OV 分支先用 `tools/ov/build_*_text_cache.py` 离线生成类别文本特征。训练增强 `RandomLoadTexts` 选择文本并重排标签，`LookupTextFeats` 按文本取向量；`OVDEIM_MG` 优先读 targets 中的特征，否则使用模型加载的缓存。
5. `TextAdapter` 将文本特征投影到图像特征维度，交给文本引导模块和 OV decoder；后续按检测 / 分割 / OBB 任务计算损失与后处理。推理缓存的类别顺序就是解释输出类别的重要依据。
6. 文本编码器权重与 tokenizer 是可选离线资产；常规训练 / 推理消费缓存，无聊天 LLM 调用。相关验证：multimodal 数据测试、`tests/engine/ovdeim/`、`tests/tools/test_build_*_text_cache.py`、多模态推理测试。

### 流程四：验证、可视化推理与部署导出

1. PyTorch 验证入口为 `train.py --test-only -r ...` → `DetSolver.val` → 模型 `deploy()` → `evaluate`。应用 / CLI 则加载配置与权重，组合部署模型与部署 postprocessor，处理图片或视频并保存展示结果。
2. 普通检测由 `PostProcessor` 将归一化 `cxcywh` 转成原图 `xyxy`；分割附加 masks；OBB 输出像素尺度 `xywhr`。DETR 路径按 top-k 和阈值选结果，常规推理不添加 NMS。
3. 根目录 `export.py` 的 `ExportModel` 将模型与后处理一起导出。单图输入名为 `images, orig_target_sizes`；多模态为 `rgb, npy, orig_target_sizes`；输出为 `labels, boxes, scores`，分割再附加 `masks`。
4. 根据 `--format onnx/engine` 生成文件；代码有 ONNX 检查、可选简化以及 TensorRT 精度 / 校准处理。导出依赖和校准数据需要另行准备，导出成功不能替代运行时精度验证。
5. `train.py --test-only -p ...` 进入 `val_pt_onnx_engine`；运行时按输入名构建 feed、按输出名解析，再走 evaluator。app 与 CLI 预处理一致性由独立对比脚本验证。
6. 关键文件：`export.py`、`engine/deim/postprocessor.py`、`engine/obbdeim/postprocessor.py`、`engine/solver/det_engine.py`、`app/inferencer.py`。相关验证：导出 contract、`tests/solver/` 和应用一致性测试；真实导出还需对应运行库与设备。

### 流程五：AFSS 自适应训练样本选择

1. 使用 `configs/afss_training/` 或生成工具产生的扩展配置：训练 dataset 包成 `AFSSDataset`，另外提供 `afss_update_dataloader` 和 `AFSS` 参数块。
2. `DetSolver._build_afss` 按底层训练集总样本数初始化 `AFSSController.states`；续训时恢复 `afss_state`。
3. 每个 epoch 开始，controller 选择底层样本索引，wrapper 切换 active subset；分布式路径由 `AFSSDistributedSampler` 根据当前子集采样。
4. 满足 warmup / refresh 周期后，`_refresh_afss_scores` 使用 EMA 或当前模型遍历更新 loader，按原始 `target['idx']` 汇总 box precision / recall，分割还计算 mask precision / recall。
5. controller 用这些指标划分 easy / moderate / hard，影响后续抽样与复查；状态随 checkpoint 保存，开启 `dump_refresh_json` 时另写 refresh JSON。
6. AFSS 是本地训练内的调度逻辑，无独立任务队列。更新 loader 与底层训练集的样本索引必须一一对应。关键验证在 `tests/afss/`；当前 ship 数据上的实际加速 / 精度收益未确认。

## 5. 核心数据与外部依赖

本节记录跨模块传递的数据协议，以及实验复现所需的文件资产。改动字段、顺序、尺度或标签空间时，应追踪其全部消费者。

### 核心数据协议

| 对象 | 结构与语义 | 定义 / 主要读写位置 |
|---|---|---|
| 有效训练配置 | 顶层 `task/model/criterion/postprocessor/evaluator`、loader、优化器、`epoches`；继承和 CLI 覆盖后才是实际值 | `engine/core/yaml_utils.py`、`YAMLConfig`；训练写 `args.json` |
| 图结构 YAML | `backbone/encoder/decoder`；层为 `[from, module, args]`，层号跨 backbone / encoder 连续编号，decoder 引用中间特征 | `engine/extre_module/tasks.py`；`configs/ultralytics-yaml/`、`configs/mutilmodality/yaml/` |
| COCO 标注与 targets | JSON 的 `images/annotations/categories`；bbox 原始为像素 `xywh`。训练 target 常含 `labels/boxes/image_id/area/iscrowd/orig_size/idx`，分割带 masks | `coco_dataset.py`、transforms、collate、criterion / evaluator；常规训练最终 boxes 是归一化 `cxcywh` |
| OBB targets | 原始 `obb_polygons: [N,8]`；转换后 `boxes: [N,5]`，含中心宽高与角度，保留图像尺寸 | `obb_dataset.py`、`obb_transforms.py`、`engine/obbdeim/` |
| batch samples | 单模态为 `[B,3,H,W]`；多模态为 `rgb: [B,3,H,W]` 与 `npy: [B,1,H,W]` 的 dict | dataset → `engine/data/dataloader.py` → `sample_adapter.py` → model |
| 模型预测字典 | 至少 `pred_logits: [B,Q,C]`、`pred_boxes: [B,Q,4或5]`；分支可增加 `pred_masks`、auxiliary、denoising、MGSA / O2M 输出 | 各 decoder 生成；criterion / matcher、postprocessor 消费 |
| 文本缓存 `.pth` | 必须有 `text_feats/prompts/categories/prompt_template`；通常特征为 `[C,text_dim]`，类别名称、顺序、维度必须与训练 / 推理一致 | `tools/ov/` 生成，`engine/misc/ov_text_cache.py` 校验，dataset / `OVDEIM_MG` 读取 |
| checkpoint | 基础状态含 `model`、可用的 `ema.module`、优化器 / 调度器、`last_epoch`、类别 `name` 等；扩展保存 best-stat、AFSS、SwanLab 等状态 | `BaseSolver.state_dict/load_state_dict`、`DetSolver`；通用模型加载优先 EMA |
| 剪枝 checkpoint | 额外包含完整 `prune_model: nn.Module`，不能只按原 YAML 重建并加载 state_dict | `engine/prune/checkpoint.py`，compress / 推理 / 导出读取 |
| 训练日志 | `log.txt` 每行一个 JSON 对象，含 epoch、train/test 指标；如 `test_coco_eval_bbox` 是指标数组 | `DetSolver.fit` 写入，baseline monitor 与曲线脚本读取 |

**尺寸顺序是现有协议的一部分：**配置中的 `eval_spatial_size`、导出参数 `--img-size` 使用 `[H,W]`，而 dataset 的 `orig_size` 及部署输入 `orig_target_sizes` 使用 `[W,H]`。`resize_pad` 还携带 padding / 处理后尺寸；不要全局套用 torchvision 常见的 `[H,W]` 假设。

### 外部依赖与资产边界

- 数据：训练主要读本地图片、COCO JSON、YOLO-OBB 标签和配对模态文件；配置中的 VisDrone、FLIR、DroneVehicle、UAV-ROD 等路径是实验示例，完整数据不随当前副本提供。
- 模型资产：HGNetv2 等预训练权重、文本编码器 / tokenizer、离线文本缓存、实验 checkpoint；启用 pretrained 或运行缓存构建工具时，部分库可能访问模型下载源。具体训练任务应明确使用本地资产还是允许下载。
- 可选服务：SwanLab 的 cloud / offline 等模式用于实验记录；Gradio `--share` 用于共享应用；其余以本地训练 / 推理为主。未发现核心流程必需的第三方业务 API。
- LLM / Prompt：发现的是类别文本编码与 `prompt_template`，未确认聊天 LLM、RAG、Agent 或远程大模型 API 集成。
- 数据库 / 认证 / 队列：未发现对应业务集成。PyTorch DataLoader / 分布式进程和 `train_auto.py` 的顺序子进程不应记作 Celery 等任务队列。
- 本地存储：`.gitignore` 排除 `*.pth/*.pt/*.onnx/*.engine`、`outputs/`、`outputs_tests/`、`text_embedding/`、文本编码器权重与部分临时工具等。**缺少被忽略的资产不能直接判定为源码损坏**。

## 6. 修改规则与禁区

本节记录源码和测试能够支持的项目特有约束，用于防止局部修改破坏整条实验链。这里的“先确认”是核对研究目标、配置和接口，不代表所有改动都要额外申请用户批准。

### 修改规则

1. **先确认真实启用的构建分支。**`DEIM` 与 `DEIM_MG` 的 encoder 构造不同；改 `HybridEncoder` 不保证图模型生效。`configs_easy/dfine.yml` 当前指向 `dfine-s.yaml`，不能按文件所在目录猜成 N 模型。（依据：两种模型类和实际配置。）
2. **新增图模块要同时处理导入、parser、通道与索引。**核对 `custom_nn/__init__.py`、`tasks.py::parse_module` 的参数注入 / 通道推导、YAML `from` 引用和 decoder `feat_channels/feat_strides/num_levels`；多输出模块还需索引适配。（依据：`parse_model`、`test_tasks_parse_module.py`。）
3. **检查最终配置，不只看单个 YAML。**`__include__` 相对所属配置解析；`yaml_path`、`text_cache_file` 等普通相对路径按实际打开方式解析，现有工作流依赖项目根目录。CLI 的非 `None` 值在 `-u` 后合入，部分布尔参数默认 `False` 也会参与覆盖。（依据：`train.py`、`yaml_utils.py`、`tasks.py`。）
4. **类别编号就是模型索引约束。**`remap_mscoco_category=False` 时 COCO / OBB 校验要求 `num_classes == max(category_id)+1`，并非简单等于类别条目数。MSCOCO 专用映射不能当作任意自定义类别的通用重排。OV 还必须检查文本选择后的标签与缓存顺序。（依据：dataset 校验、`test_coco_num_classes_validation.py`、`ov_transforms.py`。）
5. **缩短训练要同步阶段时点。**核对 `epoches`、transforms 的 `policy.epoch`、collate 的 `stop_epoch`、DEIM 的 `mixup_epochs`、`flat_epoch/no_aug_epoch` 及保存频率。`stop_epoch` 会触发 stage1 最佳权重加载和 EMA decay 切换，不只是停止增强。（依据：`UserGuide-Easy.md` 第 1.8 节、`DetSolver._apply_epoch_stage_transition`。）
6. **改变分辨率要检查整条几何链。**训练 / 验证 Resize、`eval_spatial_size`、collate `base_size`、多尺度、decoder 缓存及推理预处理需要一致；保持 `[H,W]` 与 `[W,H]` 的现有边界。修改 letterbox 时一起验证 padding 撤销。（依据：第 5 节协议、`test_resize_pad.py` 与 postprocessor 测试。）
7. **OBB 几何不能只替换最后一层。**多边形、归一化五维框、角度周期、`angle_factor`、ProbIoU 的像素尺度计算和最终 `xywhr` 恢复须协同；OBB 任务配套使用 OBB criterion / matcher / evaluator。（依据：`engine/obbdeim/`、`obb_transforms.py` 和 OBB 测试。）
8. **多模态两分支必须保持配对和几何同步。**第二模态键名 `npy`、单通道布局及归一化被模型图、sample adapter、应用和导出共同使用；`modality_size_mismatch=error/resize` 是明确配置，不能静默改变策略。（依据：multimodal dataset、transforms、collate 及相关测试。）
9. **区分训练辅助分支和推理主图。**MGSA 是额外 O2O 组；O2M-C / O2M-T 的接入不同。OBB 图配置使用 `o2m_obb_c`，普通 `o2m_c` 不能替代；部署转换应移除训练辅助头并保持单组推理语义。（依据：`docs/RTDETRV3-训练策略流程.md`、`test_rtdetrv3_deploy.py`。）
10. **保存与恢复语义要成对修改。**新训练自动递增输出目录；resume 使用权重所在目录；eval 使用配置输出目录加 `_eval`。修改 checkpoint 字段时同步加载与兼容路径，保留 EMA、best-stat、AFSS 等状态语义。（依据：`BaseSolver._setup`、`DetSolver.load_state_dict`、resume / AFSS 测试。）
11. **AFSS 的索引是底层样本索引。**训练 wrapper、refresh loader、`target['idx']` 和恢复的 states 必须对应同一批样本和次序；更换数据集后不能直接沿用旧索引状态。（依据：`AFSSDataset`、`AFSSController`、`_refresh_afss_scores`。）
12. **导出协议需要同时验证消费者。**保持输入 / 输出名称、单模态 / 多模态布局、原图尺寸类型、分割 mask 堆叠与比例一致；修改后检查 ONNX / TRT feed、推理脚本及 app。根导出脚本的默认配置路径当前不存在，应显式传 `-c`。（依据：`export.py`、导出 contract / runtime 测试。）

### 不要随意修改或据此下结论

- 不要为“统一命名”重命名 `extre_module`、`mutilmodality`、`epoches`、`lrsheduler`、`yolo_metrice`：这些拼写是现有导入路径和配置键。（依据：CLI、配置和调用点。）
- 不要把仅加载权重的 tuning 当作 resume，也不要把剪枝模型当成普通 state_dict。剪枝加载助手明确面向可信本地文件，使用完整对象反序列化。（依据：`engine/prune/checkpoint.py` 和剪枝说明。）
- 不要在常规 DETR 推理中自行增加 NMS 或修改默认结果筛选口径；app / tools 一致性测试以相同阈值下的类别、框和得分一致为目标。（依据：postprocessor、`app/README.md`。）
- 不要为了绕过导入失败就替换评估实现或全局屏蔽依赖：先检查 `engine/__init__.py` 的注册导入链、自定义算子与 `pycocoeval` 来源。部分测试有局部 stub，测试能收集或通过不等于完整训练环境可用。（依据：框架初始化、`tests/engine/extre_module/conftest.py`。）
- `engine/prune/torch_pruning/`、`engine/dinov3_deimv2/`、`compile_module/` 包含内置第三方实现 / 扩展；需要变更时明确具体适配点，避免无关全库格式化或泛化重构。（依据：内置运行时与编译目录。）
- 不要照抄上游 README 中已经不存在的 `tools/inference/torch_inf.py`、`tools/inference/requirements.txt`，或把旧教程中的 `tools/tests/`、`outputs_tests/` 示例当成本机资产；先核对真实文件。
- 不要把目录中的算法、文档中的论文表述或未验证的建议写成当前实验结果。具体论文目标、最终配置、基线日志、训练设备与完整环境仍待后续任务提供证据。

修改前优先核对：实际实验配置与模型图、类别和资产来源、训练 / 推理协议、是否需要恢复旧状态，以及对应测试入口。仅为理解项目或更新文档时，无需安装依赖、训练、下载权重或编译算子。
