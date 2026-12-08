# 更新日志

- 20250330

    1. 初版项目发布.

- 20250413

    1. 新增多个改进模块并新增模块简介，位置在engine/extre_module/module_images内。
    2. 新增训练和测试阶段的进度条显示。
    3. 优化tensorboard中的精度名称显示。
    4. 优化输出，把重要信息换颜色显示。
    5. 新增plot_train_batch_freq参数，用于控制间隔多少epoch保存第一个batch中的数据增强后的图像，默认为12。
    6. 新增保存当前参数信息，会自动保存到output_dir中的args.json文件内。
    7. 优化output_dir保存逻辑，当判断output_dir路径存在的时候，会自动在后缀加1，避免覆盖原先代码。

- 20250419

    1. 新增verbose_type参数，用于控制使用默认还是进度条输出，默认为官方默认输出形式。
    2. 新增thop计算模型计算量方式，避免calflops对于部分算子出现不支持报错的操作。
    3. 完善每个模块的py文件，增加输出计算量和参数量等数值，方便用户后续调试。
    4. 给DataLoader中添加pin_memory参数为True，可以在训练时候如果是数据加载成为瓶颈，可以提高速度。
    5. 修复用户反馈的已知问题。
    6. 新增多个改进模块。

- 20250422

    1. 新增train.py在test-only的状态下输出模型权重大小、计算量、参数量指标、TIDE指标、保存预测结果的coco-json文件。
    2. 完善tools/inference/torch_inf.py功能，支持指定单张图片、单个视频、完整文件夹推理，支持指定输出路径，支持指定置信度。
    3. 新增热力图脚本、特征图脚本。
    4. 修复用户反馈的已知问题。
    5. 新增多个改进模块。

- 20250429

    1. 修复engine/extre_module/custom_nn/attention/SEAM.py模块，应该是MutilSEAM。
    2. 新增一些进阶课程的视频。
    3. 新增多个改进模块。
    4. 修复用户反馈的已知问题。
    5. 修复续训时候会新增一个保存路径的问题。
    6. 修复多卡训练Stage2的时候会出现部分进程找不到权重文件的问题。

- 20250514

    1. 新增一些进阶课程的视频。
    2. 新增多个改进模块。
    3. 修复用户反馈的已知问题。

- 20250526

    1. 新增一些进阶课程的视频。
    2. 新增多个改进模块。
    3. 新增cache_ram参数，详细可以看userguide。
    4. 修复在torch2.7.0下出现的NotImplementedError问题。

- 20250609

    1. 修复新增了cache_ram功能后训练COCO数据集精度不正常的问题。
    2. 修复在训练COCO数据集中数据增强的绘制BUG。
    3. 新增多个改进模块。
    4. 新增一些进阶课程的视频。
    5. 修复用户反馈的已知问题。

- 20250614

    1. 新增Ultralytics的配置文件方式，大大降低改进难度。
    2. 新增一些<Ultralytics的配置文件方式>进阶课程的视频。
    3. 新增多个改进模块。

- 20250617

    1. 修复配置文件中层序号有误的问题。

- 20250619

    1. 修复配置文件中层序号有误的问题。
    2. 新增多个改进模块。
    3. 新增一些<Ultralytics的配置文件方式>进阶课程的视频。

- 20250625

    1. 修复best_stg2保存异常的问题。
    2. 新增YOLOV13中的HyperACE模块。
    3. 新增多个关于<Ultralytics的配置文件方式>进阶课程的视频。

- 20250705

    1. 新增多个改进模块。
    2. 新增多个关于<Ultralytics的配置文件方式>进阶课程的视频。
    3. 新增20250704基础疑问解答直播回放链接。

- 20250714

    1. 新增多个改进模块。
    2. 新增多个关于<Ultralytics的配置文件方式>进阶课程的视频。
    3. 新增小目标检测网络架构专题一群课题直播回放。

- 20250726

    1. 新增在test-only的状态下输出每个类别的'mAP', 'mAP_50', 'mAP_75', 'mAP_s', 'mAP_m', 'mAP_l'。
    2. 新增多个改进模块。
    3. 修复用户反馈的已知问题。
    4. 新增一个JSON格式数据集脚本。(输出类别数和类别id、输出每个类别的实例数量)

- 20250817

    1. 新增支持蒸馏学习，蒸馏学习支持断点续训使用方法跟正常训练一样。
    2. 蒸馏学习支持特征蒸馏、逻辑蒸馏、特征+逻辑蒸馏 这三种方式。
    3. 无论是Ultralytics配置文件方式、还是原始的代码方式都支持相互蒸馏。
    4. 蒸馏学习支持控制epoch，例如只有前50epoch进行蒸馏学习，后50epoch关闭蒸馏学习。
    5. 更多细节请看关于<知识蒸馏教学视频>的进阶课程。
    6. 支持输出YOLO指标(Precision、Recall、F1-Score、mAP50、mAP75、mAP50-95)，详细请看userguide。
    7. 新增多个改进模块。
    8. 新增小目标检测网络架构专题二链接。

- 20250823

    1. 修复YOLO指标在一些图片没真实标签的时候报错的bug。
    2. 开放逻辑蒸馏，在项目内有对应的课程。
    3. 新增多个改进模块。
    4. 新增<知识蒸馏教学视频>的进阶课程。

- 20250907

    1. 新增多个改进模块。
    2. 修复蒸馏学习中教师信息输出错误的问题。

- 20250920

    1. 新增导出脚本(export.py)，支持导出onnx、tensorrt模型。
    2. 重构大部分输出，增加输出对应的时间、文件、函数、行数，以便用户快速定位。
    3. 新增20250910直播回放链接。
    4. 修复一些已知BUG。
    5. 完善onnx、tensorrt模型推理脚本。
    6. 支持在train.py test-only状态下中使用onnx、tensorrt模型进行验证。
    7. 新增<模型导出>相关教程视频。
    8. 新增多个改进模块。
    9. 支持DINOV3(ConvNext、ViT)作为主干进行微调。<教程在百度云创新课题的第五点>

- 20251012

    1. 移植DEIMV2到本项目，暂只支持原始的代码修改方式。
    2. 更新UserGuide。
    3. 新增<DEIMV2说明视频>。
    4. 修复一些已知问题。

- 20251025

    1. 新增DQ-DETR的模块。
    2. 新增多个改进模块。
    3. 新增<DQ-DETR改进点>的相关教程视频。
    4. 修复一些已知问题。

- 20251102

    1. 新增<DQ-DETR改进点>的相关教程视频。
    2. 修复一些已知问题。

- 20251115

    1. 新增以DensityMap为主导的创新课程[DFINE with Density-aware Query Selection]。
    2. 修复一些已知问题。

- 20251207

    1. 新增在test-only状态下，yolo-metrice支持保存混淆矩阵。
    2. 新增DFine、DEIM实例分割的实现，使用相关请看进阶教程实例分割部分。
    3. 更新dataset/coco_analyzer.py脚本，支持输出数据集中更多的内容，以便分析数据集的特点。
    4. 新增tools/visualization/tp_fp_fn_analysis.py脚本，用于分析检测结果中的tp、fp、fn。
    5. 新增多个改进模块。
    6. 修复一些已知问题。
    7. 新增<TGRS2025-HighFrequencyDirectionInjection创新思想课程>。
    8. 新增基于ByteTrack的目标跟踪，教程请看进阶教程内的<目标跟踪ByteTrack的使用教程>。

- 20251213

    1. 参考CVPR2022-MaskDINO重构实例分割检测头代码。
    2. 修复在ram_cache状态下实例分割数据集部分存在的BUG。
    3. 重新录制实例分割部分的进阶视频。

- 20251224

    1. 新增多个改进模块。
    2. 修复实例分割部分已知的问题。
    3. 新增以DensityMap为主导的实例分割检测头内容[DFINESeg with Density-aware Query Selection]。
    4. 新增[DFINESeg with Density-aware Query Selection]的使用视频教程。
    5. 更新实例分割实现讲解。

- 20251226

    1. 修复一些已知问题。
    2. 新增基于COCO-Tiny指标，并支持输出每类COCO-Tiny指标，详细请看UserGuide.md中的<项目内yml一些额外参数说明>。

- 20260109

    1. 修复一些已知问题。
    2. 新增<ES-MoE>动态路由网络模块。
    3. 更新视频链接。

- 20260128

    1. 修复一些已知问题。
    2. 新增多个改进模块。
    3. 新增<ES-MoE>动态路由网络教程视频。
    4. 新增<TPAMI2025 YOLO-MS>的MSBlock和GQL的教程视频。

- 20260224

    1. 修复一些已知问题。
    2. 新增多个改进模块。
    3. compile_module的编译模块支持50系显卡。
    4. 为了兼容50系用户，新版的环境统一修改成torch2.8.0，旧版本的用户不影响。

- 20260310

    1. 新增diou, ciou, eiou, siou, shapeiou, piou, piou2。
    2. 支持TIMM中的主干进行训练。
    3. DINOV3版本支持Ultralytics版本训练。
    4. 新增AAAI2026-SPJFB模块。
    5. 新增TGRS2025-GLSS2D模块。
    6. 新增TIP2025-CAFM模块。
    7. 新增TIP2025-DWM_MSA模块。
    8. 新增DynamicERF模块。
    9. 新增如何使用其他IOU的操作视频。
    10. 新增TIMM主干的操作视频。
    11. yolo_metrice参数从默认为False改为True，代表训练过程中YOLO和COCO指标都会一并输出。

- 20260322
    
    1. 新增CVPR2026-DEGConv模块。
    2. 新增CVPR2026-BinaryAttention模块。
    3. 新增CVPR2026-TransMixer模块。
    4. 新增CVPR2025-wca模块。
    5. 新增自研模块-DAF模块。
    6. 新增自研模块-CIDAF模块。
    7. 新增自研模块-WDAF模块。
    8. 新增自研模块-EdgeLAWDS模块。
    9. 新增自研模块-FreqLAWDS模块。
    10. 新增自研模块-RouterLAWDS模块。
    11. 新增自研模块-FasterCGABlock模块。
    12. 新增自研模块-ADHOGSA模块。
    13. 训练过程中新增数据集标签文件与实际设置的num_classes是否匹配的判定。
    14. 新增RGB+Depth的多模态配置文件和视频教程。

- 20260331

    1. 新增CVPR2026-sparse_state_space模块。
    2. 新增CVPR2026-sparse_mamba_block模块。
    3. 新增CVPR2026-MSInit模块。
    4. 新增CVPR2026-PFG模块。
    5. 新增TGRS2026-CGTA模块。
    6. 新增TGRS2026-LCGA模块。
    7. 新增CVPR2026-SFSFusion模块。
    8. 新增CVPR2026-LFP模块。
    9. 新增CVPR2026-FAAFusion模块。
    10. 新增CVPR2026-Does YOLO Really Need to See Every Training Image in Every Epoch?的实现方法，此方法主要用于筛选简单和困难的样本，大部分情况下可以无损加速训练，详细教程可以看docs/AFSS_YML_扩展示例说明.md
    11. pycocoeval库修复numpy版本限制的问题。
    12. featuremap.py生成特征图的时候会多生成一个sum.png，此图为每层的通道求和后的特征图。

- 20260413

    1. 新增自研模块-FSCGD模块。
    2. 新增自研模块-ADIE模块。
    3. 新增自研模块-AMSI模块。
    4. 新增自研模块-CMSI模块。
    5. 新增自研模块-CSIE模块。
    6. 新增自研模块-DPFGA模块。
    7. 新增自研模块-FMSI模块。
    8. 新增自研模块-HOIE模块。
    9. 新增自研模块-HPFGA模块。
    10. 新增PR2026-HAFFormer模块。
    11. 新增AAAI2026-CirculantAttention模块。
    12. 新增TGRS2025-DSEBlock模块。
    13. 新增TGRS2025-LaSEA模块。
    14. 新增CVPR2026-SFEB模块。

- 20260425
    
    1. 新增自研模块-FSDA模块。
    2. 新增自研模块-ODALStem模块。
    3. 新增TIP2026-FourierSR模块。
    4. 新增自研模块-MCCG模块。
    5. 新增自研模块-DSRG模块。
    6. 新增CVPR2026-AFFN模块。
    7. 新增CVPR2026-WDAM模块。
    8. 新增自研模块-LowFrequencyFeatureFusion模块。
    9. 新增自研模块-DPAS模块。
    10. 新增自研模块-WGFS模块。
    11. 新增自研模块-MSCRM模块。
    12. 新增自研模块-DCGRM模块。
    13. 新增CVPR2026-FrequencyCM模块。
    14. 新增PR2026-A3FPN。
    15. 修复一些已知问题。

- 20260515

    1. 新增图像-文本多模态检测（Semantic-Aware Closed-Vocab Detection）。目前支持CVPR2024-MobileClip、TMLR2025-MobileClip2、ICLR2025-TIPS、CVPR2026-TIPSv2作为文本编码器，支持对文本特征做特征适配，支持把文本特征融合到fpn内做信息交互。新增的图文多模态可以使用Ultralytics-Yaml来进行搭建，大大降低使用难度。
    2. 支持 图像-图像(示例是深度图，但不限制于深度图，只要是单通道的数据，都可以转换成适用的格式)-文本 三模态检测。
    3. 对 show_yml_param.py 进行重构，使其输出参数的时候更易懂，脚本已经移植到 tools/utils 内。
    4. 新增 tools/utils/compare_yml.py，用于对比两个yml的参数差异。
    5. 对configs里面的内容进行整理，把关于Ultralytics配置文件部分的cfg、cfg-improve、yaml部分进行合并到configs/ultralytics-yaml内。
    6. 对UserGuide.md进行分拆，把更新日志和模块列表单独出来一个文件UpdateLog.md,ModuleList.md。
    7. 增加训练开始的时候学习率的输出细节。
    8. 增加图图多模态推理脚本 tools/inference/mutilmodality/torch_inf.py。
    9. 优化图图多模态的归一化部分，如果另外一个模态的值已经是0-1，则跳过归一化部分，如果大于1，则会按0-255进行归一化。
    10. 优化图图多模态的npy、npz格式读取。
    11. pycocoeval增加了verytiny指标，如需使用需要重新安装pycocoeval，并且看UserGuide.md中的额外参数说明<using_vtiny_metrice>。
    12. 新增TGRS2026-CKConv模块。
    13. 新增AAAI2026-RFGM模块。
    14. 新增AAAI2026-PatchMamba模块。
    15. 新AAAI2026-GradMamba模块。
    16. 新增论文精度课程ESWA2026-ETO-DFGR。
    17. 修复一些已知BUG。

- 20260530
    
    1. 新增use-amp-fallback-fp32参数，开启这个参数会使用amp进行训练，但是如果检测到有nan，当前epoch会回退到fp32训练，然后下个epoch还是amp进行训练，其是一个根据训练过程的信息动态调节amp训练还是fp32训练。针对于训练DINOV3为主干的DFine，训练可以加速百分之13，显存节约百分之30。具体使用可以看UserGuide中的**普通训练命令**部分说明。
    2. 新增UserGuide-Easy版本，专门针对不想花太多时间慢慢学的同学定制，大大降低学习时长。
    3. 新增train_auto.py，详细可以看UserGuide.md的<普通训练命令>部分说明。
    4. tools/benchmark/get_info.py 支持直接指定除了带OV部分的Ultralytics-YOLO的Yaml配置文件。
    5. 优化实例分割后处理部分耗时。
    6. 新增雷达图和雷达图的绘制说明，docs/RadarMap_雷达图绘制说明.md。
    7. 新增CVPR2026-IRA模块。
    8. 新增TGRS2026-GLCDM模块。
    9. 新增ICIP2026-SDTA模块。
    10. 新增自研模块-MSAFFN模块。
    11. 新增自研模块-GLSFFN模块。
    12. 修复一些已知BUG。

- 20260625

    1. 新增 docs/plot_coco_eval_bbox_使用教程.md，这个仅建议用于看ap曲线走势使用，不建议放到论文中。
    2. 新增DFINE/DEIM实例分割部分的图文多模态，图图文多模态系列。
    3. 针对实例分割任务，HungarianMatcher 现在支持在一对一匹配时把 mask 质量也考虑进去。可以理解为模型分配正样本时不再只看类别和边界框，还可以参考预测 mask 和真实 mask 的匹配程度。具体说明见 docs/matcher_seg_assignment.md。
    4. 针对目标检测/实例分割的图图多模态相关的配置文件，新增可以支持导入hgnetv2预训练权重的yaml，具体可以看configs/mutilmodality/yaml内带hgnetv2的配置文件。
    5. 新增基于RTDETRV2、ICLR2025-DFine、CVPR2025-DEIM的旋转目标检测，并且支持图图多模态、图图文多模态。(可以提供UAVROB，CoDrone、DroneVehicle<此数据集原生支持图图多模态>，有需要私聊我)
    6. 优化在 --use-amp-fallback-fp32 状态下出现NAN的处理逻辑。
    7. 图图多模态部分另外一个模态的数据也支持是图片格式，但仅支持是单通道，详细教程请看<图图多模态使用教程二>的视频教程。
    8. 更新pycocoeval库，使其支持YOLO-OBB指标计算。
    9. 新增 docs/OBBDEIM_流程与公式说明.md，针对OBB部分实现可以看此文档。
    10. 更新featuremap.py和heatmap.py，支持实例分割、旋转目标检测、图图多模态、图文多模态系列，详细可以看 docs/heatmap_使用说明.md 和 docs/featuremap_使用说明.md。
    11. 新增TMAPI2025-LPRM模块。
    12. 新增TCSVT2026-MAFusion模块。
    13. 新增ECCV2026-PKINetV2Block模块。
    14. 新增自研模块-BCIM模块。
    15. 新增自研模块-DGCM模块。
    16. 新增自研模块-EFCM模块。
    17. 新增深度学习常见对比实验问题QA视频讲解。
    18. 新增深度学习常见泛化实验问题QA视频讲解。
    19. 新增深度学习常见基础模型、改进模型实验问题QA视频讲解。
    20. 新增深度学习常见数据集问题QA视频讲解。
    21. 新增深度学习常见消融实验问题QA视频讲解。
    22. 修复一些已知BUG。

- 20260721

    1. 修复 tools/inference/mutilmodality/torch_inf.py 脚本，使其支持实例分割、旋转目标检测的推理任务，详细使用说明请看 docs/mutilmodality_torch_inf_使用说明.md。
    2. 修复 export.py 使其支持 实例分割、旋转目标检测 和 其多模态任务，并同步调试 train.py 中 test-only 状态下的验证任务。
    3. 优化训练过程中的输出信息，支持输出GPU利用率和显存使用状态。
    4. 增加可选 swanlab 的显示，详细请看B站 swanlab 的教程。
    5. 新增ICML2026-PolyMLP模块。
    6. 新增ICML2026-PolyConv模块。
    7. 新增CVPR2026F-SAA模块。
    8. 新增ECCV2026-FSDCDETR论文精讲。

- 20260814

    1. 新增自研模块-FEUCB模块。
    2. 新增自研模块-DOGEUCB模块。
    3. 新增WACV2025-RTDETRv3，配置文件在 configs/rtdetrv3。
    4. 新增ICCV2025-ATR-UMOD多模态旋转目标检测数据集，具体在configs/mutilmodality/BaiDuYunPan.txt自取。
    5. 参考WACV2025-RTDETRV3中的训练策略并在DFine/DEIM中实现，支持所有任务(目标检测，实例分割，旋转目标检测，图图多模态，图文多模态，图图文多模态...)，详细说明可以看 docs/RTDETRV3-训练策略流程.md，介绍可以看B站 WACV2025-RTDETRV3的解读。
    6. 新增 RTDETRV3-训练策略教程 讲解视频。

- 20260901

    1. 新增模型剪枝算法，具体文字教程请看 docs/compress_pruning_使用教程.md，视频教程请看 模型剪枝教程。
    2. 新增视频 模型剪枝后做知识蒸馏的使用教程。
    3. 新增视频 论文可优化方向分析系列一。
    4. 新增自研模块-FAKConv模块。
    5. 新增TGRS2026-EDDConv模块。
    6. 新增TGRS2026-CFDM模块。
    7. 新增TGRS2026-WFAM模块。
    8. 新增ICML2026-AMCM模块。
    9. 新增TGRS2026-MSAM模块。

- 20260916

    1. 修复test-only下参数量异常的bug。
    2. 新增TGRS2026-MSAD模块。
    3. 新增TCSVT2026-ACE模块。
    4. 新增CVPR2026-WaveletDownsample模块。
    5. 新增CVPR2026-SpatialEnhancedAttention模块。
    6. 新增CVPR2026-WACGA模块。
    7. 新增自研-DTPGC模块。
    8. 新增自研-GAMSDG模块。
    9. 新增自研-SCPGA模块。

- 20260924
    
    1. 新增基于gradio开发的可视化界面，支持目标检测、实例分割、旋转目标检测任务，并支持单模态、图图多模态、图文多模态、图图文多模态任务识别。
    2. 新增text-encoder(SigLIP2和PE-Core)。
    3. 新增论文视频-实验设计的7个亮点。

- 20261012

    1. compress.py 新增 剪枝后绘制 剪枝前后-计算量/参数量 的对比图。
    2. train.py AMP 自动优先使用 BF16，不支持时回退 FP16，并输出实际混合精度。
    3. 修复 configs/segment/dqsdfine_hgnetv2_s_seg.yml 忘记添加 densitycount 的bug。
    4. 适配Density-aware Query Selection检测头到OBB部分，详细文档在 docs/DQS-OBB_方法差异与论文写作说明.md。
    5. 新增WACV2026-SimConv模块。
    6. 新增ECCV2026-SCAGate模块。