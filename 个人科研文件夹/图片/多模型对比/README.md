# BRISC2025 检测结果对比

推荐使用 6×6 版 [局部放大图](paper/recommended_6x6.pdf)，也可核对 [原始视野](paper/recommended_6x6_full.pdf) 或选用 [无数值版](paper/recommended_6x6_clean.pdf)。同名 PNG 适合预览。每行的六张图使用同一原图、同一裁剪范围和同一缩放比例，裁剪保留全部达到阈值的框。

## 推荐图与图注

> 图 X　BRISC2025 测试集上的典型检测结果。由左至右为真实标注、YOLO11n、DEIMv2-N、RT-DETRv3-R18、DEIM-D-FINE-N 和本文模型。红、绿、蓝框分别表示胶质瘤、脑膜瘤和垂体瘤。显示置信度不低于 0.50 的检测框，虚线表示同一模型在该图中输出的第二个框。每格标出与真实框同类的预测框中的最大 IoU，每行最高值加粗。多框时另列误检数（FP）。各行均为按定位精度及检出情况选取的局部视图。

| ID | 结果解读 |
|---|---|
| 5414 | 脑膜瘤冠状位图像中，YOLO11n、DEIMv2 和本文模型的框上边缘分别比 GT 低约 40、12 和 4 个原图像素，IoU 分别为 0.745、0.908 和 0.968。 |
| 5533 | 脑膜瘤矢状位图像中，本文模型 IoU 为 0.941，对照中最高为 0.881。 |
| 5162 | 数据集用一个框覆盖全部前景。YOLO11n 输出两个局部框，两个框的 IoU 均低于 0.50。DEIMv2 的两个框几乎完全重叠。RT-DETRv3 和本文模型均输出一个完整框，IoU 分别为 0.950 和 0.931。 |
| 5177 | DEIMv2 的框与标注无交集，RT-DETRv3 多输出一个框。本文模型输出一个框，IoU 为 0.862。 |
| 5746 | 在显示阈值下 YOLO11n 没有保留框。本文模型 IoU 为 0.924，对照中最高为 0.831。阈值改变时检出情况可能变化。 |
| 5879 | 垂体瘤冠状位图像中，本文模型 IoU 为 0.892，四个对照模型为 0.774 至 0.839。 |

## 筛选依据

五个模型均训练 160 轮。YOLO11n 使用 yolo11n/weights/best_fp32.pt，另外四个模型分别使用 deimv2_hgnetv2_n、rtdetrv3_r18、baseline、full 目录的 best_stg2.pth。full 三模块全开，baseline 全关。直接读取各自测试输出，保留原有后处理。DEIMv2 附加的 TIDE 分析失败，COCO 指标已从预测文件单独复算。

[coco_test.csv](coco_test.csv) 使用 1,000 张测试图、860 个 GT 框和全部导出的预测做 COCO bbox 评估，maxDets=100。YOLO11n 仅为 867 张图保存了非空预测，另 133 张按空预测评估。RT-DETRv3-R18 的 AP50–95 最高（66.90%），本文模型为 66.20%。图示为定向挑选的个例，不能据此推断总体排名。

[ranked_cases.csv](ranked_cases.csv) 记录 166 个测试图像 ID，按图像编号计数，可能存在相同内容。匹配要求类别一致、IoU ≥ 0.50，每图至多一个 GT，每个 GT 只匹配一次。本文模型须无误检、无漏检，且最大同类 IoU 不低于 YOLO11n、DEIMv2、DEIM-D-FINE。仅允许 RT-DETRv3 高出至多 0.03。分组使用未舍入值。

- S、A、B 共 122 张，本文模型 IoU 也不低于 RT-DETRv3。三组分别有至少两个、一个、零个对照模型出现误检或漏检。B 组要求定位有提升。
- R 组 44 张，只有 RT-DETRv3 的 IoU 略高。iou_margin 为本文模型减去四个对照中的最高值。also_at_03_04_06_07 表示另在 0.30、0.40、0.60、0.70 四档均通过允许 RT-DETRv3 略高的筛选条件，分组可变。
- [selected.csv](selected.csv) 按 6×6 图的行序记录六个案例的原始坐标、分数和裁剪范围。无保留框时显示 No detection。虚线只表示额外输出，重合时以坐标与计数为准。

## 复现

在本目录下使用 hwh-yolo 环境依次运行以下命令。完整的逐图评估表和绘图缓存保存在 deim-det/outputs/brisc2025/visual_comparison/。缓存只保留分数不低于 0.10 的框，计算总体 AP 时使用未二次筛选的原始文件。

```bash
python verify.py
python screen.py
python draw.py
```
