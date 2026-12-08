# DEIM使用指导 创作人：BiliBili魔傀面具

### 环境安装

1. 新建conda环境
    conda create -n pytorch_2_8_0_py311 python=3.11
2. 新建环境后需要激活新安装的环境才能继续后面的装包或者运行工作
   查看当前有哪里环境: conda env list
   激活上述安装的环境: conda activate pytorch_2_8_0_py311
3. 安装torch
    pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
4. 安装额外的包
    pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
5. 可以运行check_torch_gpu.py查看安装是否成功、gpu是否调用成功
6. 需要编译的模块可以先看下[YOLO｜DETR｜DEIM｜使用DCNV3、DCNV4、KAN、Mamba相关改进必定涉及到的编译频繁报错？我们来看看最常见的CUDA相关报错注意点！](https://www.bilibili.com/video/BV1vhVfzVEdv/)

### 训练、测试教程

1. [CVPR2025-DEIM｜新一代目标检测SOTA｜2025发高区论文必备的baseline｜手把手调试带你跑通DEIM的训练阶段](https://www.bilibili.com/video/BV1yX9VYpEPL/)
2. [CVPR2025-DEIM｜新一代目标检测SOTA｜2025发高区论文必备的baseline｜手把手调试带你跑通DEIM的测试阶段](https://www.bilibili.com/video/BV1uf9GY8E1h/)
3. [CVPR2025-DEIM｜新一代目标检测SOTA｜2025发高区论文必备的baseline｜手把手调试带你跑通DEIM的推理阶段](https://www.bilibili.com/video/BV1UwLNznEy5/)

### 基础课程(基础很重要，这些视频都需要过一下)

B站链接：https://space.bilibili.com/286900343/lists/4909499  
1. 基础较差的同学建议先看完B站的基础课程再来看进阶教程  
2. 基础一般或以上的同学可以自行跳着基础视频来看，如果会的跳过就行

### 更新日志在UpdateLog.md

### 模块列表在ModuleList.md

### 训练命令

##### nohup<主要用于linux后台训练> 必看视频-深度学习炼丹小技巧:https://www.bilibili.com/video/BV1q3SZYsExc/
nohup xxx > logs/xxx.log 2>&1 & tail -f logs/xxx.log
###### 示例
CUDA_VISIBLE_DEVICES=0 nohup python train.py -c configs/deim/deim_hgnetv2_n_custom.yml --seed=0 > train.log 2>&1 & tail -f train.log  
CUDA_VISIBLE_DEVICES=0,1,2,3 nohup python -m torch.distributed.run --nproc_per_node 4 train.py -c configs/deim/deim_hgnetv2_n_custom.yml --seed=0 > train.log 2>&1 & tail -f train.log

##### 普通训练命令

单卡用法： CUDA_VISIBLE_DEVICES=<显卡id> python train.py -c <yml的路径> --seed=0  
单卡例子： CUDA_VISIBLE_DEVICES=0 python train.py -c configs/deim/deim_hgnetv2_n_custom.yml --seed=0  

多卡用法： CUDA_VISIBLE_DEVICES=<显卡id> python -m torch.distributed.run --nproc_per_node <选用的显卡数量> train.py -c <yml的路径> --seed=0  
多卡例子： CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run --nproc_per_node 4 train.py -c configs/deim/deim_hgnetv2_n_custom.yml --seed=0  
Windows多卡是不支持CUDA_VISIBLE_DEVICES=0,1,2,3指定的，要换一种方法，具体在train.py顶部有标注

202605更新：
1. 可以在训练的命令后增加 --use-amp-fallback-fp32 参数，启动动态amp训练策略，如果检测到在用amp出现nan的时候，这个epoch会强制转换为fp32进行训练，下一轮epoch又会切换回amp训练，以此类推。
2. 新增train_auto.py,可以理解为train.py的升级版，支持-c后指定多个yml文件(例如 python train_auto.py -c xxx1.yml xxx2.yml xxx3.yml --seed=0)，可以结合baseline_log_monitor来做自动监控炼丹的程序。

##### 断点续训命令

在上述的普通训练命令后接 -r <last.pth的路径>

##### TensorBoard可视化命令

命令： tensorboard --logdir <summary文件夹的路径>

### 测试命令

说明： test-only状态下会输出FPS、模型权重大小、计算量、参数量指标、TIDE指标、保存预测结果的coco-json文件。
用法： python train.py -c <yml的路径> --test-only -r <权重的路径> ｜ 请注意，yml和权重的结构必须一致，不然会报载入失败的问题  
例子： python train.py -c configs/test/dfine_hgnetv2_n_visdrone.yml --test-only -r /home/waas/best_stg2.pth  

### 推理命令(字体和框的大小请看tools/inference/<torch_inf.py,onnx_inf.py,trt_inf.py>的draw函数注释)

##### torch模型推理命令
用法： python tools/inference/torch_inf.py -c <yml的路径> -r <权重的路径> --input <需要检测的路径，支持单张图片、单个视频、一个文件夹>  --output <保存路径> -t <置信度,默认为0.2>  
例子： python tools/inference/torch_inf.py -c configs/dfine/dfine_hgnetv2_n_custom.yml -r /home/waas/best_stg2.pth --input image.png --output inference_results/exp -t 0.2

##### onnx模型推理命令
用法： python tools/inference/onnx_inf.py -p <onnx权重的路径> --input <需要检测的路径，支持单张图片、单个视频、一个文件夹>  --output <保存路径> -t <置信度,默认为0.2>  
例子： python tools/inference/onnx_inf.py -p model.onnx --input image.png --output inference_results/exp -t 0.2 

##### tensorrt模型推理命令
用法： python tools/inference/trt_inf.py -p <tensorrt权重的路径> --input <需要检测的路径，支持单张图片、单个视频、一个文件夹>  --output <保存路径> -t <置信度,默认为0.2>  
例子： python tools/inference/trt_inf.py -p model.engine --input image.png --output inference_results/exp -t 0.2 

### 计算yml的参数量和计算量功能
用法： python tools/benchmark/get_info.py -c <yml的路径>  
例子： python tools/benchmark/get_info.py -c configs/dfine/dfine_hgnetv2_n_custom.yml

### 输出yml的全部参数
用法： python tools/utils/show_yml_param.py -c <yml的路径>
例子： python tools/utils/show_yml_param.py -c configs/dfine/dfine_hgnetv2_n_custom.yml

202605更新后，默认参数会输出更容易可视化的版本，如果想要之前的直接输出json格式，可以用在命令后面加 --full --format json，针对上述例子就是：   
python tools/utils/show_yml_param.py -c configs/dfine/dfine_hgnetv2_n_custom.yml --full --format json

### 对比两个yml的参数差异
用法： python tools/utils/compare_yml.py <yml-A的路径> <yml-B的路径>
例子： python tools/utils/compare_yml.py configs/deim/deim_hgnetv2_s_custom.yml configs/deim/deim_hgnetv2_n_custom.yml

说明：
- `Changed`：这个参数在 A 和 B 里都存在，但值不一样，显示为 `旧值 -> 新值`
- `Added in B`：这个参数在 B 里有、A 里没有，可以理解为 B 新增了这个参数
- `Removed from B`：这个参数在 A 里有、B 里没有，可以理解为 B 相比 A 少了这个参数
- 输出里的路径如 `train_dataloader.total_batch_size` 表示具体是哪一个参数发生了变化

### 输出热力图
用法：看VideoBaiduYun.txt中的heatmap脚本使用教程

### 输出特征图
用法：看VideoBaiduYun.txt中的featuremap脚本使用教程

### COCO格式数据集信息输出脚本(输出类别数和类别id、输出每个类别的实例数量)
用法：python dataset/coco_analyzer.py <json标签的路径>
例子：python dataset/coco_analyzer.py dataset/train/annotations/data.json

### 分析检测结果的TP、FP、FN
用法：看VideoBaiduYun.txt中的tp_fp_fn_analysis脚本使用教程

## 项目内yml一些额外参数说明

1. configs/runtime.yml <plot_train_batch_freq>

    这个参数是控制间隔多少个epcoh保存一次数据增强的图，例如原始设置的12，每隔12个epoch就会把第一个batch的图存下来到output_dir上.

2. configs/runtime.yml <verbose_type>

    这个参数是控制训练阶段的输出是以默认的方式输出还是以进度条的方式输出。参数设置为'origin'就是官方的输出方法，'progress'就是进度条输出方法。

3. configs/runtime.yml <ram_cache>、<cache_imgsz>

    ram_cache设置为True的话会把训练集和验证集的读取数据在开始训练之前载入到内存Ram中，这样能缓解哪些由于读取图片的速度慢导致训练速度慢的问题，但需要注意一点就是这个对内存有一定要求，如果发现设置为True会爆内存就不能用了。
    cache_imgsz就是当ram_cache的参数设置为True的时候，会把数据读取到内存并等比例缩放到cache_imgsz数值的尺寸，除非你需要改输入尺寸，否则这个参数就不用动了，如果你把模型的输入尺寸改成1024，那这个参数也建议改成1024。
    更详细的说明可以看B视频：https://www.bilibili.com/video/BV1r5jnzHEjG/

4. configs/runtime.yml <yolo_metrice>

    设置为True后，训练的每个epoch或者test-only的状态下都会多输出YOLO指标。  
    202512更新后，会在test-only的状态下输出混淆矩阵。

5. configs/test/dfine_hgnetv2_m_pcb.yml <no_weight_vfl_epoch>

    前多少个epoch关闭vfl/mal中的weight分配。详细作用可以看这期视频：https://www.bilibili.com/video/BV1bihCziEZf/

6. configs/test/visdrone2019.yml <using_tiny_metrice>、<using_vtiny_metrice>

    `using_tiny_metrice` 为 True 时，COCO指标会多一个 `tiny` 目标的精度。
    `using_vtiny_metrice` 为 True 时，COCO指标会同时包含 `verytiny` 和 `tiny`。

    默认：
    | 类别 | 面积范围（像素²） | 边长范围（像素） | 说明 |
    |------|------------------|-----------------|------|
    | **small** | 0 ~ 1,024 | 0 ~ 32 | 小目标：边长小于 32 像素的目标 |
    | **medium** | 1,024 ~ 9,216 | 32 ~ 96 | 中等目标：边长在 32-96 像素之间 |
    | **large** | 9,216+ | 96+ | 大目标：边长大于 96 像素的目标 |

    使用using_tiny_metrice后：
    | 类别 | 面积范围（像素²） | 边长范围（像素） | 说明 |
    |------|------------------|-----------------|------|
    | **tiny** | 0 ~ 256 | 0 ~ 16 | 微小目标：边长小于 16 像素 |
    | **small** | 256 ~ 1,024 | 16 ~ 32 | 小目标：边长在 16-32 像素之间 |
    | **medium** | 1,024 ~ 9,216 | 32 ~ 96 | 中等目标：边长在 32-96 像素之间 |
    | **large** | 9,216+ | 96+ | 大目标：边长大于 96 像素 |

    设置using_vtiny_metrice为True后，会同时包含verytiny和tiny指标，using_tiny_metrice的旧行为保持不变。

    使用using_vtiny_metrice后：
    | 类别 | 面积范围（像素²） | 边长范围（像素） | 说明 |
    |------|------------------|-----------------|------|
    | **verytiny** | 0 ~ 64 | 0 ~ 8 | 极微小目标：边长小于 8 像素 |
    | **tiny** | 64 ~ 256 | 8 ~ 16 | 微小目标：边长在 8-16 像素之间 |
    | **small** | 256 ~ 1,024 | 16 ~ 32 | 小目标：边长在 16-32 像素之间 |
    | **medium** | 1,024 ~ 9,216 | 32 ~ 96 | 中等目标：边长在 32-96 像素之间 |
    | **large** | 9,216+ | 96+ | 大目标：边长大于 96 像素 |

7. configs/test/visdrone2019.yml <max_dets>

    每张图像中最多考虑的检测框数量，默认为100，对于复杂的场景或者多目标的场景可以设置更大，例如300。

8. configs/runtime.yml <baseline_log_monitor>

    用于训练时和历史 baseline 的 `log.txt` 做 AP 曲线对比，发现当前实验明显落后时提前停止，避免浪费训练时间。

    - `enabled`：是否启用，默认 `False`。
    - `path`：baseline 训练生成的 `log.txt` 路径。
    - `metric`：要对比的指标，默认 `test_coco_eval_bbox[0]`，即 COCO bbox AP。
    - `start_ratio`：训练到总 epoch 的多少比例后才开始判断，例如 `0.5` 表示训练过半后开始判断。
    - `min_ap_gap`：允许落后 baseline 的最大 AP 差距，例如 `0.03` 表示低 3 个点以上才算明显落后。
    - `patience`：连续多少轮明显落后才停止训练，避免单轮波动误停。

    简单用法：先跑一份 baseline 得到 `log.txt`，再把 `enabled` 改为 `True`，并把 `path` 指向这份 `log.txt`。训练时如果当前 AP 连续 `patience` 轮比 baseline 低超过 `min_ap_gap`，就会触发早停。

## 训练策略建议方案

1. 基准模型的选择。

    - nsmlx版本选择  
        统一建议选择n，因为训练成本最低，也意味着更快出结果。
    - baseline的选择  
        建议DEIM、DFine、DFine-MAL，如果你觉得DEIM的数据增强火力全开阶段太慢的话，就建议DFine或者DFine-MAL，这两个就看哪个效果好就选那个。  

2. AMP是否使用？

    非常不建议使用，DETR类模型在fp16下训练会比较容易出NAN，就算基准模型没出现也不代表后续改进不会遇到。

3. 预训练权重是否使用？

    非常不建议使用，有很多朋友反映去掉预训练后效果差非常多，结合这边我自己训练的经验给出大家一些建议，先分别跑一遍带主干预训练权重和不带主干预训练权重，然后分以下几种情况。  
    1. 带主干预训练权重和不带主干预训练权重差距在3个点内，这种情况建议就直接忽略，直接用不带主干预训练权重的即可，也不需要加训练次数和调整学习率。
    2. 带主干预训练权重和不带主干预训练权重差距在3-10个点内，这种情况一般可以通过tensorboard可视化看精度曲线的上升程度，一般来说差距这么大的话，曲线还是很明显往上涨的话，那就增加训练次数去实验。
    3. 不带预训练权重直接很难收敛或者差距几十个点，建议统一batchsize设置为4，然后学习率统一设置为0.0001，训练次数设置300去实验，一般来说这样跑精度差距就会少很多。

4. 是否一定要训练到精度曲线完全收敛？

    对于我个人的意见，如果你是上述第三点的第一小点的情况，我建议就不用管了，如果是上述第三点的其他情况，也不一定要说完全收敛，但是建议按照上述的建议尽量降低与使用了预训练权重的精度差距就行。

5. 一般来说小模型训练的次数要比大模型训练的次数要多，因为参数少，训练难度大，所以对于部分比较难收敛的，可以考虑换更大尺寸的模型，这个具体就要训练看看，究竟那个尺寸的模型综合性能较好(训练时间+精度的衡量)。

6. 建议关闭多尺度训练，不然有些模块可能不支持使用，因为有些模块要求输入的特征图尺寸是固定的，多尺度的话不满足此条件，如何关闭多尺度训练请看下方常见问题及解决方案第五点。

7. 如果没有预训练权重按照上述的方案调整还是效果非常不理想的话，可以看[CVPR2025-DEIM|新一代目标检测SOTA|基础课程二十-按照基础课程十六操作后训练精度还是不理想，那可不可以在带预训练的基础上尽可能改动主干？](https://www.bilibili.com/video/BV1SRjMzvE2b/)

8. 如何按照上述的还是很不理想、甚至精度一直为0附近之类的问题，可以看这期视频[CVPR2025-DEIM|新一代目标检测SOTA|基础课程二十一-模型一直训练不好，精度一直都是0，学习率一些基础的参数都调过了，怎么办？](https://www.bilibili.com/video/BV1bihCziEZf/) 

9. 如果精度还是很异常的话，可以按照B站CVPR2025-DEIM基础课程十六中的示例<示例文档在群文件中的重要文件文件夹中>整理好数据私聊发我，我会给你一些训练意见。

## 常见问题及解决方案

1. windows用户会出现：CUDA_VISIBLE_DEVICES 命令不存在的问题

    统一到train.py顶部的os.environ["CUDA_VISIBLE_DEVICES"]进行设置，然后命令就不需要前面的CUDA_VISIBLE_DEVICES=xxx了。

2. OverflowError: Python integer -x out of bounds for uint8

    例如我的报错信息如下：
    [rank0]:   File "/home/user/anaconda3/envs/torch_2_3_0_py310/lib/python3.10/site-packages/torchvision/transforms/_functional_pil.py", line 114, in adjust_hue
    [rank0]:     np_h += np.uint8(hue_factor * 255)
    [rank0]: OverflowError: Python integer -3 out of bounds for uint8

    我们需要找到/home/user/anaconda3/envs/torch_2_3_0_py310/lib/python3.10/site-packages/torchvision/transforms/_functional_pil.py这个文件中的第114行 把对应 np_h += np.uint8(hue_factor * 255) 代码改为 np_h += np.clip(hue_factor * 255, 0, 255).astype(np.uint8)

    有些同学也反应把numpy降到1.x版本就可以解决，也可以试试这个。

3. assert (boxes1[:, 2:] >= boxes1[:, :2]).all()

    File "/root/DEIM/engine/deim/box_ops.py", line 53, in generalized_box_iou
        assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    AssertionError

    解决方案：关闭AMP,如果没开AMP还是出现的话降低BatchSize,最好是4或者8.

4. 刚开始训练就出现以下大面积的这种错

    ../aten/src/ATen/native/cuda/IndexKernel.cu:92: operator(): block: [102,0,0], thread: [102,0,0] Assertion `-sizes[i] <= index && index < sizes[i] && "index out of bounds"` failed.
    ../aten/src/ATen/native/cuda/IndexKernel.cu:92: operator(): block: [102,0,0], thread: [104,0,0] Assertion `-sizes[i] <= index && index < sizes[i] && "index out of bounds"` failed.
    ../aten/src/ATen/native/cuda/IndexKernel.cu:92: operator(): block: [102,0,0], thread: [111,0,0] Assertion `-sizes[i] <= index && index < sizes[i] && "index out of bounds"` failed.

    数据集的yml中的类别数没设置好，跟真实数据集中的类别数目不一样。<例如数据集中标签是从1开始的，这个情况可以修改下标签的生成代码，修改为从0开始>

5. 如何关闭多尺度训练？

    在yml中添加以下参数：
    '''
    train_dataloader:
        collate_fn:
            base_size_repeat: ~ # 这个就是关闭多尺度训练的关键
    '''

6. 训练不小心中断了，怎么进行断点续训？

    假设我正常的训练命令是：CUDA_VISIBLE_DEVICES=0 torchrun --master_port=7777 --nproc_per_node=1 train.py -c configs/dfine/dfine_hgnetv2_n_custom.yml --seed=0  
    断点续训的命令是：CUDA_VISIBLE_DEVICES=0 torchrun --master_port=7777 --nproc_per_node=1 train.py -c configs/dfine/dfine_hgnetv2_n_custom.yml --seed=0 -r outputs/dfine_hgnetv2_n_custom/last.pth  
    简单来说就是在原先的命令上加上"-r last.pth"

7. 部分模块的py中输出的计算量需要去修改一下calflops库的代码，不修改只是影响单独运行对应的py文件会报错，不影响整体训练和使用。

    控制台输入:conda env list可以找到对应虚拟环境的位置，例如我的输出是：  

        # conda environments:
        #
        base                     /opt/miniconda
        pytorch_2_2_2_py39    *  /root/code/conda/env/pytorch_2_2_2_py39
    
    1. 在对应我的目录下找到/root/code/conda/env/pytorch_2_2_2_py39/lib/python3.9/site-packages/calflops/flops_counter.py(对于你们的环境应该是conda显示的环境后面接上lib/python3.9/site-packages/calflops/flops_counter.py)，然后在群文件中的重要文件文件夹中找到flops_counter.py这个文件把里面的函数覆盖到上述的文件对应的函数即可，注意不是文件替换，是函数替换！

    2. 在对应我的目录下找到/root/code/conda/env/pytorch_2_2_2_py39/lib/python3.9/site-packages/calflops/pytorch_ops.py(对于你们的环境应该是conda显示的环境后面接上lib/python3.9/site-packages/calflops/pytorch_ops.py)，然后在群文件中的重要文件文件夹中找到pytorch_ops.py这个文件把里面的函数覆盖到上述的文件对应的函数即可，注意不是文件替换，是函数替换！

8. 训练的时候出现以下报错

    labels = [category2label[obj["category_id"]] for obj in anno]
    KeyError: x

    数据集的yml配置文件设置 remap_mscoco_category:False

9. 如何关闭预训练权重？

    可以在项目内全局搜索pretrained的参数，会发现这个参数在yml的backbone部分会存在，在自己最外层的yml对应的主干部分设定pretrained: False即可，具体可以参考：configs/base/dfine_hgnetv2.yml 这个配置文件。

10. 这个项目中的best模型是根据什么来判断的？

    根据ap50-95来判断，详细代码在：engine/solver/det_solver.py 159行附近。

11. [rank0]: RuntimeError: Expected to have finished reduction in the prior iteration before starting a new one. This error indicates that your module has parameters that were not used in producing loss. You can enable unused parameter detection by passing the keyword argument `find_unused_parameters=True` to `torch.nn.parallel.DistributedDataParallel`, and by 
[rank0]: making sure all `forward` function outputs participate in calculating loss.

    在configs/runtime.yml这个文件里面把find_unused_parameters设置为True。

12. configs里的deim、deimv2、deim_dfine、deim_rtdetrv2、dfine、rtdetrv2、cfg、cfg-improve、yaml、distll、mutilmodality、afss_training、test的文件夹代表什么意思？

    首先deim的论文提出了一种训练策略+损失函数，所以deim是不会改变网络结构的。<这里指的是cvpr2025-deim，可以理解为deimv1>
    1. deim文件夹里面是deim_dfine的配置文件，代表在dfine的基础上用上了deim提出的训练策略+mal损失函数。
    2. deimv2文件夹是deimv2版本的配置文件。
    3. deim_dfine是官方自带的，里面包含deim_dfine和dfine，deim_dfine的意思就是在dfine的基础上用上了deim提出的训练策略+mal损失函数。
    4. deim_rtdetrv2文件夹里面就是rtdetrv2的基础上用上了deim提出的训练策略+mal损失函数。
    5. dfine文件夹里面就是普通的dfine配置文件。
    6. rtdetrv2文件夹里面就是普通的rtdetrv2配置文件。
    7. ultralytics-yaml文件夹都是Ultralytics版本的配置文件，详细看VideoBaiduYun.txt中的视频链接。
    8. distill文件夹是蒸馏相关的一些参数，具体可以去看蒸馏的使用教程。
    9. segment文件夹是实例分割的一些示例配置文件，具体可以去看实例分割的使用教程。
    10. mutilmodality文件夹是关于图图(RGB+Depth)的多模态相关的配置文件，支持DFine、DEIM的多模态。注意：实际其可以支持多种模态，只要参考Depth的方式保存成npy文件都可以支持调用。
    11. afss_training文件夹是CVPR2026-Does YOLO Really Need to See Every Training Image in Every Epoch?的实现方法，此方法主要用于筛选简单和困难的样本，大部分情况下可以无损加速训练，详细教程可以看docs/AFSS_YML_扩展示例说明.md。
    12. ov文件夹，里面存放的是关于图像-文本的多模态配置文件。
    13. obb文件夹，里面存放的是有关于RTDETRV2,DFine,DEIM的旋转目标检测配置文件。
    14. test文件夹主要是我个人的一些测试文件，可以忽略。

13. best_stg1.pth和best_stg2.pth的相关问题

    在B站的基础课程就说过最后no_aug阶段为stg2，如果同时出现stg1和stg2，最终测试的时候用stg2，如果没有stg2只有stg1，那就代表stg2的情况没有比stg1更好，所以没有best_stg2.pth，这个时候就用stg1进行测试。

14. DINOV3相关预训练权重链接

    链接: https://pan.baidu.com/s/1Pp5-RuegMptvk9PYhG8m7w?pwd=pafe  
    提取码: pafe

15. 如何修改训练的图像尺寸(示例可以去参考configs/deimv2/deimv2_hgnetv2_femto_coco.yml)

    1. 在yml配置文件部分train_dataloader,val_dataloader中修改Resize的参数，修改成你自己需要的分辨率。
    2. 在yml配置文件部分添加eval_spatial_size参数，比如你改为[416, 416]，那么就是eval_spatial_size: [416, 416]。  
    
### 魔鬼面具专属调试链接

python train.py -c configs/test/dfine_1.yml --seed=0
CUDA_VISIBLE_DEVICES=0 python train.py -c configs/dfine/dfine_hgnetv2_n_custom.yml --seed=0
CUDA_VISIBLE_DEVICES=0 python train.py -c configs/dfine/dfine_hgnetv2_n_custom.yml --seed=0 -r outputs/dfine_hgnetv2_n_custom/last.pth
CUDA_VISIBLE_DEVICES=0 python train.py -c configs/dfine/dfine_hgnetv2_n_custom.yml --test-only -r outputs/dfine_hgnetv2_n_custom/last.pth
CUDA_VISIBLE_DEVICES=0 python train.py -c configs/test/dfine_hgnetv2_n_visdrone.yml --seed=0
CUDA_VISIBLE_DEVICES=0 python train.py -c configs/test/deim_hgnetv2_s_visdrone.yml --test-only -r ../best_stg2.pth
python tools/inference/torch_inf.py -c configs/test/deim_hgnetv2_s_visdrone.yml -r ../best_stg2.pth --input /home/dataset/dataset_visdrone/VisDrone2019-DET-test-dev/images/9999938_00000_d_0000380.jpg -o inference_result/exp -t 0.5
python tools/inference/torch_inf.py -c configs/test/deim_hgnetv2_s_visdrone.yml -r ../best_stg2.pth --input /home/dataset/dataset_visdrone/VisDrone2019-DET-test-dev/images -o inference_result/exp -t 0.4
python distill.py -sc configs/test/deim_hgnetv2_s_visdrone_distill.yml -tc configs/test/deim_hgnetv2_s_visdrone.yml -tw ../best_stg2.pth
python distill.py -sc configs/test/deim_hgnetv2_s_visdrone_distill.yml -tc configs/test/dfine_hgnetv2_n_visdrone.yml -tw ../best_stg2.pth
python distill.py -sc configs/test/dfine_hgnetv2_n_visdrone_distill.yml -tc configs/test/dfine_hgnetv2_n_visdrone.yml -tw ../best_stg2.pth
python distill.py -sc configs/test/deim_hgnetv2_s_visdrone_distill.yml -tc configs/test/dfine_hgnetv2_test.yml -tw ../best_stg1.pth
python distill.py -sc configs/test/deim_hgnetv2_s_visdrone_distill.yml -tc configs/test/dfine_hgnetv2_test.yml -tw ../best_stg1.pth -r outputs/deim_hgnetv2_s_custom/last.pth

python distill.py -sc configs/test/dfine_hgnetv2_n_test.yaml -tc configs/test/dfine_hgnetv2_test.yml -tw outputs/dfine-s-mg/last.pth
python distill.py -sc configs/test/dfine_hgnetv2_n_test.yaml -tc configs/test/deim_hgnetv2_s_visdrone.yml -tw outputs/deim_hgnetv2_s_custom/last.pth
python distill.py -sc configs/test/dfine_hgnetv2_n_visdrone_distill.yml -tc configs/test/deim_hgnetv2_s_visdrone.yml -tw outputs/deim_hgnetv2_s_custom/last.pth

python export.py -c configs/test/dfine_hgnetv2_n_visdrone.yml -r best_stg2.pth
python tools/inference/torch_inf.py -c configs/test/dfine_hgnetv2_n_visdrone.yml -r best_stg2.pth -i /root/dataset/dataset_visdrone/VisDrone2019-DET-test-challenge/images
python tools/inference/onnx_inf.py -p best_stg2.onnx -i /root/dataset/dataset_visdrone/VisDrone2019-DET-test-challenge/images
python tools/inference/trt_inf.py -p best_stg2.engine -i /root/dataset/dataset_visdrone/VisDrone2019-DET-test-challenge/images

python train.py -c configs/test/dfine_hgnetv2_test.yml -p outputs/dfine-s-mg/best_stg1.onnx --test-only

python tools/inference/torch_inf.py -c configs/test/dqs_dfine_dinov3_s_visdrone.yml -r outputs/dqs_dfine_dinov3_s_visdrone6/best_stg2.pth -i /root/dataset/dataset_visdrone/VisDrone2019-DET-train/images/9999940_00000_d_0000024.jpg

python export.py -c configs/test/dfine_hgnetv2_n_seg.yml -r outputs/dfine_hgnetv2_n_car/best_stg1.pth --format engine
python train.py -c configs/test/dfine_hgnetv2_n_seg.yml -r outputs/dfine_hgnetv2_n_car/best_stg1.pth --test-only
python train.py -c configs/test/dfine_hgnetv2_n_seg.yml -p outputs/dfine_hgnetv2_n_car/best_stg1.engine -m mask --test-only
python tools/inference/segment/trt_inf.py -p outputs/dfine_hgnetv2_n_car/best_stg1.engine -i /root/code/project/dataset_seg/valid
python tools/inference/segment/onnx_inf.py -p outputs/dfine_hgnetv2_n_car/best_stg1.onnx -i /root/code/project/dataset_seg/valid

python tools/inference/segment/torch_inf.py -c configs/test/dfine_hgnetv2_s_seg.yml -r outputs/dfine_hgnetv2_s_seg/best_stg1.pth -i /root/dataset/cococutmark/images
python train.py -c configs/test/dfine_hgnetv2_s_seg.yml -r outputs/dfine_hgnetv2_s_seg/best_stg2.pth --test-only

python train.py -c configs/ov/dfine/ov_dfine_hgnetv2_s_visdrone.yml -u print_freq=2000 train_dataloader.total_batch_size=8 val_dataloader.total_batch_size=8
