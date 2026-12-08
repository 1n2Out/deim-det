import warnings
warnings.filterwarnings('ignore')

import os, sys, importlib, argparse, json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

# Export does not run evaluation, but engine registration imports its COCO modules.
try:
    import pycocoeval
except ModuleNotFoundError:
    import pycocotools
    import pycocotools.coco
    import pycocotools.cocoeval
    import pycocotools.mask
    sys.modules['pycocoeval'] = pycocotools
    sys.modules['pycocoeval.coco'] = pycocotools.coco
    sys.modules['pycocoeval.cocoeval'] = pycocotools.cocoeval
    sys.modules['pycocoeval.mask'] = pycocotools.mask

from engine.core import YAMLConfig
from engine.prune.checkpoint import load_model_checkpoint
from engine.extre_module.utils import check_version, arange_patch
from engine.extre_module.export import export_onnx, export_engine
from engine.logger_module import get_logger

RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"
logger = get_logger(__name__)


@dataclass
class ExportInputSpec:
    input_names: list[str]
    example_inputs: tuple[torch.Tensor, ...]
    im_shape: tuple[int, int, int, int]
    dynamic_axes: dict[str, dict[int, str]] | None


def _unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if hasattr(model, "module") else model


def is_multimodal_model(model: nn.Module) -> bool:
    model = _unwrap_model(model)
    backbone = getattr(model, "backbone", None)
    if backbone is None or not hasattr(backbone, "children"):
        return False

    for module in list(backbone.children())[:4]:
        if module.__class__.__name__ in {"GetRGBModalityTensor", "GetNPYModalityTensor"}:
            return True
    return False


def build_export_input_spec(model: nn.Module, batch: int, img_size: Sequence[int], dynamic: bool = False) -> ExportInputSpec:
    img_h, img_w = int(img_size[0]), int(img_size[1])
    orig_target_sizes = torch.tensor([[img_w, img_h]], dtype=torch.float32).repeat(batch, 1)
    im_shape = (batch, 3, img_h, img_w)

    if is_multimodal_model(model):
        rgb = torch.rand(batch, 3, img_h, img_w)
        npy = torch.rand(batch, 1, img_h, img_w)
        input_names = ["rgb", "npy", "orig_target_sizes"]
        example_inputs = (rgb, npy, orig_target_sizes)
    else:
        images = torch.rand(*im_shape)
        input_names = ["images", "orig_target_sizes"]
        example_inputs = (images, orig_target_sizes)

    dynamic_axes = None
    if dynamic:
        dynamic_axes = {name: {0: "N"} for name in input_names}
        for name in input_names:
            if name in {"images", "rgb", "npy"}:
                dynamic_axes[name].update({2: "H", 3: "W"})

    return ExportInputSpec(input_names, example_inputs, im_shape, dynamic_axes)


def normalize_deploy_outputs(outputs):
    if len(outputs) == 4 and isinstance(outputs[3], (list, tuple)):
        return outputs[0], outputs[1], outputs[2], torch.stack(list(outputs[3]), dim=0)
    return outputs


def configure_export_eval_mask_ratio(cfg) -> None:
    if cfg.yaml_cfg.get("postprocessor") == "SegPostProcessor":
        cfg.yaml_cfg["eval_mask_ratio"] = 1


def _image_calibrator(config, image_shape, batches, cache, trt):
    import torchvision.transforms.v2 as T
    import torchvision.transforms.v2.functional as F
    from PIL import Image

    class ImageCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.cache = Path(cache)
            self.resize = T.Resize(image_shape[-2:])
            train = config["train_dataloader"]["dataset"]
            with open(train["ann_file"], encoding="utf-8") as stream:
                images = json.load(stream)["images"]
            self.paths = [Path(train["img_folder"]) / item["file_name"] for item in images[:batches]]
            if not self.paths:
                raise ValueError("Training annotation contains no calibration images")
            self.cursor = 0
            self.image = torch.empty(image_shape, dtype=torch.float32, device="cuda")
            self.orig_size = torch.empty((1, 2), dtype=torch.float32, device="cuda")

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.cursor >= len(self.paths):
                return None
            path = self.paths[self.cursor]
            with Image.open(path) as image:
                image = image.convert("RGB")
                width, height = image.size
                sample = F.pil_to_tensor(self.resize(image)).float().div_(255)
            self.image.copy_(sample.unsqueeze(0))
            self.orig_size.copy_(torch.tensor([[width, height]], dtype=torch.float32))
            self.cursor += 1
            if self.cursor % 32 == 0 or self.cursor == len(self.paths):
                print(f"Calibrating {self.cursor}/{len(self.paths)}", flush=True)
            pointers = {"images": self.image.data_ptr(), "orig_target_sizes": self.orig_size.data_ptr()}
            return [pointers[name] for name in names]

        def read_calibration_cache(self):
            return self.cache.read_bytes() if self.cache.exists() else None

        def write_calibration_cache(self, cache_data):
            self.cache.write_bytes(cache_data)

    return ImageCalibrator()


def _loader_calibrator(loader, input_shapes, batches, cache, trt):
    """基于框架自身 val dataloader 的 INT8 校准器。

    直接使用 config 的 val dataset + transforms 产生校准输入，与部署前处理
    完全一致，且天然支持 det/seg/obb/ov 单模态与 mm 多模态（rgb/npy）任务。
    """

    class LoaderCalibrator(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.cache = Path(cache)
            self.loader = loader
            self.iter = iter(loader)
            self.left = batches
            self.shapes = input_shapes
            self.buffers = {
                name: torch.empty(shape, dtype=torch.float32, device="cuda")
                for name, shape in input_shapes.items()
            }

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.left <= 0:
                return None
            try:
                samples, targets = next(self.iter)
            except StopIteration:
                self.iter = iter(self.loader)
                samples, targets = next(self.iter)
            if isinstance(samples, (list, tuple)):
                samples = samples[0]
            if isinstance(targets, dict):
                targets = [targets]

            def _get(name):
                # det/obb/ov 的 collate 直接返回图像 tensor；mm 返回 dict
                if torch.is_tensor(samples):
                    return samples if name == "images" else None
                return samples.get(name)

            for name in names:
                if name == "orig_target_sizes":
                    if len(targets) > 0 and "orig_size" in targets[0]:
                        tensor = torch.stack([t["orig_size"] for t in targets]).float()
                    else:
                        tensor = torch.tensor(
                            [[self.shapes[name][1], self.shapes[name][0]]], dtype=torch.float32
                        )
                else:
                    tensor = _get(name)
                    if tensor is None:
                        raise KeyError(f"calibration sample missing input '{name}'")
                    tensor = tensor.float()
                    if tensor.dim() == len(self.shapes[name]) - 1:
                        tensor = tensor.unsqueeze(0)
                    tensor = tensor.reshape(self.shapes[name])
                self.buffers[name].copy_(tensor, non_blocking=True)
            self.left -= 1
            if (batches - self.left) % 32 == 0 or self.left == 0:
                print(f"Calibrating {batches - self.left}/{batches}", flush=True)
            return [self.buffers[name].data_ptr() for name in names]

        def read_calibration_cache(self):
            return self.cache.read_bytes() if self.cache.exists() else None

        def write_calibration_cache(self, cache_data):
            self.cache.write_bytes(cache_data)

    return LoaderCalibrator()


def export_int8_engine(
    onnx_file,
    engine_file,
    loader,
    yaml_cfg,
    workspace,
    calib_cache,
    calib_batches,
    fp16=False,
    fp32_regions="",
):
    import re
    import tensorrt as trt

    class CollectLogger(trt.ILogger):
        """收集 TRT 错误消息的 logger（用于 INT8 构建失败后定位无实现节点）。"""

        def __init__(self, level):
            super().__init__()
            self._level = level
            self.messages = []

        def log(self, severity, msg):
            if severity <= trt.Logger.ERROR:
                self.messages.append(msg)

    image_input_ok = False
    calibrator = None
    regions = [part.strip() for part in fp32_regions.split(",") if part.strip()]
    max_attempts = 32

    for attempt in range(max_attempts):
        collect = CollectLogger(trt.Logger.WARNING)
        builder = trt.Builder(collect)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, collect)
        if not parser.parse_from_file(onnx_file):
            errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed: {errors}")

        inputs = {network.get_input(i).name: network.get_input(i) for i in range(network.num_inputs)}
        allowed = ({"images", "orig_target_sizes"}, {"rgb", "npy", "orig_target_sizes"})
        if set(inputs) not in allowed:
            raise ValueError(f"INT8 export expects inputs {allowed}, got {list(inputs)}")
        input_shapes = {}
        for name, tensor in inputs.items():
            shape = tuple(tensor.shape)
            if any(dim <= 0 for dim in shape):
                raise ValueError(f"Static batch-1 ONNX required; input '{name}' has shape {shape}")
            if shape[0] != 1:
                raise ValueError(f"INT8 export expects batch 1; input '{name}' has shape {shape}")
            input_shapes[name] = shape
        if not builder.platform_has_fast_int8:
            raise RuntimeError("This device does not support fast INT8")

        image_name = "images" if "images" in inputs else "rgb"
        val_ops = yaml_cfg.get("val_dataloader", {}).get("dataset", {}).get("transforms", {}).get("ops", [])
        resize = next((op.get("size") for op in val_ops if op.get("type") in ("Resize", "OBBResize")), None)
        if resize is not None and tuple(resize) != input_shapes[image_name][-2:]:
            raise ValueError("ONNX size differs from validation Resize size")

        build_config = builder.create_builder_config()
        build_config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace * (1 << 30)))
        build_config.set_flag(trt.BuilderFlag.INT8)
        prefixes = tuple(regions)
        if prefixes:
            build_config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            kept = 0
            for i in range(network.num_layers):
                layer = network.get_layer(i)
                if not layer.name.startswith(prefixes):
                    continue
                outputs = [layer.get_output(j) for j in range(layer.num_outputs)]
                if not any(output is not None and output.dtype == trt.float32 for output in outputs):
                    continue
                layer.precision = trt.float32
                for j, output in enumerate(outputs):
                    if output is not None and output.dtype == trt.float32:
                        layer.set_output_type(j, trt.float32)
                kept += 1
            print(f"Keeping {kept} floating-point layers in FP32 for prefixes {prefixes}")
        if fp16 and builder.platform_has_fast_fp16:
            build_config.set_flag(trt.BuilderFlag.FP16)
        if calibrator is None:
            calibrator = _loader_calibrator(
                loader, input_shapes, calib_batches, calib_cache, trt
            )
        build_config.int8_calibrator = calibrator

        engine = builder.build_serialized_network(network, build_config)
        if engine is not None:
            with open(engine_file, "wb") as f:
                f.write(engine)
            print(f"Saved {engine_file} ({Path(engine_file).stat().st_size / (1 << 20):.1f} MiB)")
            return

        # 构建失败：从日志中解析"无实现"节点，将其所在子图钉到 FP32 后重试
        failed = None
        for msg in collect.messages:
            m = re.search(r"Could not find any implementation for node (.+?)\)", msg)
            if m:
                failed = m.group(1).split(" + ")[0]
                break
        if failed is None:
            raise RuntimeError(
                "TensorRT INT8 engine build failed: "
                + "; ".join(collect.messages[-5:] or ["unknown error"])
            )
        prefix = "/".join(failed.split("/")[:-1])
        if prefix and prefix not in regions:
            print(f"INT8: no implementation for '{failed}', pinning '{prefix}' to FP32 and retrying")
            regions.append(prefix)
        elif attempt + 1 < max_attempts:
            continue
        else:
            raise RuntimeError(f"TensorRT INT8 engine build failed after {max_attempts} attempts")

    raise RuntimeError(f"TensorRT INT8 engine build failed after {max_attempts} attempts")


class ExportModel(nn.Module):
    def __init__(self, model: nn.Module, postprocessor: nn.Module, multimodal: bool, segmentation: bool) -> None:
        super().__init__()
        self.model = model.deploy()
        self.postprocessor = postprocessor.deploy()
        self.multimodal = multimodal
        self.segmentation = segmentation

    def forward(self, *inputs):
        if self.multimodal:
            rgb, npy, orig_target_sizes = inputs
            model_input = {"rgb": rgb, "npy": npy}
        else:
            model_input, orig_target_sizes = inputs

        outputs = self.model(model_input)
        outputs = self.postprocessor(outputs, orig_target_sizes, for_eval=self.segmentation)
        return normalize_deploy_outputs(outputs)


CLASS_NAME = ['train', 'diningtable', 'person', 'bus', 'pottedplant', 'chair', 'cat', 'tvmonitor', 'motorbike', 'sofa']
TORCH_VERSION = str(torch.__version__)  # Normalize torch.__version__ (PyTorch>1.9 returns TorchVersion objects)
TORCHVISION_VERSION = importlib.metadata.version("torchvision")  # faster than importing torchvision
TORCH_1_9 = check_version(TORCH_VERSION, "1.9.0")
TORCH_1_13 = check_version(TORCH_VERSION, "1.13.0")
TORCH_2_0 = check_version(TORCH_VERSION, "2.0.0")
TORCH_2_4 = check_version(TORCH_VERSION, "2.4.0")
TORCHVISION_0_10 = check_version(TORCHVISION_VERSION, "0.10.0")
TORCHVISION_0_11 = check_version(TORCHVISION_VERSION, "0.11.0")
TORCHVISION_0_13 = check_version(TORCHVISION_VERSION, "0.13.0")
TORCHVISION_0_18 = check_version(TORCHVISION_VERSION, "0.18.0")

def get_latest_opset():
    """
    Return the second-most recent ONNX opset version supported by this version of PyTorch, adjusted for maturity.

    Returns:
        (int): The ONNX opset version.
    """
    if TORCH_1_13:
        # If the PyTorch>=1.13, dynamically compute the latest opset minus one using 'symbolic_opset'
        return max(int(k[14:]) for k in vars(torch.onnx) if "symbolic_opset" in k) - 1
    # Otherwise for PyTorch<=1.12 return the corresponding predefined opset
    version = torch.onnx.producer_version.rsplit(".", 1)[0]  # i.e. '2.3'
    return {"1.12": 15, "1.11": 14, "1.10": 13, "1.9": 12, "1.8": 12}.get(version, 12)

def main(args):
    import onnx
    global CLASS_NAME
    
    cfg = YAMLConfig(args.config, resume=args.resume)

    if args.text_cache_file:
        cfg.yaml_cfg['text_cache_file'] = args.text_cache_file

    if 'HGNetv2' in cfg.yaml_cfg:
        cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    
    if 'DEIM_MG' in cfg.yaml_cfg:
        cfg.yaml_cfg['DEIM_MG']['pretrained'] = False
    if 'OVDEIM_MG' in cfg.yaml_cfg:
        cfg.yaml_cfg['OVDEIM_MG']['pretrained'] = False
    
    if args.resume:
        logger.info(ORANGE + f"Loading checkpoint from {args.resume}..." + RESET)
        model, checkpoint = load_model_checkpoint(args.resume, model=cfg.model)
        if checkpoint.get('name', None) != None:
            CLASS_NAME = checkpoint['name']
            if type(CLASS_NAME) is dict:
                CLASS_NAME = [value for key, value in CLASS_NAME.items()]
            logger.info(f'classes: {CLASS_NAME} found in {args.resume}')
        try:
            cfg._model = model
            logger.info(ORANGE + f"Loading checkpoint from {args.resume} Success!" + RESET)
        except Exception as e:
            logger.info(RED + f"Loading checkpoint from {args.resume} Failure! error:{e} \n export exit." + RESET)
            exit(-1)
    
    configure_export_eval_mask_ratio(cfg)
    if args.seg_mask_ratio is not None and cfg.yaml_cfg.get('postprocessor') == 'SegPostProcessor':
        cfg.yaml_cfg['eval_mask_ratio'] = args.seg_mask_ratio
    if args.int8:
        if args.format != 'engine':
            raise ValueError('--int8 requires --format engine')
        if args.batch != 1 or args.dynamic:
            raise ValueError('--int8 requires static batch-1 export (omit --dynamic and use --batch 1)')
        if args.workspace is None or args.workspace <= 0:
            raise ValueError('--workspace must be positive for INT8 export')
        if args.calib_batches < 1:
            raise ValueError('--calib-batches must be positive')
        if args.device and 'dla' in str(args.device):
            raise ValueError('--int8 does not support DLA export')
    spec = build_export_input_spec(cfg.model, args.batch, args.img_size, dynamic=args.dynamic)
    segmentation = (
        cfg.yaml_cfg.get("postprocessor") == "SegPostProcessor"
        or cfg.postprocessor.__class__.__name__ == "SegPostProcessor"
    )
    model = ExportModel(cfg.model, cfg.postprocessor, is_multimodal_model(cfg.model), segmentation)
    with torch.no_grad():
        output = model(*spec.example_inputs)
    if len(output) == 3:
        output_names = ['labels', 'boxes', 'scores']
        logger.info(f'judge model type is detect...')
    elif len(output) == 4:
        output_names = ['labels', 'boxes', 'scores', 'masks']
        logger.info(f'judge model type is instance segment...')
    else:
        raise Exception(f'model output length[{len(output)}] illegal...')

    opset = args.opset if args.opset else get_latest_opset()
    onnx_output_file = f'{args.output_prefix}.onnx' if args.output_prefix else (
        args.resume.replace('.pth', '.onnx') if args.resume else 'model.onnx'
    )
    Path(onnx_output_file).parent.mkdir(parents=True, exist_ok=True)

    with torch.no_grad(), arange_patch(args):
        export_onnx(
            model,
            spec.example_inputs,
            onnx_output_file,
            opset=opset,
            input_names=spec.input_names,
            output_names=output_names,
            dynamic=spec.dynamic_axes,
        )
    logger.info(ORANGE + f"export_onnx success! save in path[{onnx_output_file}]" + RESET)
    
    # Checks
    model_onnx = onnx.load(onnx_output_file)  # load onnx model
    onnx.checker.check_model(model_onnx)

    if CLASS_NAME:
        metadata = model_onnx.metadata_props.add()
        metadata.key = "names"
        metadata.value = ",".join(CLASS_NAME)

        onnx.save(model_onnx, onnx_output_file)
        logger.info(ORANGE + f'{CLASS_NAME} info save in {onnx_output_file} success.' + RESET)

    if args.simplify:
        try:
            import onnxslim

            logger.info(ORANGE + f"slimming with onnxslim {onnxslim.__version__}..." + RESET)
            model_onnx = onnxslim.slim(model_onnx)
            onnx.save(model_onnx, onnx_output_file)
            logger.info(ORANGE + f"simplifier success! save in path[{onnx_output_file}]" + RESET)

        except Exception as e:
            logger.error(f"simplifier failure: {e}")
    
    if args.format == 'engine':
        try:
            import tensorrt as trt
        except ImportError as e:
            logger.error('package tensorrt is not install...')
            exit(-1)

        dla = None
        if args.device is None:
            logger.info("TensorRT requires GPU export, automatically assigning device=0")
            args.device = '0'
        elif 'dla' in str(args.device):
            dla = args.device.rsplit(":", 1)[-1]
            args.device = "0"  # update device to "0"
            assert dla in {"0", "1"}, f"Expected self.args.device='dla:0' or 'dla:1, but got {args.device}."
        
        engine_output_file = f'{args.output_prefix}.engine' if args.output_prefix else (
            args.resume.replace('.pth', '.engine') if args.resume else 'model.engine'
        )
        
        logger.info(ORANGE + f"starting export with TensorRT {trt.__version__}..." + RESET)
        if args.int8:
            calib_cache = args.calib_cache or str(Path(engine_output_file).with_suffix('.int8.cache'))
            # 校准直接使用框架自身的 val dataloader（与部署前处理一致，支持多模态）
            cfg.yaml_cfg['val_dataloader']['total_batch_size'] = 1
            cfg.yaml_cfg['val_dataloader']['num_workers'] = 0
            cfg.yaml_cfg['val_dataloader']['shuffle'] = False
            val_loader = cfg.val_dataloader
            export_int8_engine(
                onnx_output_file,
                engine_output_file,
                val_loader,
                cfg.yaml_cfg,
                args.workspace,
                calib_cache,
                args.calib_batches,
                fp16=args.half,
                fp32_regions=args.fp32_regions,
            )
        else:
            export_engine(
                onnx_output_file,
                engine_output_file,
                args.workspace,
                args.half,
                args.dynamic,
                spec.im_shape,
                dla=dla,
                verbose=False,
                fp32_regions=args.fp32_regions,
            )

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', '-c', default='configs/yaml/dfine_hgnetv2_n_mg.yml', type=str, help='model yml path')
    parser.add_argument('--resume', '-r', type=str, help='model wight path')
    parser.add_argument('--opset',  default=17, type=int, help='onnx opset version')
    parser.add_argument('--simplify', action='store_true', default=False, help='onnx simplift model')
    parser.add_argument('--dynamic', action='store_true', default=False, help='onnx dynamic size inference')

    # engine param
    parser.add_argument('--half', action='store_true', default=False, help='export half precision model')
    parser.add_argument('--int8', action='store_true', help='export a calibrated static batch-1 INT8 TensorRT engine')
    parser.add_argument('--calib-cache', type=str, help='INT8 calibration cache path')
    parser.add_argument('--calib-batches', default=256, type=int, help='number of images used for INT8 calibration')
    parser.add_argument('--fp32-regions', default='', type=str, help='comma-separated ONNX layer name prefixes to keep in FP32')
    parser.add_argument('--device', default='0', type=str, help='device')
    parser.add_argument('--workspace', default=None, type=float, help='trt workspace')

    parser.add_argument('--batch', default=1, type=int, help='batch (如果你需要用test-only去验证,那么batch一定要设置为1)')
    parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='image size (h, w)')

    parser.add_argument('--format', '-f', default='onnx', choices=['onnx', 'engine'], type=str, help='export model platform type')
    parser.add_argument('--output-prefix', type=str, help='output file path without .onnx/.engine suffix')
    parser.add_argument('--text-cache-file', type=str, help='override text cache for open-vocabulary export')
    parser.add_argument('--seg-mask-ratio', type=int, help='segmentation output downsampling ratio')

    args = parser.parse_args()

    print(ORANGE + "========== Parsed Arguments ==========")
    print(json.dumps(vars(args), indent=4, sort_keys=False))
    print("======================================" + RESET)

    main(args)
