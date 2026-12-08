import contextlib     

import torch, json, logging
from pathlib import Path     
from .utils import IS_JETSON    
     
   
@contextlib.contextmanager
def _detach_non_leaf_parameters():  
    """torch>=2.12 的 dynamo 导出器在图分解后会把计算得到的权重重新
    register_parameter 回模块；这些 tensor 带 grad_fn（非 leaf）会直接报错。
    导出期间统一 detach 成 leaf，数值不变。"""   
    orig = torch.nn.Module.register_parameter

    def _patched(self, name, param): 
        if isinstance(param, torch.Tensor) and not param.is_leaf:    
            param = torch.nn.Parameter(param.detach(), requires_grad=param.requires_grad)
        return orig(self, name, param)   
    
    torch.nn.Module.register_parameter = _patched
    try:
        yield    
    finally:
        torch.nn.Module.register_parameter = orig


def export_onnx(  
    torch_model,
    im,
    onnx_file,     
    opset,
    input_names,
    output_names,   
    dynamic,
) -> None:
    """
    Export a PyTorch model to ONNX format. 

    Args:
        torch_model (torch.nn.Module): The PyTorch model to export.     
        im (torch.Tensor): Example input tensor for the model.    
        onnx_file (str): Path to save the exported ONNX file.
        opset (int): ONNX opset version to use for export. 
        input_names (list[str]): List of input tensor names.
        output_names (list[str]): List of output tensor names.
        dynamic (bool | dict, optional): Whether to enable dynamic axes.  

    Notes:
        Setting `do_constant_folding=True` may cause issues with DNN inference for torch>=1.12.   
    """  
    with _detach_non_leaf_parameters():
        torch.onnx.export(  
            torch_model,     
            im, 
            onnx_file,  
            verbose=False,     
            opset_version=opset,    
            do_constant_folding=True,  # WARNING: DNN inference with torch>=1.12 may require do_constant_folding=False
            input_names=input_names,
            output_names=output_names,
            dynamic_axes=dynamic or None,     
        )
 
    
def get_dynamic_profile_shapes(input_names, shape, workspace):  
    batch, _, height, width = shape
    spatial_scale = int(max(2, workspace or 2)) 
    max_h, max_w = spatial_scale * height, spatial_scale * width    
    profiles = {}   
    for name in input_names:     
        if name in {"images", "rgb"}:
            profiles[name] = ((1, 3, 32, 32), (batch, 3, height, width), (batch, 3, max_h, max_w))
        elif name == "npy":
            profiles[name] = ((1, 1, 32, 32), (batch, 1, height, width), (batch, 1, max_h, max_w))     
        elif name == "orig_target_sizes":   
            profiles[name] = ((1, 2), (batch, 2), (batch, 2))     
    return profiles
     
     
def export_engine(   
    onnx_file,    
    engine_file,    
    workspace,
    half,
    dynamic,   
    shape,  
    dla,
    metadata=None,
    verbose=False,  
    prefix= "",
    fp32_regions="",
) -> None:     
    """   
    Export a YOLO model to TensorRT engine format. 

    Args: 
        onnx_file (str): Path to the ONNX file to be converted.     
        engine_file (str, optional): Path to save the generated TensorRT engine file.   
        workspace (int, optional): Workspace size in GB for TensorRT.    
        half (bool, optional): Enable FP16 precision.  
        dynamic (bool, optional): Enable dynamic input shapes. 
        shape (tuple[int, int, int, int], optional): Input shape (batch, channels, height, width).   
        dla (int, optional): DLA core to use (Jetson devices only).    
        metadata (dict, optional): Metadata to include in the engine file.   
        verbose (bool, optional): Enable verbose logging.
        prefix (str, optional): Prefix for log messages.  
        fp32_regions (str, optional): Comma-separated ONNX node-name prefixes kept in FP32   
            (requires half=True; sets OBEY_PRECISION_CONSTRAINTS).

    Raises:
        ValueError: If DLA is enabled on non-Jetson devices or required precision is not set.
        RuntimeError: If the ONNX file cannot be parsed.
   
    """
    import tensorrt as trt  # noqa
  
    engine_file = engine_file or Path(onnx_file).with_suffix(".engine")

    logger = trt.Logger(trt.Logger.INFO)    
    if verbose:     
        logger.min_severity = trt.Logger.Severity.VERBOSE  
     
    # Engine builder
    builder = trt.Builder(logger)     
    config = builder.create_builder_config()
    workspace_gb = workspace
    workspace = int((workspace or 0) * (1 << 30)) 
    is_trt10 = int(trt.__version__.split(".", 1)[0]) >= 10  # is TensorRT >= 10    
    if is_trt10 and workspace > 0:
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace)  
    elif workspace > 0:  # TensorRT versions 7, 8 
        config.max_workspace_size = workspace  
    flag = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flag)
    half = builder.platform_has_fast_fp16 and half
     
    # Optionally switch to DLA if enabled   
    if dla is not None:     
        if not IS_JETSON:     
            raise ValueError("DLA is only available on NVIDIA Jetson devices")  
        print(f"{prefix} enabling DLA on core {dla}...")  
        if not half:
            raise ValueError(
                "DLA requires either 'half=True' (FP16) to be enabled. Please enable one of them and try again."
            )    
        config.default_device_type = trt.DeviceType.DLA
        config.DLA_core = int(dla)
        config.set_flag(trt.BuilderFlag.GPU_FALLBACK)

    # Read ONNX file 
    parser = trt.OnnxParser(network, logger)     
    if not parser.parse_from_file(onnx_file):
        raise RuntimeError(f"failed to load ONNX file: {onnx_file}")     
     
    # Network inputs
    inputs = [network.get_input(i) for i in range(network.num_inputs)]
    outputs = [network.get_output(i) for i in range(network.num_outputs)]     
    for inp in inputs:   
        print(f'{prefix} input "{inp.name}" with shape{inp.shape} {inp.dtype}') 
    for out in outputs:
        print(f'{prefix} output "{out.name}" with shape{out.shape} {out.dtype}')
    
    if dynamic:  
        profile = builder.create_optimization_profile()
        profile_shapes = get_dynamic_profile_shapes([inp.name for inp in inputs], shape, workspace_gb)    
        for inp in inputs:  
            if inp.name in profile_shapes:
                min_shape, opt_shape, max_shape = profile_shapes[inp.name]   
                profile.set_shape(inp.name, min=min_shape, opt=opt_shape, max=max_shape)  
        config.add_optimization_profile(profile)   

    print(f"{prefix} building {'FP' + ('16' if half else '32')} engine as {engine_file}")
    if half:   
        config.set_flag(trt.BuilderFlag.FP16)  
        prefixes = tuple(part.strip() for part in fp32_regions.split(",") if part.strip()) 
        if prefixes:
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            kept = 0 
            for i in range(network.num_layers):
                layer = network.get_layer(i) 
                if not layer.name.startswith(prefixes):
                    continue  
                outputs_l = [layer.get_output(j) for j in range(layer.num_outputs)] 
                if not any(o is not None and o.dtype == trt.float32 for o in outputs_l):   
                    continue
                layer.precision = trt.float32     
                for j, o in enumerate(outputs_l):
                    if o is not None and o.dtype == trt.float32:
                        layer.set_output_type(j, trt.float32)
                kept += 1 
            print(f"{prefix} keeping {kept} floating-point layers in FP32 for prefixes {prefixes}") 
    
    # Write file
    build = builder.build_serialized_network if is_trt10 else builder.build_engine
    with build(network, config) as engine, open(engine_file, "wb") as t:   
        # Metadata
        if metadata is not None:
            meta = json.dumps(metadata)
            t.write(len(meta).to_bytes(4, byteorder="little", signed=True)) 
            t.write(meta.encode())
        # Model  
        t.write(engine if is_trt10 else engine.serialize())
