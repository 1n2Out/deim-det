"""Per-unit FLOPs / parameter statistics used for before-vs-after pruning comparison."""   
     
from __future__ import annotations 
     
from typing import Any

import torch  
from torch import nn

from ..logger_module import get_logger    
from ..misc.profiler_utils import count_model_stats    

logger = get_logger(__name__)     
_ROOT_PARTS = ("backbone", "encoder", "decoder")     


def _is_yaml_block(module: nn.Module) -> bool:    
    return hasattr(module, "i") and hasattr(module, "f")    


def _full_type(module: nn.Module) -> str:    
    """YAML layers carry a ``type`` string; plain modules only have the ``nn.Module.type`` method."""
    raw = getattr(module, "type", None)
    return raw if isinstance(raw, str) else type(module).__name__     

 
def _short_type(module: nn.Module) -> str:     
    """Return the YAML module class name, e.g. HGStem / RepNCSPELAN4 / DFINETransformer."""    
    return _full_type(module).rsplit(".", 1)[-1]
     

def _yaml_units(model: nn.Module) -> list[tuple[int, str, nn.Module]] | None:
    """DEIM_MG / OVDEIM_MG: every backbone/encoder YAML layer plus the decoder, like YOLO."""   
    backbone, encoder = getattr(model, "backbone", None), getattr(model, "encoder", None) 
    if not isinstance(backbone, nn.Sequential) or not isinstance(encoder, nn.Sequential):     
        return None
    layers = [*backbone.children(), *encoder.children()]    
    decoder = getattr(model, "decoder", None)
    if isinstance(decoder, nn.Module):
        layers.append(decoder)
    if not layers or not all(_is_yaml_block(layer) for layer in layers):
        return None  
    return [(int(layer.i), f"{int(layer.i)}-{_short_type(layer)}", layer) for layer in layers]


def _part_units(model: nn.Module) -> list[tuple[int, str, nn.Module]]:
    """Native DEIM (backbone / encoder / decoder); other models fall back to top-level children."""
    parts = [(name, getattr(model, name, None)) for name in _ROOT_PARTS] 
    parts = [(name, module) for name, module in parts if isinstance(module, nn.Module)]
    if not parts:
        parts = list(model.named_children())
    return [(index, name, module) for index, (name, module) in enumerate(parts)]

 
def stat_units(model: nn.Module) -> list[tuple[int, str, nn.Module]]:    
    """Return ``(index, name, module)`` for each unit that gets its own bar in the comparison plot."""
    return _yaml_units(model) or _part_units(model)   


class _BoundCall(nn.Module):
    """Replay one recorded call so the shared profiler can measure a unit with arbitrary inputs.     
   
    The profiler needs at least one positional argument, so an unused anchor tensor is
    passed through while the recorded args/kwargs (lists, dicts, ``None`` targets,    
    ``text_feats=``) stay bound here.
    """    
  
    def __init__(self, module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]):     
        super().__init__()    
        self.module = module
        self.call_args = args    
        self.call_kwargs = kwargs

    def forward(self, _anchor):
        return self.module(*self.call_args, **self.call_kwargs)     


def _forward(model: nn.Module, example_inputs: Any) -> None:     
    if isinstance(example_inputs, dict):   
        model(**example_inputs) 
    else:
        model(*example_inputs)  

 
def _record_unit_calls(model: nn.Module, units, example_inputs) -> dict[int, tuple[tuple, dict]]:   
    """Run one forward and keep the first real inputs each unit received."""
    calls: dict[int, tuple[tuple, dict]] = {}   
   
    def make_hook(key: int):
        def hook(_module, args, kwargs): 
            calls.setdefault(key, (args, dict(kwargs)))  
        return hook

    hooks = [     
        module.register_forward_pre_hook(make_hook(id(module)), with_kwargs=True)
        for _, _, module in units    
    ]  
    try:
        _forward(model, example_inputs)
    finally:   
        for hook in hooks:   
            hook.remove()   
    return calls

 
def _unit_flops(module: nn.Module, call: tuple[tuple, dict], anchor: torch.Tensor) -> int:  
    try:   
        flops, _, _ = count_model_stats(_BoundCall(module, *call), (anchor,))
        return flops
    except RuntimeError as error:
        logger.warning(f"Layer FLOPs profiling failed for {type(module).__name__}: {error}")   
        return 0     

     
def collect_layer_stats(
    model: nn.Module, 
    example_inputs: tuple[Any, ...], 
    total: tuple[int, int] | None = None,   
) -> list[dict[str, Any]]:
    """Per-unit GFLOPs and parameter counts measured with the same profiler as pruning. 

    Units follow the model structure: ``DEIM_MG`` / ``OVDEIM_MG`` rows are the YAML
    layers (``0-HGStem`` ... ``N-DFINETransformer``); native ``DEIM`` rows are   
    ``backbone`` / ``encoder`` / ``decoder``. When FLOPs or params exist outside every  
    unit (e.g. ``text_adapter``, ``o2m_c``), an ``others`` row keeps the totals exact.
   
    Args:     
        model: Model to profile; its train/eval mode is restored afterwards.
        example_inputs: The same one-positional-argument inputs used for pruning.
        total: Optional already-measured ``(flops, params)`` of the whole model.
    """   
    units = stat_units(model)   
    was_training = model.training
    model.eval()   
    try:
        with torch.no_grad(): 
            calls = _record_unit_calls(model, units, example_inputs)
            anchor = torch.zeros(1, device=next(model.parameters()).device)   
            rows = []   
            for index, name, module in units:
                call = calls.get(id(module))    
                if call is None:
                    logger.warning(f"Layer {name} was not executed by the forward pass; FLOPs set to 0.")
                flops = _unit_flops(module, call, anchor) if call is not None else 0
                rows.append({
                    "index": index,
                    "name": name,
                    "type": _full_type(module),
                    "flops": flops / 1e9,  
                    "params": sum(parameter.numel() for parameter in module.parameters()),   
                }) 
            if total is None:  
                total_flops, _, total_params = count_model_stats(model, example_inputs)
            else:
                total_flops, total_params = total 
    finally:    
        model.train(was_training)

    other_flops = max(total_flops / 1e9 - sum(row["flops"] for row in rows), 0.0)
    other_params = max(total_params - sum(row["params"] for row in rows), 0)
    if other_params > 0 or other_flops > 1e-6:   
        rows.append({"index": -1, "name": "others", "type": "others", "flops": other_flops, "params": other_params})
    return rows  
