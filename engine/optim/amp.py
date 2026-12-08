"""   
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved. 
"""   

     
import torch
import torch.cuda.amp as amp    
     
from ..core import register     
     
    
__all__ = ['GradScaler', 'is_bf16_supported']
   
GradScaler = register()(amp.grad_scaler.GradScaler)   


def is_bf16_supported(device='cuda'):
    """Return whether native BF16 autocast is supported on the selected device."""    
    device = torch.device(device)   
    if device.type != 'cuda' or not torch.cuda.is_available():
        return False     

    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:    
        try:
            return bool(torch.cuda.is_bf16_supported())  
        except (AttributeError, RuntimeError):
            return False   
    except (AttributeError, RuntimeError): 
        return False
