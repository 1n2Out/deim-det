'''
本文件由BiliBili：魔傀面具整理     
engine/extre_module/module_images/ECCV2026-SCAGate.png     
engine/extre_module/module_images/ECCV2026-SCAGate.md   
论文链接：https://arxiv.org/pdf/2607.00409
''' 

import warnings  
warnings.filterwarnings('ignore')     
from calflops import calculate_flops     

import math
import torch   
import torch.nn as nn
import torch.nn.functional as F   


def get_num_groups(num_channels):  
    """Choose a GroupNorm layout with a useful number of channels per group."""   
    for groups in (32, 16, 8, 4, 2, 1):
        if num_channels % groups == 0 and 4 <= num_channels // groups <= 32:
            return groups    
    return 1 


class ECABlock(nn.Module):
    """Efficient channel attention over several spatial pooling scales."""
 
    def __init__(
        self, 
        channels,     
        gamma=2,    
        b=1,
        pool_scales=(1, 2, 4),
        is_encoder=True,    
        tau_init=1.0,     
        tau_min=0.5,
        tau_max=2.0,
    ):  
        super().__init__()
   
        if channels < 1:
            raise ValueError("channels must be positive")     
 
        if not is_encoder:
            gamma *= 1.2
            b *= 0.8
     
        kernel_size = self._kernel_size(channels, gamma, b)     
        self.pool_scales = tuple(pool_scales)     
        if not self.pool_scales:
            raise ValueError("pool_scales must contain at least one scale")   
    
        self.convs = nn.ModuleList(  
            nn.Conv1d(     
                1,
                1,  
                kernel_size=kernel_size,
                padding=(kernel_size - 1) // 2, 
                bias=False,
            ) 
            for _ in self.pool_scales
        )    
        self.log_tau = nn.Parameter(torch.log(torch.tensor(float(tau_init))))
        self.tau_min = tau_min  
        self.tau_max = tau_max
 
    @staticmethod    
    def _kernel_size(channels, gamma, b):
        value = int(abs(math.log2(channels) / gamma + b))  
        return value + 1 if value % 2 == 0 else value

    def forward(self, x):
        logits = 0    
        for pool_size, conv in zip(self.pool_scales, self.convs):
            pooled = F.adaptive_avg_pool2d(x, (pool_size, pool_size))
            pooled = pooled.mean(dim=(2, 3), keepdim=True)   
            logits = logits + conv(pooled.squeeze(-1).transpose(-1, -2))

        logits = logits.transpose(-1, -2).unsqueeze(-1) / len(self.pool_scales)     
        tau = torch.clamp(torch.exp(self.log_tau), self.tau_min, self.tau_max)  
        attention = torch.sigmoid(logits / tau)   
        attention = attention / (attention.mean(dim=1, keepdim=True) + 1e-6)     
        return x * attention 
     
    
class SCAGate(nn.Module):  
    """Gate the second feature using the first, with CAFM-style inputs."""

    def __init__(self, in_channels, out_channel=112):     
        super().__init__()    

        if len(in_channels) != 2 or any(c < 1 for c in in_channels) or out_channel < 1:
            raise ValueError("in_channels must contain two positive values and out_channel must be positive") 

        inter_c = max(1, out_channel // 2)   
        self.conv_adjust = nn.ModuleList(
            nn.Identity() if channels == out_channel     
            else nn.Conv2d(channels, out_channel, kernel_size=1, bias=False)     
            for channels in in_channels
        )

        groups = get_num_groups(inter_c)
        self.se_x = ECABlock(out_channel, is_encoder=True)     
        self.se_g = ECABlock(out_channel, is_encoder=False)     

        self.theta = nn.Sequential(     
            nn.Conv2d(out_channel, inter_c, 3, padding=1, bias=False),
            nn.GroupNorm(groups, inter_c),
            nn.SiLU(),   
            nn.Conv2d(inter_c, inter_c, 3, padding=2, dilation=2, groups=inter_c, bias=False),     
            nn.GroupNorm(groups, inter_c),
            nn.SiLU(),
        )     
        self.phi = nn.Sequential( 
            nn.Conv2d(out_channel, inter_c, 3, padding=1, bias=False),     
            nn.GroupNorm(groups, inter_c),    
            nn.SiLU(),
            nn.Conv2d(inter_c, inter_c, 3, padding=2, dilation=2, groups=inter_c, bias=False),
            nn.GroupNorm(groups, inter_c),  
            nn.SiLU(),
        )     
        self.global_fc = nn.Sequential(    
            nn.AdaptiveAvgPool2d(1),   
            nn.Conv2d(out_channel * 2, inter_c, 1),   
            nn.SiLU(),
            nn.Sigmoid(),
        )
        self.dw3 = nn.Conv2d(inter_c, inter_c, 3, padding=1, groups=inter_c, bias=False)     
        self.dw5 = nn.Conv2d(inter_c, inter_c, 5, padding=2, groups=inter_c, bias=False)
        self.score_proj = nn.Conv2d(inter_c, 1, 1, bias=False)
        self.log_tau = nn.Parameter(torch.log(torch.tensor(0.7)))     
        self.tau_min = 0.3 
        self.tau_max = 2.0
        self.att = nn.Sequential(     
            nn.GroupNorm(1, inter_c),
            nn.Conv2d(inter_c, 1, 1),
            nn.Hardsigmoid(),
        )

    def forward(self, inputs):
        g, x = inputs    
        g = self.conv_adjust[0](g)
        x = self.conv_adjust[1](x)
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode="bilinear", align_corners=False)  
     
        x = self.se_x(x)    
        g = self.se_g(g)
        theta_x = self.theta(g)
        phi_g = self.phi(x)
        fused = F.normalize(theta_x * phi_g, p=2, dim=1)  
        fused = fused + self.global_fc(torch.cat((g, x), dim=1)) * fused
  
        score = self.score_proj(self.dw3(fused) + self.dw5(fused))
        tau = torch.clamp(torch.exp(self.log_tau), self.tau_min, self.tau_max)
        batch, _, height, width = score.shape
        alpha_spatial = F.softmax(score.flatten(1) / tau, dim=-1).view(batch, 1, height, width)
        alpha = self.att(fused * (1.0 + alpha_spatial) + 1e-5)     
        return x * alpha
     
    
if __name__ == '__main__':   
    RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    batch_size, channel_1, channel_2, height, width = 1, 32, 16, 20, 20 
    ouc_channel = 32
    inputs_1 = torch.randn((batch_size, channel_1, height, width)).to(device)
    inputs_2 = torch.randn((batch_size, channel_2, height, width)).to(device)
 
    module = SCAGate([channel_1, channel_2], ouc_channel).to(device)    

    outputs = module([inputs_1, inputs_2])
    print(GREEN + f'inputs1.size:{inputs_1.size()} inputs2.size:{inputs_2.size()} outputs.size:{outputs.size()}' + RESET) 

    print(ORANGE)     
    flops, macs, _ = calculate_flops(model=module,   
                                     args=[[inputs_1, inputs_2]],
                                     output_as_string=True,     
                                     output_precision=4,
                                     print_detailed=True)
    print(RESET)   
