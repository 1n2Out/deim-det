'''   
本文件由BiliBili：魔傀面具整理    
engine/extre_module/module_images/WACV2026-SimConv.png
engine/extre_module/module_images/WACV2026-SimConv.md  
论文链接：https://openaccess.thecvf.com/content/WACV2026/papers/Wang_Remote_Sensing_Forestry_Similarity_Convolution_WACV_2026_paper.pdf 
'''

import warnings    
warnings.filterwarnings('ignore')
from calflops import calculate_flops
  
import torch   
import torch.nn as nn  
import numpy as np   
from torch.nn import Module

    
def computeSimilarity(input1, input2, dim=0, eps=1e-8):
    in_tensor1 = input1.detach()
    in_tensor2 = input2.detach()
    if dim == 0:
        cos = nn.CosineSimilarity(dim=dim, eps=eps)
        result = cos(in_tensor1.flatten(), in_tensor2.flatten())     
    else:
        cos = nn.CosineSimilarity(dim=dim, eps=eps)
        result = cos(input1, input2)
   
    return result  



def sum_bool_x(x):
    x_detach = x.detach()
    True_bool_num = 0
    False_bool_num = 0   
    b, c, h, w = x_detach.size()  

    line0 = torch.zeros(b, c, h, 1).to(x.device.type) 
    for index in range(w):     
        line = x_detach[:, :, :, index].view(b, c, h, 1)   
        d = torch.abs(line0 - line)
        d = d < 0.30 
        True_bool_num = True_bool_num + torch.sum(d.eq(1))   
        False_bool_num = False_bool_num + torch.sum(d.eq(0))     
        line0 = line  

    return True_bool_num, False_bool_num   
 
def sum_bool_y(x):
    y_detach = x.detach()   
    True_bool_num = 0    
    False_bool_num = 0
    b, c, h, w = y_detach.size()  
    line0 = torch.zeros(b, c, w, 1).to(x.device.type) 
    for index in range(h):     
        line = y_detach[:, :, index, :].view(b, c, w, 1) 
        d = torch.abs(line0 - line)
        d = d < 0.30    
        True_bool_num = True_bool_num + torch.sum(d.eq(1)) 
        False_bool_num = False_bool_num + torch.sum(d.eq(0))    
        line0 = line
   
    return True_bool_num, False_bool_num 
    

     
   
class SimConv(Module):
    def __init__(self, c1, c2, ck1=3, s=1, p1=1, g=1, d=1, ck2=5, ck3=9, p2=2, p3=4):
        super(SimConv, self).__init__()
        self.conv1d = nn.Conv1d(c1, c1, 3, stride=1, padding=1, bias=True, groups=1)
        self.conv2d1 = nn.Conv2d(c1, c1, ck1, stride=1, padding=p1, groups=g, dilation=1, bias=False)
        self.conv2d2 = nn.Conv2d(c1, c1, ck2, stride=1, groups=g, dilation=1, bias=False, padding=p2)     
        self.conv2d3 = nn.Conv2d(c1, c1, ck3, stride=1, groups=g, dilation=1, bias=False, padding=p3)
        self.s = s
        self.bn = nn.BatchNorm2d(c1) 
        self.out = nn.Identity() if c1 == c2 else nn.Conv2d(c1, c2, 1, bias=False)   
        if isinstance(ck1, tuple):   
            ck1 = ck1[0]
        self.window = np.lcm.reduce(np.array([ck1, ck2, ck3]))

 
 
 
    def forward(self, x):    
        b, c, x_h, x_w = x.size()
        x_wight = self.conv1d(x.view(b, c, -1))    
        x_wight = x_wight.view(b, c, x_h, x_w)
        x_wight = self.bn(x_wight)
        x1 = self.local_conv(x, x_wight)   
  
        return self.out(x1)    
     

    def use_which_conv(self, x):
        T_x, F_x = sum_bool_x(x)     
        T_y, F_y = sum_bool_y(x)    
        sum_True_num = T_x + T_y
        T_rate = sum_True_num / (T_x + T_y + F_x + F_y) 
        if T_rate > 0.3:  
            x = self.conv2d3(x)    
        else:
            x = self.conv2d2(x) 
        return x     
   
  

    def local_conv(self, in_x, weight):  
        b, c, w, h = in_x.size()
        save_x = in_x.detach()
        zero_mode = torch.zeros(b, c, w, h).to(in_x.device.type)  
        if w > self.window and h > self.window:    
            for y in range(0, h, self.window):    
                for x in range(0, w, self.window):     
                    if y + self.window <= h and x + self.window <= w:  
                        local_path = save_x[:, :, y:y + self.window, x:x + self.window]
                        local_conv = self.use_which_conv(local_path)   
                        standard_conv = self.conv2d1(local_path)
                        sim_local_conv = torch.abs(computeSimilarity(local_conv, local_path, dim=0)) 
                        sim_standard_conv = torch.abs(computeSimilarity(standard_conv, local_path, dim=0))
                        distence_sim = sim_local_conv - sim_standard_conv
                        if distence_sim > 0 and abs(distence_sim) > 0.15: 
                            zero_mode[:, :, y:y + self.window, x:x + self.window] = local_conv + weight[:, :, y:y + self.window, x:x + self.window]
                        elif distence_sim < 0 and abs(distence_sim) > 0.15:
                            zero_mode[:, :, y:y + self.window, x:x + self.window] = standard_conv + weight[:, :, y:y + self.window, x:x + self.window]
                        else:
                            zero_mode[:, :, y:y + self.window, x:x + self.window] = (local_conv + standard_conv) / 2 + weight[:, :, y:y + self.window, x:x + self.window]     
 
     
            save_x1 = self.residue_left_conv(save_x, weight)     
            save_x2 = self.residue_bottom_conv(save_x, weight)
            result = zero_mode + save_x1 + save_x2
        else:
            local_conv = self.use_which_conv(in_x)     
            standard_conv = self.conv2d1(in_x)   
            sim_local_conv = abs(computeSimilarity(local_conv, in_x, dim=0))  
            sim_standard_conv = abs(computeSimilarity(standard_conv, in_x, dim=0))  
            distence_sim = sim_local_conv - sim_standard_conv  
            if distence_sim > 0 and abs(distence_sim) > 0.25:
                result = local_conv + weight
            elif distence_sim < 0 and abs(distence_sim) > 0.25:   
                result = standard_conv + weight
            else:    
                result = (local_conv + standard_conv) / 2 + weight
    
        return result     

    
     
    def residue_left_conv(self, x, weight):
        b, c, h, w = x.size()
        x_path = x.detach()
        zero_model = torch.zeros(b, c, h, w).to(x.device.type)    
        residue_x = w % self.window
        residue_y = h % self.window   
        residue_left = x_path[:, :, :h-residue_y, w - residue_x:w]
        residue_left_standard_conv = self.conv2d1(residue_left)   
        residue_left_local_conv = self.use_which_conv(residue_left)
        sim_residue_left_standard_conv = torch.abs(computeSimilarity(residue_left_standard_conv, residue_left, dim=0))  
        sim_residue_left_local_conv = torch.abs(computeSimilarity(residue_left_local_conv, residue_left, dim=0))
        distence_sim_residue_left = sim_residue_left_local_conv - sim_residue_left_standard_conv
        if distence_sim_residue_left > 0 and abs(distence_sim_residue_left) > 0.15:   
            zero_model[:, :, :h - residue_y, w - residue_x:w] = sim_residue_left_local_conv + weight[:, :, :h - residue_y, w - residue_x:w]
        elif distence_sim_residue_left < 0 and abs(distence_sim_residue_left) > 0.15:
            zero_model[:, :, :h - residue_y, w - residue_x:w] = sim_residue_left_standard_conv + weight[:, :, :h - residue_y, w - residue_x:w]     
        else:     
            zero_model[:, :, :h - residue_y, w - residue_x:w] = (sim_residue_left_local_conv + sim_residue_left_standard_conv) / 2 + weight[:, :, :h - residue_y, w - residue_x:w]     
     
        return zero_model    
   
    def residue_bottom_conv(self, x, weight):
        b, c, h, w = x.size()
        zero_model = torch.zeros(b, c, h, w).to(x.device.type)    
        y_path = x.detach()
        residue_x = w % self.window
        residue_y = h % self.window     
        residue_bottom = y_path[:, :, h - residue_y:h, :]    
        residue_bottom_standard_conv = self.conv2d1(residue_bottom)   
        residue_bottom_local_conv = self.use_which_conv(residue_bottom) 
        sim_residue_bottom_standard_conv = torch.abs(computeSimilarity(residue_bottom_standard_conv, residue_bottom, dim=0))   
        sim_residue_bottom_local_conv = torch.abs(computeSimilarity(residue_bottom_local_conv, residue_bottom, dim=0)) 
        distence_sim_residue_bottom = sim_residue_bottom_local_conv - sim_residue_bottom_standard_conv     
        if distence_sim_residue_bottom > 0 and abs(distence_sim_residue_bottom) > 0.15:
            zero_model[:, :, h - residue_y:h, :] = sim_residue_bottom_local_conv + weight[:, :, h - residue_y:h, ]     
        elif distence_sim_residue_bottom < 0 and abs(distence_sim_residue_bottom) > 0.15:   
            zero_model[:, :, h - residue_y:h, :] = sim_residue_bottom_standard_conv + weight[:, :, h - residue_y:h, :]
        else:
            zero_model[:, :, h - residue_y:h, :] = (sim_residue_bottom_local_conv + sim_residue_bottom_standard_conv) / 2 + weight[:, :, h - residue_y:h, :]

        return zero_model    

if __name__ == '__main__':
    RED, GREEN, BLUE, YELLOW, ORANGE, RESET = "\033[91m", "\033[92m", "\033[94m", "\033[93m", "\033[38;5;208m", "\033[0m"     
    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')     
    batch_size, in_channel, out_channel, height, width = 1, 16, 32, 32, 32 
    inputs = torch.randn((batch_size, in_channel, height, width)).to(device)
 
    module = SimConv(in_channel, out_channel).to(device)  

    outputs = module(inputs)
    print(GREEN + f'inputs.size:{inputs.size()} outputs.size:{outputs.size()}' + RESET)

    print(ORANGE)    
    flops, macs, _ = calculate_flops(model=module,
                                     input_shape=(batch_size, in_channel, height, width),     
                                     output_as_string=True, 
                                     output_precision=4,    
                                     print_detailed=True)   
    print(RESET)     
