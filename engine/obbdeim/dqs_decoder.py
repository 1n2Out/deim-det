import torch
import torch.nn.functional as F
    
from ..core import register
from ..deim.dqs_dfine_decoder import CGFE, LightDMG, MultiScaleFeature
from .decoder import OBBDFINETransformer 
from .denoising import get_contrastive_denoising_training_group  
    
   
@register()
class DQSOBBDFINETransformer(OBBDFINETransformer):
    """OBB D-FINE decoder with DQS density features and dynamic query selection.""" 
   
    def __init__(
        self,    
        *args,
        using_densitymap_iter=10000,
        densitymap_temperature=10,
        query_factor=3,   
        min_query_num=100, 
        max_query_num=300,   
        using_dynamic_query=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)    
        self.LDMG = LightDMG(self.hidden_dim, self.feat_strides[0]) 
        self.multiscale = MultiScaleFeature(self.hidden_dim, scale=self.num_levels)    
        self.CGFE = CGFE(self.hidden_dim, reduction_ratio=16, num_feature_levels=self.num_levels)
        self.iter = 0     
        self.using_densitymap_iter = using_densitymap_iter  
        self.densitymap_temperature = densitymap_temperature
        self.query_factor = query_factor     
        self.min_query_num = min_query_num
        self.max_query_num = max_query_num    
        self.using_dynamic_query = using_dynamic_query  

    def convert_to_deploy(self):     
        super().convert_to_deploy()   
        self.using_densitymap_iter = 0
        self.iter = 0
  
    def _select_topk_density(self, memory, logits, anchors, density_memory, topk):
        valid = torch.isfinite(anchors).all(dim=-1)
        if self.query_select_method == "one2many":
            ranking = logits.masked_fill(~valid.unsqueeze(-1), -torch.inf)
            _, indices = torch.topk(ranking.flatten(1), topk, dim=-1)     
            indices = indices // logits.shape[-1]   
        elif self.query_select_method == "agnostic":
            ranking = logits.squeeze(-1).masked_fill(~valid, -torch.inf)  
            _, indices = torch.topk(ranking, topk, dim=-1)
        else:     
            scores = logits.max(-1).values  
            if self.iter < self.using_densitymap_iter:    
                ranking = scores
            else:  
                density_memory = density_memory.pow(1 / self.densitymap_temperature)
                density_memory = density_memory / density_memory.amax(dim=1, keepdim=True).clamp_min(1e-6) 
                ranking = scores * density_memory   
            ranking = ranking.masked_fill(~valid, -torch.inf)   
            _, indices = torch.topk(ranking, topk, dim=-1) 
        gather = indices.unsqueeze(-1)
        top_anchors = anchors.gather(1, gather.expand(-1, -1, anchors.shape[-1]))  
        top_logits = logits.gather(1, gather.expand(-1, -1, logits.shape[-1])) if self.training else None
        top_memory = memory.gather(1, gather.expand(-1, -1, memory.shape[-1]))   
        return top_memory, top_logits, top_anchors

    def _get_decoder_input(self, memory, spatial_shapes, denoising_logits=None, denoising_bbox_unact=None, density_map=None):   
        if self.training or self.eval_spatial_size is None:    
            anchors, valid_mask = self._generate_anchors(spatial_shapes, device=memory.device)    
        else:
            anchors, valid_mask = self.anchors, self.valid_mask     
        if memory.shape[0] > 1: 
            anchors = anchors.repeat(memory.shape[0], 1, 1) 
        memory = valid_mask.to(memory.dtype) * memory   
        output_memory = self.enc_output(memory)
        enc_logits = self.enc_score_head(output_memory)     

        density_memory = []
        pooled = density_map
        for level, stride in enumerate(self.feat_strides):
            step = stride if level == 0 else stride // self.feat_strides[level - 1]     
            pooled = F.avg_pool2d(pooled, step, step)
            density_memory.append(pooled.flatten(2).transpose(1, 2))
        density_memory = torch.cat(density_memory, dim=1).squeeze(-1)
        top_memory, top_logits, top_anchors = self._select_topk_density(     
            output_memory, enc_logits, anchors, density_memory, self.num_queries
        )  
        top_bbox_unact = self.enc_bbox_head(top_memory) + top_anchors
        enc_boxes = [torch.sigmoid(top_bbox_unact)] if self.training else []
        enc_logits_list = [top_logits] if self.training else []     
        content = self.tgt_embed.weight.unsqueeze(0).expand(memory.shape[0], -1, -1) if self.learn_query_content else top_memory.detach()   
        top_bbox_unact = top_bbox_unact.detach()  
        if denoising_bbox_unact is not None:     
            top_bbox_unact = torch.cat([denoising_bbox_unact, top_bbox_unact], dim=1)
            content = torch.cat([denoising_logits, content], dim=1) 
        return content, top_bbox_unact, enc_boxes, enc_logits_list, enc_logits
   
    def init_attn_mask(self, bs, num_queries_list, device, dn_size=0):    
        mask = torch.zeros((bs * self.nhead, dn_size + self.num_queries, dn_size + self.num_queries), dtype=torch.bool, device=device)   
        for i, query_count in enumerate(num_queries_list):
            start = dn_size + int(query_count)     
            mask[i * self.nhead:(i + 1) * self.nhead, start:, dn_size: start] = True
        return mask

    def forward(self, feats, targets=None):
        memory, spatial_shapes = self._get_encoder_input(feats)
        h, w = spatial_shapes[0]    
        shallow = memory[:, :h * w].transpose(1, 2).reshape(memory.shape[0], memory.shape[2], h, w)    
        density_features, density_map = self.LDMG(shallow)   
        memory = self.CGFE(self.multiscale(density_features), memory, spatial_shapes)
 
        num_queries_list = None    
        if self.using_dynamic_query:    
            counts = (density_map.sum(dim=(1, 2, 3)) * self.query_factor).detach().to(torch.int64)
            num_queries_list = counts.clamp(self.min_query_num, self.max_query_num).tolist()
            self.num_queries = max(num_queries_list)    
        else:     
            num_queries_list = None  
        self.iter += 1     
  
        if self.training and self.num_denoising > 0:   
            dn_logits, dn_boxes, attn_mask, dn_meta = get_contrastive_denoising_training_group(  
                targets, self.num_classes, self.num_queries, self.denoising_class_embed,
                num_denoising=self.num_denoising, label_noise_ratio=self.label_noise_ratio, 
                box_noise_scale=self.box_noise_scale, noise_mode=self.denoising_type,     
            )
        else:   
            dn_logits = dn_boxes = attn_mask = dn_meta = None
     
        if num_queries_list is not None and memory.shape[0] > 1:   
            dn_size = int(dn_meta["dn_num_split"][0]) if dn_meta else 0
            attn_mask = self.init_attn_mask(memory.shape[0], num_queries_list, memory.device, dn_size)     

        init_content, init_ref, enc_boxes, enc_logits, enc_outputs_logits = self._get_decoder_input(
            memory, spatial_shapes, dn_logits, dn_boxes, density_map
        )   
        out_boxes, out_logits, out_corners, out_refs, pre_boxes, pre_logits = self.decoder(
            init_content, init_ref, memory, spatial_shapes, self.dec_bbox_head, self.dec_angle_head,
            self.dec_score_head, self.query_pos_head, self.pre_bbox_head, self.integral, self.up,
            self.reg_scale, self.angle_factor, attn_mask=attn_mask, dn_meta=dn_meta,
        )  

        if self.training and dn_meta is not None:    
            dn_pre_logits, pre_logits = torch.split(pre_logits, dn_meta["dn_num_split"], dim=1)
            dn_pre_boxes, pre_boxes = torch.split(pre_boxes, dn_meta["dn_num_split"], dim=1)
            dn_out_logits, out_logits = torch.split(out_logits, dn_meta["dn_num_split"], dim=2)
            dn_out_boxes, out_boxes = torch.split(out_boxes, dn_meta["dn_num_split"], dim=2) 
            dn_out_corners, out_corners = torch.split(out_corners, dn_meta["dn_num_split"], dim=2)
            dn_out_refs, out_refs = torch.split(out_refs, dn_meta["dn_num_split"], dim=2)
   
        out = {"pred_logits": out_logits[-1], "pred_boxes": out_boxes[-1], "num_queries_list": num_queries_list}
        if self.training:   
            out.update({"pred_corners": out_corners[-1], "ref_points": out_refs[-1], "up": self.up, 
                        "reg_scale": self.reg_scale, "pred_densitymap": density_map})
        if self.training and self.aux_loss:   
            out["aux_outputs"] = self._set_aux_loss2(out_logits[:-1], out_boxes[:-1], out_corners[:-1], out_refs[:-1], out_corners[-1], out_logits[-1], out_boxes[-1])   
            out["enc_aux_outputs"] = self._set_aux_loss(enc_logits, enc_boxes)
            out["pre_outputs"] = {"pred_logits": pre_logits, "pred_boxes": pre_boxes}     
            out["enc_meta"] = {"class_agnostic": self.query_select_method == "agnostic"}   
            if dn_meta is not None:
                out["dn_outputs"] = self._set_aux_loss2(dn_out_logits, dn_out_boxes, dn_out_corners, dn_out_refs, dn_out_corners[-1], dn_out_logits[-1], dn_out_boxes[-1])
                out["dn_pre_outputs"] = {"pred_logits": dn_pre_logits, "pred_boxes": dn_pre_boxes}
                out["dn_meta"] = dn_meta
            out["enc_outputs_logits"] = enc_outputs_logits    
        return out
