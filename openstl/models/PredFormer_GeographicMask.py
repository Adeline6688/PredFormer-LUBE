import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
import numpy as np
import os
from openstl.utils import measure_throughput
from fvcore.nn import FlopCountAnalysis, flop_count_table
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from openstl.modules import Attention, PreNorm, FeedForward
from openstl.modules.geographic_mask import GeographicSpatialMask, AdaptiveGeographicMask, RegionalGeographicMask
import math

class SwiGLU(nn.Module):
    def __init__(
            self,
            in_features,
            hidden_features=None,
            out_features=None,
            act_layer=nn.SiLU,
            norm_layer=None,
            bias=True,
            drop=0.,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)

        self.fc1_g = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.fc1_x = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.norm = norm_layer(hidden_features) if norm_layer is not None else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def init_weights(self):
        nn.init.ones_(self.fc1_g.bias)
        nn.init.normal_(self.fc1_g.weight, std=1e-6)

    def forward(self, x):
        x_gate = self.fc1_g(x)
        x = self.fc1_x(x)
        x = self.act(x_gate) * x
        x = self.drop1(x)
        x = self.norm(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x

class GatedTransformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., attn_dropout=0., drop_path=0.1):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                PreNorm(dim, Attention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout)),
                PreNorm(dim, SwiGLU(in_features=dim, hidden_features=mlp_dim, drop=dropout))
            ]))

        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)

class GeographicMaskedAttention(nn.Module):
    """带地理空间掩码的注意力机制"""
    def __init__(self, dim, heads=8, dim_head=64, dropout=0., mask_type='basic'):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5
        self.mask_type = mask_type

        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()
        
        # 地理空间掩码
        if mask_type == 'basic':
            self.geographic_mask = GeographicSpatialMask(height=70, width=70)
        elif mask_type == 'adaptive':
            self.geographic_mask = AdaptiveGeographicMask(height=70, width=70, dim=dim)
        elif mask_type == 'regional':
            self.geographic_mask = RegionalGeographicMask(height=70, width=70)
        else:
            raise ValueError(f"Unknown mask_type: {mask_type}")

    def forward(self, x, spatial_info=None):
        b, n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        
        # 计算注意力分数
        dots = torch.einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        
        # 应用地理空间掩码
        if self.mask_type == 'adaptive' and spatial_info is not None:
            # 自适应掩码需要输入特征
            geographic_mask = self.geographic_mask(x)
        else:
            # 基础掩码和区域掩码不需要输入
            geographic_mask = self.geographic_mask()
        
        # 将掩码应用到注意力分数上
        # 处理不同维度的掩码
        if len(geographic_mask.shape) == 1:
            # 1D掩码: [height*width] -> [batch, height*width]
            geographic_mask = geographic_mask.unsqueeze(0).expand(b, -1)
        elif len(geographic_mask.shape) == 2:
            # 2D掩码: 可能是 [height, width] 或 [batch, height*width]
            if geographic_mask.shape[0] == 70 and geographic_mask.shape[1] == 70:
                # 这是 [height, width] 形状，需要展平并扩展batch维度
                geographic_mask = geographic_mask.view(-1).unsqueeze(0).expand(b, -1)
            elif geographic_mask.shape[0] != b:
                # 这是 [1, height*width] 形状，需要扩展batch维度
                geographic_mask = geographic_mask.unsqueeze(0).expand(b, -1)
        elif len(geographic_mask.shape) == 3:
            # 3D掩码: [1, height, width] -> [batch, height*width]
            geographic_mask = geographic_mask.view(1, -1).expand(b, -1)
        else:
            # 其他情况，尝试展平
            geographic_mask = geographic_mask.view(geographic_mask.shape[0], -1)
            if geographic_mask.shape[0] != b:
                geographic_mask = geographic_mask.unsqueeze(0).expand(b, -1)
        
        # 确保掩码形状与输入匹配
        if geographic_mask.shape[1] != n:
            # 如果掩码长度不匹配，需要调整
            if geographic_mask.shape[1] == 70 * 70:  # 原始空间掩码
                geographic_mask = geographic_mask  # 保持原样
            else:
                # 如果长度不匹配，截断或填充
                if geographic_mask.shape[1] > n:
                    geographic_mask = geographic_mask[:, :n]
                else:
                    # 填充到正确长度
                    padding = torch.zeros(b, n - geographic_mask.shape[1], device=geographic_mask.device)
                    geographic_mask = torch.cat([geographic_mask, padding], dim=1)
        
        # 将掩码添加到注意力分数上（加法掩码）
        # 需要将地理掩码从 [batch, height*width] 转换为 [batch, num_patches]
        if geographic_mask.shape[1] == 70 * 70:  # 原始空间掩码
            # 从70x70网格下采样到14x14 patches
            # 每个patch对应5x5的原始网格
            patch_size = 5
            h_patches = 70 // patch_size  # 14
            w_patches = 70 // patch_size  # 14
            
            # 重塑为 [batch, 70, 70] 然后下采样
            mask_2d = geographic_mask.view(b, 70, 70)
            # 使用平均池化下采样
            mask_patches = F.avg_pool2d(mask_2d.unsqueeze(1), kernel_size=patch_size, stride=patch_size)
            mask_patches = mask_patches.squeeze(1).view(b, -1)  # [batch, 196]
        else:
            # 如果掩码已经是正确的patch数量，直接使用
            mask_patches = geographic_mask
        
        # 确保掩码形状与注意力分数匹配
        if mask_patches.shape[1] != n:
            # 如果长度不匹配，截断或填充
            if mask_patches.shape[1] > n:
                mask_patches = mask_patches[:, :n]
            else:
                padding = torch.zeros(b, n - mask_patches.shape[1], device=mask_patches.device)
                mask_patches = torch.cat([mask_patches, padding], dim=1)
        
        dots = dots + mask_patches.unsqueeze(1).unsqueeze(1)  # 广播到所有头和位置
        
        attn = dots.softmax(dim=-1)
        out = torch.einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.to_out(out)
        return out

class GeographicMaskedGatedTransformer(nn.Module):
    """带地理空间掩码的门控Transformer"""
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout=0., attn_dropout=0., drop_path=0.1, mask_type='basic'):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                GeographicMaskedAttention(dim, heads=heads, dim_head=dim_head, dropout=attn_dropout, mask_type=mask_type),
                SwiGLU(in_features=dim, hidden_features=mlp_dim, drop=dropout),
                DropPath(drop_path) if drop_path > 0. else nn.Identity(),
                DropPath(drop_path) if drop_path > 0. else nn.Identity()
            ]))
        
    def forward(self, x, spatial_info=None):
        for attn, ff, drop_path1, drop_path2 in self.layers:
            x = x + drop_path1(attn(x, spatial_info))
            x = x + drop_path2(ff(x))
        return self.norm(x)

def sinusoidal_embedding(n_channels, dim):
    pe = torch.zeros(n_channels, dim)
    position = torch.arange(0, n_channels).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, dim, 2).float() * -(torch.log(torch.tensor(10000.0)) / dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return rearrange(pe, '... -> 1 ...')

class PredFormer_GeographicMask_Model(nn.Module):
    """集成地理空间掩码的PredFormer模型"""
    def __init__(self, model_config, **kwargs):
        super().__init__()
        
        # 基础参数
        self.height = model_config['height']
        self.width = model_config['width']
        self.num_channels = model_config['in_channels']
        self.num_frames_in = model_config['pre_seq']
        self.num_frames_out = model_config['aft_seq']
        self.patch_size = model_config['patch_size']
        self.dim = model_config['dim']
        self.heads = model_config['heads']
        self.dim_head = model_config['dim_head']
        self.dropout = model_config['dropout']
        self.attn_dropout = model_config['attn_dropout']
        self.drop_path = model_config['drop_path']
        self.scale_dim = model_config['scale_dim']
        self.depth = model_config['depth']
        self.Ndepth = model_config['Ndepth']
        
        # 地理掩码参数
        self.mask_type = model_config.get('mask_type', 'basic')
        self.mask_strength = model_config.get('mask_strength', 0.5)
        
        # 计算patch数量
        self.num_patches_h = self.height // self.patch_size
        self.num_patches_w = self.width // self.patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        # Patch Embedding
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size),
            nn.Linear(self.patch_size * self.patch_size * self.num_channels, self.dim),
        )
        
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_frames_in, self.num_patches, self.dim))
        
        # 地理掩码增强的Transformer
        self.space_transformer = GeographicMaskedGatedTransformer(
            self.dim, self.Ndepth, self.heads, self.dim_head, 
            self.dim * self.scale_dim, self.dropout, self.attn_dropout, self.drop_path,
            mask_type=self.mask_type
        )
        
        self.temporal_transformer = GeographicMaskedGatedTransformer(
            self.dim, self.Ndepth, self.heads, self.dim_head, 
            self.dim * self.scale_dim, self.dropout, self.attn_dropout, self.drop_path,
            mask_type='basic'  # 时间维度使用基础地理掩码
        )
        
        # MLP head
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.num_channels * self.patch_size ** 2)
        )
        
        # 初始化权重
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        B, T, C, H, W = x.shape
        
        # Patch Embedding
        x = self.to_patch_embedding(x)
        
        # 位置编码
        x += self.pos_embedding.to(x.device)
        
        b, t, n, _ = x.shape
        
        # 空间分支（带地理空间掩码）
        x_s = rearrange(x, 'b t n d -> (b t) n d')
        x_s = self.space_transformer(x_s, spatial_info=x)
        
        # 时间分支（带地理空间掩码）
        x_s = rearrange(x_s, '(b t) ... -> b t ...', b=b)  
        x_st = x_s.permute(0, 2, 1, 3)  # b n T d        
        x_st = rearrange(x_st, 'b n t d -> (b n) t d')  
        x_st = self.temporal_transformer(x_st, spatial_info=x_s)
        
        # MLP head        
        x = self.mlp_head(x_st.reshape(-1, self.dim))
        x = x.view(B, T, self.num_patches_h, self.num_patches_w, C, self.patch_size, self.patch_size)
        x = x.permute(0, 1, 4, 2, 5, 3, 6).reshape(B, T, C, H, W)
        
        return x

class PredFormer_GeographicMask_STS(nn.Module):
    """空间-时间-空间的三阶段地理掩码增强模型"""
    def __init__(self, model_config, **kwargs):
        super().__init__()
        
        # 基础参数
        self.height = model_config['height']
        self.width = model_config['width']
        self.num_channels = model_config['in_channels']
        self.num_frames_in = model_config['pre_seq']
        self.num_frames_out = model_config['aft_seq']
        self.patch_size = model_config['patch_size']
        self.dim = model_config['dim']
        self.heads = model_config['heads']
        self.dim_head = model_config['dim_head']
        self.dropout = model_config['dropout']
        self.attn_dropout = model_config['attn_dropout']
        self.drop_path = model_config['drop_path']
        self.scale_dim = model_config['scale_dim']
        self.depth = model_config['depth']
        self.Ndepth = model_config['Ndepth']
        
        # 地理掩码参数
        self.mask_type = model_config.get('mask_type', 'basic')
        self.mask_strength = model_config.get('mask_strength', 0.5)
        
        # 计算patch数量
        self.num_patches_h = self.height // self.patch_size
        self.num_patches_w = self.width // self.patch_size
        self.num_patches = self.num_patches_h * self.num_patches_w
        
        # Patch Embedding
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)', p1=self.patch_size, p2=self.patch_size),
            nn.Linear(self.patch_size * self.patch_size * self.num_channels, self.dim),
        )
        
        # 位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, self.num_frames_in, self.num_patches, self.dim))
        
        # 三阶段地理掩码增强Transformer
        self.space_transformer_first = GeographicMaskedGatedTransformer(
            self.dim, self.Ndepth, self.heads, self.dim_head, 
            self.dim * self.scale_dim, self.dropout, self.attn_dropout, self.drop_path,
            mask_type='basic'  # 第一阶段使用基础地理掩码
        )
        
        self.temporal_transformer = GeographicMaskedGatedTransformer(
            self.dim, self.Ndepth, self.heads, self.dim_head, 
            self.dim * self.scale_dim, self.dropout, self.attn_dropout, self.drop_path,
            mask_type='regional'  # 时间维度使用区域地理掩码
        )
        
        self.space_transformer_second = GeographicMaskedGatedTransformer(
            self.dim, self.Ndepth, self.heads, self.dim_head, 
            self.dim * self.scale_dim, self.dropout, self.attn_dropout, self.drop_path,
            mask_type='adaptive'  # 第二阶段使用自适应地理掩码
        )
        
        # MLP head
        self.mlp_head = nn.Sequential(
            nn.LayerNorm(self.dim),
            nn.Linear(self.dim, self.num_channels * self.patch_size ** 2)
        )
        
        # 初始化权重
        self.apply(self._init_weights)
        
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        B, T, C, H, W = x.shape
        
        # Patch Embedding
        x = self.to_patch_embedding(x)
        x += self.pos_embedding.to(x.device)
        
        b, t, n, _ = x.shape
        x_s, x_ori = x, x 
        
        # 第一阶段：空间注意力（基础地理掩码）
        x_s = rearrange(x_s, 'b t n d -> (b t) n d')
        x_s = self.space_transformer_first(x_s, spatial_info=x_s)
        
        # 第二阶段：时间注意力（区域地理掩码）
        x_st = rearrange(x_s, '(b t) ... -> b t ...', b=b)  
        x_st = x_st.permute(0, 2, 1, 3)  # b n t d        
        x_st = rearrange(x_st, 'b n t d -> (b n) t d')  
        x_st = self.temporal_transformer(x_st, spatial_info=x_s)
        
        # 第三阶段：空间注意力（自适应地理掩码）
        x_st = rearrange(x_st, '(b n) t d -> b n t d', b=b)
        x_st = rearrange(x_st, 'b n t d -> b t n d') 
        x_sts = rearrange(x_st, 'b t n d -> (b t) n d') 
        x_sts = self.space_transformer_second(x_sts, spatial_info=x_sts)
        x_sts = rearrange(x_sts, '(b t) n d -> b t n d', b=b) 
        
        # MLP head        
        x = self.mlp_head(x_sts.reshape(-1, self.dim))
        x = x.view(B, T, self.num_patches_h, self.num_patches_w, C, self.patch_size, self.patch_size)
        x = x.permute(0, 1, 4, 2, 5, 3, 6).reshape(B, T, C, H, W)
        
        return x
