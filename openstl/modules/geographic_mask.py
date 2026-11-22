import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

class GeographicSpatialMask(nn.Module):
    """
    基于地理位置的TEC空间掩码
    
    TEC数据特点：
    - 纬度范围: 87.5° 到 -85° (步长2.5°)
    - 经度范围: -165° 到 180° (步长5°)
    - 网格大小: 70x70
    - 高纬度区域TEC变化更剧烈，需要更高权重
    """
    
    def __init__(self, height=70, width=70, mask_strength=0.5):
        super().__init__()
        self.height = height
        self.width = width
        self.mask_strength = mask_strength
        
        # 创建基于纬度的地理掩码
        self.register_buffer('geographic_mask', self._create_geographic_mask())
        
    def _create_geographic_mask(self):
        """创建基于地理位置的掩码"""
        mask = torch.ones(self.height, self.width)
        
        # 计算每个网格点的纬度
        for i in range(self.height):
            lat = 87.5 - i * 2.5  # 纬度值 (87.5° 到 -85°)
            
            if lat > 60:  # 高纬度区域 (北极附近)
                # TEC变化剧烈，给予较高权重
                mask[i, :] = 0.9
            elif lat > 30:  # 中高纬度区域
                # 中等权重
                mask[i, :] = 1.0
            elif lat > -30:  # 中低纬度区域 (赤道附近)
                # 赤道区域TEC值最高，给予最高权重
                mask[i, :] = 1.2
            elif lat > -60:  # 中高纬度区域 (南半球)
                # 中等权重
                mask[i, :] = 1.0
            else:  # 高纬度区域 (南极附近)
                # TEC值较低，给予较低权重
                mask[i, :] = 0.7
        
        # 应用掩码强度
        mask = 1.0 + self.mask_strength * (mask - 1.0)
        
        return mask
    
    def forward(self, x=None):
        """
        返回地理空间掩码
        
        Args:
            x: 输入张量 (可选，为了接口一致性)
            
        Returns:
            mask: 地理空间掩码 [height, width]
        """
        return self.geographic_mask

class AdaptiveGeographicMask(nn.Module):
    """
    自适应地理空间掩码
    结合固定地理特征和动态调整
    """
    
    def __init__(self, height=70, width=70, dim=256, mask_strength=0.5):
        super().__init__()
        self.height = height
        self.width = width
        self.mask_strength = mask_strength
        
        # 基础地理掩码
        self.base_geographic_mask = GeographicSpatialMask(height, width, mask_strength)
        
        # 自适应调整网络
        self.adaptive_net = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.ReLU(),
            nn.Linear(dim // 4, height * width),
            nn.Sigmoid()
        )
        
        # 融合权重
        self.fusion_weight = nn.Parameter(torch.tensor(0.5))
        
    def forward(self, x):
        """
        生成自适应地理掩码
        
        Args:
            x: 输入特征 [batch, seq_len, height*width, dim] 或 [batch, height*width, dim]
            
        Returns:
            mask: 自适应地理掩码 [batch, height*width]
        """
        batch_size = x.shape[0]
        
        # 获取基础地理掩码
        base_mask = self.base_geographic_mask().flatten()  # [height*width]
        base_mask = base_mask.unsqueeze(0).expand(batch_size, -1)  # [batch, height*width]
        
        # 生成自适应调整
        if len(x.shape) == 4:  # [batch, seq_len, height*width, dim]
            # 取时间平均
            x_avg = x.mean(dim=1)  # [batch, height*width, dim]
            x_flat = x_avg.view(batch_size, -1, x_avg.shape[-1])  # [batch, height*width, dim]
        else:  # [batch, height*width, dim]
            x_flat = x.view(batch_size, -1, x.shape[-1])
        
        # 计算自适应权重
        adaptive_weights = self.adaptive_net(x_flat.view(batch_size, -1))  # [batch, height*width]
        
        # 融合基础掩码和自适应权重
        fusion_weight = torch.sigmoid(self.fusion_weight)
        final_mask = fusion_weight * base_mask + (1 - fusion_weight) * adaptive_weights
        
        return final_mask

class RegionalGeographicMask(nn.Module):
    """
    区域化地理空间掩码
    将全球分为不同区域，每个区域有不同的掩码策略
    """
    
    def __init__(self, height=70, width=70, mask_strength=0.5):
        super().__init__()
        self.height = height
        self.width = width
        self.mask_strength = mask_strength
        
        # 定义区域掩码
        self.register_buffer('regional_mask', self._create_regional_mask())
        
    def _create_regional_mask(self):
        """创建区域化地理掩码"""
        mask = torch.ones(self.height, self.width)
        
        for i in range(self.height):
            lat = 87.5 - i * 2.5  # 纬度值
            
            for j in range(self.width):
                lon = -165 + j * 5  # 经度值
                
                # 根据经纬度定义不同区域
                if lat > 60:  # 北极区域
                    mask[i, j] = 0.9
                elif lat > 30:  # 北半球中高纬度
                    if -120 <= lon <= -60:  # 北美区域
                        mask[i, j] = 1.1
                    elif 0 <= lon <= 60:  # 欧洲区域
                        mask[i, j] = 1.0
                    elif 120 <= lon <= 180:  # 亚洲区域
                        mask[i, j] = 1.2
                    else:
                        mask[i, j] = 1.0
                elif lat > -30:  # 赤道区域
                    mask[i, j] = 1.3  # 赤道区域TEC值最高
                elif lat > -60:  # 南半球中高纬度
                    mask[i, j] = 1.0
                else:  # 南极区域
                    mask[i, j] = 0.7
        
        # 应用掩码强度
        mask = 1.0 + self.mask_strength * (mask - 1.0)
        
        return mask
    
    def forward(self, x=None):
        """返回区域化地理掩码"""
        return self.regional_mask

def create_geographic_mask(mask_type='basic', height=70, width=70, **kwargs):
    """
    创建地理空间掩码的工厂函数
    
    Args:
        mask_type: 掩码类型 ('basic', 'adaptive', 'regional')
        height: 高度
        width: 宽度
        **kwargs: 其他参数
        
    Returns:
        地理空间掩码模块
    """
    if mask_type == 'basic':
        return GeographicSpatialMask(height, width, **kwargs)
    elif mask_type == 'adaptive':
        return AdaptiveGeographicMask(height, width, **kwargs)
    elif mask_type == 'regional':
        return RegionalGeographicMask(height, width, **kwargs)
    else:
        raise ValueError(f"Unknown mask_type: {mask_type}")

# 测试函数
def test_geographic_masks():
    """测试地理空间掩码"""
    print("测试地理空间掩码...")
    
    # 测试基础地理掩码
    basic_mask = GeographicSpatialMask(height=70, width=70, mask_strength=0.5)
    mask = basic_mask()
    print(f"基础地理掩码形状: {mask.shape}")
    print(f"基础地理掩码统计: min={mask.min():.3f}, max={mask.max():.3f}, mean={mask.mean():.3f}")
    
    # 测试区域化地理掩码
    regional_mask = RegionalGeographicMask(height=70, width=70, mask_strength=0.5)
    regional_mask_tensor = regional_mask()
    print(f"区域化地理掩码形状: {regional_mask_tensor.shape}")
    print(f"区域化地理掩码统计: min={regional_mask_tensor.min():.3f}, max={regional_mask_tensor.max():.3f}, mean={regional_mask_tensor.mean():.3f}")
    
    # 测试自适应地理掩码
    batch_size = 2
    seq_len = 36
    dim = 256
    x = torch.randn(batch_size, seq_len, 70*70, dim)
    
    adaptive_mask = AdaptiveGeographicMask(height=70, width=70, dim=dim, mask_strength=0.5)
    adaptive_mask_tensor = adaptive_mask(x)
    print(f"自适应地理掩码形状: {adaptive_mask_tensor.shape}")
    print(f"自适应地理掩码统计: min={adaptive_mask_tensor.min():.3f}, max={adaptive_mask_tensor.max():.3f}, mean={adaptive_mask_tensor.mean():.3f}")
    
    print("地理空间掩码测试完成！")

if __name__ == "__main__":
    test_geographic_masks()
