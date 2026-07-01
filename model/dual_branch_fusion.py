import torch
import torch.nn as nn
import torch.nn.functional as F
from .mamba_block import FogAwareMambaBranch

class ChannelAttention(nn.Module):
    """Standard channel attention mechanism for weighting features along channels."""
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))

class LightweightCAB(nn.Module):
    """
    Lightweight Channel Attention Block (CAB).
    Combines depthwise-separable convolution, dilated convolution, and channel attention.
    """
    def __init__(self, channels, reduction=2):
        super().__init__()
        mid_channels = channels // reduction
        self.conv = nn.Sequential(
            nn.Conv2d(channels, mid_channels, 1, 1, 0),
            nn.Conv2d(mid_channels, mid_channels, 3, 1, 1, groups=mid_channels),
            nn.GELU(),
            nn.Conv2d(mid_channels, channels, 1, 1, 0),
            nn.Conv2d(channels, channels, 3, 1, 2, groups=channels, dilation=2)
        )
        self.ca = ChannelAttention(channels)

    def forward(self, x):
        return self.ca(self.conv(x))

class FogGatedFusion(nn.Module):
    """
    Gated fusion mechanism based on physical fog density map.
    Fuses features from the Mamba branch and CAB branch dynamically.
    """
    def __init__(self, channels):
        super().__init__()
        self.gate_conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )
        self.fusion = nn.Conv2d(channels * 2, channels, 1)

    def forward(self, mamba_feat, cab_feat, fog_map_cache):
        # Generate gating map based on physical fog density map
        gate = self.gate_conv(fog_map_cache)
        # Gate blend: higher fog triggers more Mamba, lower fog triggers more CAB
        fused = torch.cat([mamba_feat * gate, cab_feat * (1.0 - gate)], dim=1)
        return self.fusion(fused)

class DualBranchDehazingBlock(nn.Module):
    """
    Dual-Branch collaborative dehazing block integrating the physical prior-gated
    State Space Model (SSM) branch and the Lightweight CAB branch.
    """
    def __init__(self, channels, enable_mamba=True, enable_cab=True, enable_fusion=True):
        super().__init__()
        self.enable_mamba = enable_mamba
        self.enable_cab = enable_cab
        self.enable_fusion = enable_fusion

        if enable_mamba:
            self.mamba_branch = FogAwareMambaBranch(channels)
        if enable_cab:
            self.cab_branch = LightweightCAB(channels)

        if enable_fusion and enable_mamba and enable_cab:
            self.fusion = FogGatedFusion(channels)
        elif enable_mamba or enable_cab:
            self.simple_fusion = nn.Conv2d(channels, channels, 1)

    def forward(self, x, fog_map_cache=None):
        # x: [B, C, H, W]
        # fog_map_cache: estimated fog density map [B, 1, H, W]

        # Dynamic bilinear interpolation to match spatial resolution
        if fog_map_cache is not None and fog_map_cache.shape[2:] != x.shape[2:]:
            fog_map_cache = F.interpolate(fog_map_cache, size=x.shape[2:], mode='bilinear', align_corners=False)

        if self.enable_fusion and self.enable_mamba and self.enable_cab:
            if fog_map_cache is None:
                # Local fallback estimator if no external cache is provided
                fog_map_cache = -F.max_pool2d(-x, 7, stride=1, padding=3).min(dim=1, keepdim=True)[0]
            
            mamba_out = self.mamba_branch(x, fog_map_cache=fog_map_cache) if self.enable_mamba else 0
            cab_out = self.cab_branch(x) if self.enable_cab else 0
            
            out = self.fusion(mamba_out, cab_out, fog_map_cache)
        elif self.enable_mamba and self.enable_cab:
            mamba_out = self.mamba_branch(x, fog_map_cache=fog_map_cache)
            cab_out = self.cab_branch(x)
            out = self.simple_fusion(mamba_out + cab_out)
        elif self.enable_mamba:
            out = self.mamba_branch(x, fog_map_cache=fog_map_cache)
        elif self.enable_cab:
            out = self.cab_branch(x)
        else:
            out = x

        return x + out
