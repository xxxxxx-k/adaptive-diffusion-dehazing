import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False
    print("WARNING: mamba_ssm not found! Falling back to Dummy Mamba for local testing. Performance will be degraded.")

class FogAwareMambaBranch(nn.Module):
    """
    Fog-Aware Mamba branch with 4-directional scanning and physical prior modulation.
    Injects the estimated physical fog density map into the states to achieve adaptive representation.
    """
    def __init__(self, channels):
        super().__init__()
        self.channels = channels
        self.norm = nn.LayerNorm(channels)
        
        if HAS_MAMBA:
            # 4-directional scanning Mamba blocks
            self.mamba_forward = Mamba(d_model=channels, d_state=16, d_conv=3, expand=1)
            self.mamba_reverse = Mamba(d_model=channels, d_state=16, d_conv=3, expand=1)
            self.mamba_t_forward = Mamba(d_model=channels, d_state=16, d_conv=3, expand=1)
            self.mamba_t_reverse = Mamba(d_model=channels, d_state=16, d_conv=3, expand=1)
            
            # Prior injection network for B and C matrices
            self.fog_proj_B = nn.Linear(1, channels)
            self.bc_prior_injector = nn.Sequential(
                nn.Linear(1, channels),
                nn.SiLU(),
                nn.Linear(channels, channels)
            )
        else:
            # Fallback for systems without CUDA/mamba_ssm installed
            self.proj_in = nn.Linear(channels, channels * 2)
            self.conv = nn.Conv2d(channels, channels, 3, 1, 1, groups=channels)
            
        self.proj_out = nn.Linear(channels, channels)

    def forward(self, x, fog_map_cache=None):
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        x_flat = x.flatten(2).transpose(1, 2)  # [B, H*W, C]
        x_norm = self.norm(x_flat)
        
        if HAS_MAMBA:
            # Physical prior injection into B and C selection parameters
            if fog_map_cache is not None:
                # Resize fog map to match current spatial dimensions
                if fog_map_cache.shape[2:] != (H, W):
                    fog_map = F.interpolate(fog_map_cache, size=(H, W), mode='bilinear', align_corners=False)
                else:
                    fog_map = fog_map_cache
                
                fog_feat_seq = fog_map.flatten(2).transpose(1, 2)  # [B, H*W, 1]
                bc_prior = self.bc_prior_injector(fog_feat_seq)  # [B, H*W, C]
                # Scale and shift the sequence features based on physical priors
                x_norm = x_norm * (1.0 + bc_prior) + bc_prior

            # 4-directional sequences
            x_f = x_norm
            x_r = torch.flip(x_norm, dims=[1])
            x_t = x_norm.view(B, H, W, C).transpose(1, 2).reshape(B, H*W, C)
            x_tr = torch.flip(x_t, dims=[1])
            
            # Bidirectional scanning processing
            y_f = self.mamba_forward(x_f)
            y_r = torch.flip(self.mamba_reverse(x_r), dims=[1])
            y_t = self.mamba_t_forward(x_t).view(B, W, H, C).transpose(1, 2).reshape(B, H*W, C)
            y_tr = torch.flip(self.mamba_t_reverse(x_tr), dims=[1]).view(B, W, H, C).transpose(1, 2).reshape(B, H*W, C)
            
            # Combine scanning features using average fusion to prevent variance inflation
            y_fused = (y_f + y_r + y_t + y_tr) / 4.0
            
            # Global feature level modulation
            if fog_map_cache is not None:
                fog_feat_global = fog_map_cache.view(B, 1, -1).mean(dim=2)  # [B, 1]
                mod_factor = torch.sigmoid(self.fog_proj_B(fog_feat_global)).unsqueeze(1)  # [B, 1, C]
                y_fused = y_fused * (1.0 + mod_factor)
                
            out = self.proj_out(y_fused)
        else:
            # Fallback simple gated convolution block
            x_proj, gate = self.proj_in(x_norm).chunk(2, dim=-1)
            x_proj = x_proj.reshape(B, H, W, C).permute(0, 3, 1, 2)
            x_proj = self.conv(x_proj)
            x_proj = x_proj.permute(0, 2, 3, 1).reshape(B, H*W, C)
            out = self.proj_out(x_proj * F.silu(gate))
            
        return out.reshape(B, H, W, C).permute(0, 3, 1, 2)
