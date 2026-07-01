import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .dual_branch_fusion import DualBranchDehazingBlock

class SinusoidalPositionEmbeddings(nn.Module):
    """Sinusoidal position embeddings for time steps."""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings

class FogDensityEstimator(nn.Module):
    """
    Combined physical-先验 (DCP) and CNN-based fog density estimator.
    Predicts spatial fog density maps in [0, 1] range.
    """
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Normalize input to [0, 1] range for physical calculations
        x_norm = (x + 1.0) / 2.0
        x_norm = torch.clamp(x_norm, 0.0, 1.0)
        
        # Calculate dark channel map
        dark_channel = torch.min(x_norm, dim=1, keepdim=True)[0]
        
        # Learned density map
        fog_density = self.conv(x_norm)
        
        # Weighted combination of learnable and physical prior features
        return fog_density * 0.7 + dark_channel * 0.3

class EnhancedDownBlock(nn.Module):
    """UNet Down-sampling block containing the DualBranchDehazingBlock."""
    def __init__(self, in_ch, out_ch, time_emb_dim, enable_mamba=True, enable_cab=True, enable_fusion=True):
        super().__init__()
        self.transform = nn.Conv2d(in_ch, in_ch, 4, 2, 1)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.bnorm1 = nn.GroupNorm(32, out_ch)
        self.bnorm2 = nn.GroupNorm(32, out_ch)
        self.relu = nn.ReLU()

        self.dual_branch = DualBranchDehazingBlock(
            out_ch, enable_mamba=enable_mamba, enable_cab=enable_cab, enable_fusion=enable_fusion
        )

    def forward(self, x, t, fog_density=None):
        x = self.transform(x)
        h = self.bnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        h = self.bnorm2(self.relu(self.conv2(h)))

        return self.dual_branch(h, fog_map_cache=fog_density)

class EnhancedUpBlock(nn.Module):
    """UNet Up-sampling block containing the DualBranchDehazingBlock."""
    def __init__(self, in_ch, out_ch, time_emb_dim, enable_mamba=True, enable_cab=True, enable_fusion=True):
        super().__init__()
        self.transform = nn.ConvTranspose2d(in_ch, out_ch, 4, 2, 1)
        self.conv1 = nn.Conv2d(out_ch * 2, out_ch, 3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.time_mlp = nn.Linear(time_emb_dim, out_ch)
        self.bnorm1 = nn.GroupNorm(32, out_ch)
        self.bnorm2 = nn.GroupNorm(32, out_ch)
        self.relu = nn.ReLU()

        self.dual_branch = DualBranchDehazingBlock(
            out_ch, enable_mamba=enable_mamba, enable_cab=enable_cab, enable_fusion=enable_fusion
        )

    def forward(self, x, skip_x, t, fog_density=None):
        x = self.transform(x)
        x = torch.cat((x, skip_x), dim=1)
        h = self.bnorm1(self.relu(self.conv1(x)))
        time_emb = self.relu(self.time_mlp(t))
        time_emb = time_emb[(..., ) + (None, ) * 2]
        h = h + time_emb
        h = self.bnorm2(self.relu(self.conv2(h)))

        return self.dual_branch(h, fog_map_cache=fog_density)

class ModularUNet(nn.Module):
    """Modular UNet backbone featuring customizable Mamba/CAB blocks."""
    def __init__(self,
                 image_channels=3,
                 down_channels=(64, 128, 256, 512, 1024),
                 up_channels=(1024, 512, 256, 128, 64),
                 time_emb_dim=32,
                 use_fog_estimation=True,
                 enable_mamba=True,
                 enable_cab=True,
                 enable_fusion=True):
        super().__init__()

        self.use_fog_estimation = use_fog_estimation

        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.ReLU()
        )

        if use_fog_estimation:
            self.fog_estimator = FogDensityEstimator()

        self.conv0 = nn.Conv2d(image_channels*2, down_channels[0], 3, padding=1)

        self.downs = nn.ModuleList([
            EnhancedDownBlock(down_channels[i], down_channels[i+1], time_emb_dim,
                              enable_mamba=enable_mamba, enable_cab=enable_cab, enable_fusion=enable_fusion)
            for i in range(len(down_channels)-1)
        ])

        self.ups = nn.ModuleList([
            EnhancedUpBlock(up_channels[i], up_channels[i+1], time_emb_dim,
                            enable_mamba=enable_mamba, enable_cab=enable_cab, enable_fusion=enable_fusion)
            for i in range(len(up_channels)-1)
        ])

        self.output = nn.Conv2d(up_channels[-1], image_channels, 1)

    def forward(self, x, timestep, condition):
        t = self.time_mlp(timestep)

        fog_density = None
        if self.use_fog_estimation:
            fog_density = self.fog_estimator(condition)

        x = torch.cat([x, condition], dim=1)
        x = self.conv0(x)
        
        skips = [x]

        # Down-sampling path
        for down in self.downs:
            x = down(x, t, fog_density)
            skips.append(x)
            
        skips.pop()

        # Up-sampling path
        for up in self.ups:
            skip_x = skips.pop()
            x = up(x, skip_x, t, fog_density)

        return self.output(x)

class FogDensityEvaluator(nn.Module):
    """Pure physical Dark Channel Prior (DCP) evaluation (without learnable parameters)."""
    def __init__(self, patch_size=7):
        super().__init__()
        self.patch_size = patch_size

    def dark_channel(self, x):
        pad = self.patch_size // 2
        x_pad = F.pad(x, (pad, pad, pad, pad), mode='reflect')
        x_unfold = F.unfold(x_pad, self.patch_size, stride=1)
        B, C, L = x_unfold.shape
        C_orig = x.shape[1]
        dark = x_unfold.view(B, C_orig, -1, L).min(dim=1)[0].min(dim=1, keepdim=True)[0]
        return dark.view(B, 1, x.shape[2], x.shape[3])

    def forward(self, x):
        x_norm = (x + 1.0) / 2.0
        x_norm = torch.clamp(x_norm, 0.0, 1.0)
        dc = self.dark_channel(x_norm)
        fog_density = dc.mean(dim=(1, 2, 3)) 
        return fog_density

class AdaptiveDiffusionSampler(nn.Module):
    """Adaptive Diffusion step selection scheduler based on physical fog density evaluation."""
    def __init__(self,
                 max_steps=50,
                 light_fog_steps=10,
                 medium_fog_steps=25,
                 heavy_fog_steps=50,
                 light_threshold=0.3,
                 medium_threshold=0.6,
                 enable_adaptive=True,
                 num_diffusion_steps=1000):
        super().__init__()
        self.max_steps = max_steps
        self.light_fog_steps = light_fog_steps
        self.medium_fog_steps = medium_fog_steps
        self.heavy_fog_steps = heavy_fog_steps
        self.light_threshold = light_threshold
        self.medium_threshold = medium_threshold
        self.enable_adaptive = enable_adaptive

        self.fog_evaluator = FogDensityEvaluator()

        # Compute alpha cumulative product for scheduling
        betas = torch.linspace(0.0001, 0.02, num_diffusion_steps)
        alphas = 1 - betas
        self.register_buffer('alphas_cumprod', torch.cumprod(alphas, dim=0))

    def select_num_steps(self, fog_density):
        if not self.enable_adaptive:
            return self.max_steps

        steps = torch.where(
            fog_density < self.light_threshold,
            torch.tensor(self.light_fog_steps, device=fog_density.device),
            torch.where(
                fog_density < self.medium_threshold,
                torch.tensor(self.medium_fog_steps, device=fog_density.device),
                torch.tensor(self.heavy_fog_steps, device=fog_density.device)
            )
        )
        return steps

    def forward(self, x):
        fog_density = self.fog_evaluator(x)
        num_steps = self.select_num_steps(fog_density)
        return fog_density, num_steps

class ModularGaussianDiffusion(nn.Module):
    """Gaussian Diffusion engine supporting both standard and physical prior-based adaptive sampling."""
    def __init__(self, model, timesteps=1000, beta_start=0.0001, beta_end=0.02,
                 use_adaptive_sampling=True):
        super().__init__()
        self.model = model
        self.timesteps = timesteps
        self.use_adaptive_sampling = use_adaptive_sampling

        if use_adaptive_sampling:
            self.adaptive_sampler = AdaptiveDiffusionSampler(
                enable_adaptive=True, num_diffusion_steps=timesteps
            )

        self.register_buffer('betas', torch.linspace(beta_start, beta_end, timesteps))
        self.register_buffer('alphas', 1. - self.betas)
        self.register_buffer('alphas_cumprod', torch.cumprod(self.alphas, dim=0))
        self.register_buffer('alphas_cumprod_prev', torch.cat([torch.tensor([1.0]), self.alphas_cumprod[:-1]]))

        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(self.alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - self.alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas', torch.sqrt(1.0 / self.alphas))
        self.register_buffer('posterior_variance', self.betas * (1. - self.alphas_cumprod_prev) / (1. - self.alphas_cumprod))

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = self.sqrt_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x_start.device)
        sqrt_one_minus_alphas_cumprod_t = self.sqrt_one_minus_alphas_cumprod[t].reshape(-1, 1, 1, 1).to(x_start.device)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def p_losses(self, x_start, t, condition, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)

        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        predicted_noise = self.model(x_noisy, t, condition)

        loss = F.mse_loss(noise, predicted_noise)
        return loss

    @torch.no_grad()
    def p_sample(self, x, t, condition):
        device = x.device
        
        sqrt_recip_alphas_cumprod_t = torch.sqrt(1.0 / self.alphas_cumprod[t]).reshape(-1, 1, 1, 1).to(device)
        sqrt_recipm1_alphas_cumprod_t = torch.sqrt(1.0 / self.alphas_cumprod[t] - 1.0).reshape(-1, 1, 1, 1).to(device)
        
        pred_noise = self.model(x, t, condition)
        pred_x0 = sqrt_recip_alphas_cumprod_t * x - sqrt_recipm1_alphas_cumprod_t * pred_noise
        pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)
        
        posterior_mean_coef1 = (self.betas[t] * torch.sqrt(self.alphas_cumprod_prev[t]) / (1. - self.alphas_cumprod[t])).reshape(-1, 1, 1, 1).to(device)
        posterior_mean_coef2 = ((1. - self.alphas_cumprod_prev[t]) * torch.sqrt(self.alphas[t]) / (1. - self.alphas_cumprod[t])).reshape(-1, 1, 1, 1).to(device)
        
        model_mean = posterior_mean_coef1 * pred_x0 + posterior_mean_coef2 * x

        if t[0] == 0:
            return model_mean
        else:
            posterior_variance_t = self.posterior_variance[t].reshape(-1, 1, 1, 1).to(device)
            noise = torch.randn_like(x)
            return model_mean + torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample(self, condition, shape, adaptive_steps=None, eta=0.0):
        """
        Runs acceleration engine using DDIM (eta=0) or standard DDPM (1000 steps).
        """
        device = condition.device
        b = shape[0]
        img = torch.randn(shape, device=device)

        if self.use_adaptive_sampling and adaptive_steps is None:
            _, num_steps_tensor = self.adaptive_sampler(condition)
            adaptive_steps = num_steps_tensor.max().item()

        steps = adaptive_steps if adaptive_steps is not None else self.timesteps

        if steps < self.timesteps:
            import numpy as np
            c = self.timesteps // steps
            timesteps_to_use = (np.arange(0, steps) * c).round().astype(np.int64)[::-1].copy()
            
            for i, t in enumerate(timesteps_to_use):
                t_tensor = torch.full((b,), t, device=device, dtype=torch.long)
                t_prev = timesteps_to_use[i + 1] if i < len(timesteps_to_use) - 1 else -1

                predicted_noise = self.model(img, t_tensor, condition)

                alpha_t = self.alphas_cumprod[t]
                alpha_prev = self.alphas_cumprod[t_prev] if t_prev >= 0 else torch.tensor(1.0, device=device)

                pred_x0 = (img - torch.sqrt(1 - alpha_t) * predicted_noise) / torch.sqrt(alpha_t)
                pred_x0 = torch.clamp(pred_x0, -1.0, 1.0)

                sigma_t = eta * torch.sqrt((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev))
                variance_term = torch.clamp(1 - alpha_prev - sigma_t**2, min=0.0)
                dir_xt = torch.sqrt(variance_term) * predicted_noise
                
                noise = torch.randn_like(img) if (t_prev >= 0 and eta > 0) else 0.
                img = torch.sqrt(alpha_prev) * pred_x0 + dir_xt + sigma_t * noise
        else:
            timesteps_to_use = list(range(0, self.timesteps))[::-1]
            for i in timesteps_to_use:
                img = self.p_sample(img, torch.full((b,), i, device=device, dtype=torch.long), condition)

        return img

__all__ = [
    'ModularUNet',
    'ModularGaussianDiffusion',
    'AdaptiveDiffusionSampler'
]
