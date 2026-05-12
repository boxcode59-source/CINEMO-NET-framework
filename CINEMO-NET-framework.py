import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# --- 1. CFA-Aware Implicit Neural Representation (CINR) ---
# Implements the SIREN-based MLP with periodic sine activations [cite: 545, 566]
class SirenLayer(nn.Module):
    def __init__(self, in_f, out_f, w0=30.0, is_first=False):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.w0 = w0
        self.is_first = is_first
        self.init_weights()

    def init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.linear.in_features, 1 / self.linear.in_features)
            else:
                self.linear.weight.uniform_(-np.sqrt(6 / self.linear.in_features) / self.w0, 
                                           np.sqrt(6 / self.linear.in_features) / self.w0)

    def forward(self, x):
        # Equation (6): hl+1 = sin(Wl*hl + bl) [cite: 568]
        return torch.sin(self.w0 * self.linear(x))

class CINR_Module(nn.Module):
    def __init__(self, hidden_dim=256, num_layers=5, k_scaling=10):
        super().__init__()
        self.k = k_scaling
        # Input: Positional encoded coords (2*k*2) + Mask (3) + Spectral State (1)
        self.net = nn.Sequential(
            SirenLayer(self.k * 4 + 4, hidden_dim, is_first=True),
            *[SirenLayer(hidden_dim, hidden_dim) for _ in range(num_layers-1)],
            nn.Linear(hidden_dim, 3) # Output: Reconstructed RGB [cite: 549]
        )

    def positional_encoding(self, p):
        # Equation (5): γ(P) = [sin(2kπP), cos(2kπP)] [cite: 562]
        out = []
        for i in range(self.k):
            out.append(torch.sin(2**i * np.pi * p))
            out.append(torch.cos(2**i * np.pi * p))
        return torch.cat(out, dim=-1)

    def forward(self, coords, mask, spectral_state):
        # coords: (B, N, 2), mask: (B, N, 3), spectral_state: (B, N, 1)
        p_enc = self.positional_encoding(coords)
        x = torch.cat([p_enc, mask, spectral_state], dim=-1)
        return self.net(x)

# --- 2. Diffusion-Integrated Deep Memory Unrolled Optimization (D2MUO-Net) ---
# Implements iterative updates with Firefly-guided optimization and Diffusion denoising [cite: 590]
class D2MUO_Net(nn.Module):
    def __init__(self, iterations=10):
        super().__init__()
        self.T = iterations
        # Learnable adaptive coefficients [cite: 602, 613, 629]
        self.alpha = nn.Parameter(torch.ones(iterations))
        self.beta = nn.Parameter(torch.ones(iterations, iterations))
        self.lam = nn.Parameter(torch.ones(iterations))   # Attraction [cite: 609]
        self.mu = nn.Parameter(torch.ones(iterations))    # Memory influence [cite: 609]
        self.gamma = nn.Parameter(torch.ones(iterations)) # Memory propagation [cite: 628]
        self.delta = nn.Parameter(torch.ones(iterations)) # Update influence [cite: 628]
        
    def forward(self, y, A_op, x0):
        # x0 is the initial reconstruction from CINR [cite: 598]
        xi = x0
        mi = torch.zeros_like(xi) # Initial memory state [cite: 612]
        x_best = xi
        
        for i in range(self.T):
            # Data Consistency Update - Equation (10) [cite: 601]
            residual_sum = 0
            for j in range(i + 1):
                # AT(y - Axj) is the consistency residual [cite: 602]
                residual_sum += self.beta[i, j] * A_op.transpose(y - A_op(xi))
            xi = self.alpha[i] * xi + residual_sum
            
            # Firefly-Guided Update - Equation (11/15) [cite: 609, 195]
            # xiF: Firefly reconstruction state [cite: 610]
            xi_F = xi + self.lam[i] * (x_best - xi) + self.mu[i] * mi
            
            # Score-Based Diffusion Denoising - Equation (12/21) [cite: 621, 228]
            # Dθi represents the score-based diffusion denoiser [cite: 622]
            xi_next = self.diffusion_proximal(xi_F, i) 
            
            # Memory Propagation - Equation (13/17) [cite: 628, 204]
            mi = self.gamma[i] * mi + self.delta[i] * (xi_next - xi) 
            
            xi = xi_next
            # Track best-so-far reconstruction [cite: 611, 164]
            x_best = xi if i == 0 else x_best # Simplified logic for x_best
            
        return xi

    def diffusion_proximal(self, x, step):
        # Placeholder for the Score-Based Diffusion Network Dθi [cite: 228]
        # In a full implementation, this would be a trained U-Net score estimator
        return x 

# --- 3. FNO-based Frequency Consistency Refinement ---
# Refines spectral consistency using Fourier Neural Operators [cite: 241, 245]
class FNO_Refinement(nn.Module):
    def __init__(self, modes=16, width=64):
        super().__init__()
        self.modes = modes
        self.width = width
        # Rl: Learnable Fourier-domain kernel [cite: 252]
        self.weights = nn.Parameter(torch.complex(torch.rand(3, width, modes), torch.rand(3, width, modes)))
        # Wl: Spatial transformation matrix [cite: 252]
        self.w = nn.Conv2d(3, width, 1) 

    def forward(self, x):
        # Equation (24): Spatial to Frequency transformation [cite: 248]
        x_ft = torch.fft.rfft2(x)
        
        # Equation (25): Spectral convolution [cite: 252]
        out_ft = torch.zeros_like(x_ft)
        # Select important frequency components [cite: 254]
        out_ft[:, :, :self.modes, :self.modes] = torch.einsum("bixy,ioy->boxy", 
                                                            x_ft[:, :, :self.modes, :self.modes], 
                                                            self.weights)
        
        # Inverse Fourier Transform F-1 [cite: 252]
        x_refined = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        
        # Final refined reconstruction - Equation (25/27) [cite: 252, 263]
        # σ is the activation function [cite: 253]
        return torch.sin(self.w(x) + x_refined) 

# --- 4. Integrated CINEMO-NET Framework ---
class CINEMO_NET(nn.Module):
    def __init__(self):
        super().__init__()
        self.cinr = CINR_Module()
        self.d2muo = D2MUO_Net()
        self.fno_refine = FNO_Refinement()

    def forward(self, noisy_cfa, coords, mask, spectral_state, A_op):
        # 1. Preprocessing: Bilinear interpolation for initialization [cite: 531, 536]
        # 2. CINR: Restore missing color data using sensor-aware coordinates [cite: 541, 546]
        x0 = self.cinr(coords, mask, spectral_state)
        
        # Reshape CINR output to image dimensions for unrolled optimization
        # (Assuming x0 output reshaped to [B, 3, H, W])
        
        # 3. D2MUO: Iterative refinement with diffusion denoising [cite: 587, 590]
        x_opt = self.d2muo(noisy_cfa, A_op, x0)
        
        # 4. FNO: Global frequency consistency refinement [cite: 241, 263]
        final_image = self.fno_refine(x_opt)
        return final_image