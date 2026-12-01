"""Differentiable wave-optics primitives for DRONE.

Implements Angular Spectrum Method (ASM) free-space propagation and thin
diffractive optical element (DOE) layers with optional learnable transmittance
masks (optical attention), following Section 2.1 and 2.3 of the DRONE paper.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.fft
import torch.nn as nn


def compute_asm_transfer_function(
    height: int,
    width: int,
    wavelength: float,
    z: float,
    dx: float,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute the band-limited Angular Spectrum Method transfer function H(fx, fy; z).

    Eq. (2) of the DRONE paper:
        H(fx, fy; z) = exp(j * (2*pi*z / lambda) * sqrt(1 - lambda^2 (fx^2 + fy^2)))
                       * 1{fx^2 + fy^2 <= lambda^-2}

    Returns:
        Complex tensor of shape (1, height, width).
    """
    k = 2.0 * math.pi / wavelength
    fx = torch.fft.fftfreq(width, d=dx, device=device, dtype=dtype)
    fy = torch.fft.fftfreq(height, d=dx, device=device, dtype=dtype)
    fy_grid, fx_grid = torch.meshgrid(fy, fx, indexing="ij")
    f2 = fx_grid * fx_grid + fy_grid * fy_grid

    propagating = f2 <= (1.0 / (wavelength * wavelength))
    root = torch.zeros_like(f2)
    root[propagating] = torch.sqrt(
        torch.clamp(1.0 - (wavelength ** 2) * f2[propagating], min=1e-12)
    )
    phase = k * z * root
    # Band-limited transfer function: zero out evanescent frequencies (f2 > lambda^-2).
    transfer = torch.complex(torch.cos(phase), torch.sin(phase)) * propagating.to(dtype)
    return transfer.unsqueeze(0)


def angular_spectrum_propagate(
    u: torch.Tensor,
    wavelength: float,
    z: float,
    dx: float,
    transfer_fn: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Propagate a complex optical field via the Angular Spectrum Method (Eq. 1).

    Args:
        u: Real/imag stacked field of shape (B, 2, H, W).
        wavelength: Optical wavelength in meters (default 500 nm).
        z: Free-space propagation distance in meters (default 2 cm).
        dx: Spatial sampling pitch in meters (default 100 um).
        transfer_fn: Optional precomputed complex transfer function of shape (1, H, W).

    Returns:
        Propagated field of shape (B, 2, H, W).
    """
    ur, ui = u[:, 0], u[:, 1]
    _, height, width = ur.shape
    if transfer_fn is None:
        transfer_fn = compute_asm_transfer_function(
            height, width, wavelength, z, dx, device=u.device, dtype=ur.dtype
        )

    field = torch.complex(ur, ui)
    spectrum = torch.fft.fft2(field, norm="ortho")
    propagated = torch.fft.ifft2(spectrum * transfer_fn.to(spectrum.dtype), norm="ortho")
    return torch.stack([propagated.real, propagated.imag], dim=1)


class DiffractiveLayer(nn.Module):
    """Single diffractive optical layer: ASM propagation + phase mask (+ optional attention).

    Physical mapping (Table 1):
        - ASM propagation: free-space diffraction over distance z (2 cm)
        - phase: thin DOE / metasurface phase delay phi(x, y)
        - transmittance (when use_attention=True): learnable passive amplitude mask
          t(x, y) = clamp(g(x, y), t_min, 1.0) in [0.1, 1.0] (Eq. 6)
    """

    def __init__(
        self,
        height: int,
        width: int,
        wavelength: float = 0.5e-6,
        z: float = 0.02,
        dx: float = 1e-4,
        use_attention: bool = False,
        t_min: float = 0.1,
        t_init: float = 0.9,
    ) -> None:
        super().__init__()
        self.wavelength = wavelength
        self.z = z
        self.dx = dx
        self.use_attention = use_attention
        self.t_min = t_min

        # Precompute fixed physical transfer function as real/imag buffers for portability.
        h_tf = compute_asm_transfer_function(height, width, wavelength, z, dx)
        self.register_buffer("h_real", h_tf.real)
        self.register_buffer("h_imag", h_tf.imag)

        self.phase = nn.Parameter(torch.zeros(1, 1, height, width))
        if use_attention:
            self.transmittance = nn.Parameter(torch.full((1, 1, height, width), t_init))

    def get_transmittance(self) -> Optional[torch.Tensor]:
        """Return the clamped transmittance mask in [t_min, 1.0], or None if disabled."""
        if not self.use_attention:
            return None
        return torch.clamp(self.transmittance, min=self.t_min, max=1.0)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        transfer_fn = torch.complex(self.h_real, self.h_imag)
        u = angular_spectrum_propagate(
            u, self.wavelength, self.z, self.dx, transfer_fn=transfer_fn
        )
        real, imag = u[:, 0:1], u[:, 1:2]
        cos_p = torch.cos(self.phase)
        sin_p = torch.sin(self.phase)
        r_new = real * cos_p - imag * sin_p
        i_new = real * sin_p + imag * cos_p

        if self.use_attention:
            t = self.get_transmittance()
            r_new = r_new * t
            i_new = i_new * t

        return torch.cat([r_new, i_new], dim=1)
