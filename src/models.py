"""DRONE model architectures: DSN, DUNet, and their Optical Attention / Phase-Aware variants.

Implements all 8 variants evaluated in Table 2 of the DRONE paper:
    - dsn           : 6-layer Diffractive Sequential Network (intensity readout)
    - pa_dsn        : Phase-Aware DSN (Re/Im complex-field readout)
    - dsn_attn      : DSN + Optical Attention (learnable transmittance masks)
    - pa_dsn_attn   : Phase-Aware DSN + Optical Attention
    - dunet         : Diffractive U-Net (skip intensity taps at S={1, 3})
    - dunet_attn    : DUNet + Optical Attention
    - pa_dunet      : Phase-Aware DUNet (complex-field skip taps)
    - pa_dunet_attn : Phase-Aware DUNet + Optical Attention
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .optics import DiffractiveLayer


def _decoder_block(in_ch: int, out_ch: int = 32) -> nn.Sequential:
    """Lightweight Conv3x3 -> GroupNorm -> ReLU decoder block (Section 2.2)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.GroupNorm(min(4, out_ch), out_ch),
        nn.ReLU(inplace=True),
    )


def _compute_skip_indices(num_layers: int, max_skips: int = 2) -> List[int]:
    """Select up to `max_skips` evenly spaced skip indices in [0, L-2].

    For L=6 and max_skips=2, returns [1, 3] (matching Section 2.4 of the paper).
    """
    n_skips = min(num_layers - 1, max_skips)
    if n_skips <= 0:
        return []
    last = num_layers - 1
    indices = [int(math.floor(last * k / (n_skips + 1))) for k in range(1, n_skips + 1)]
    return sorted(set(indices))


class _DiffractiveBase(nn.Module):
    """Shared optical front-end: 1x1 RGB amplitude projection + L diffractive layers."""

    def __init__(
        self,
        in_channels: int = 3,
        num_layers: int = 6,
        size: int = 128,
        wavelength: float = 0.5e-6,
        z: float = 0.02,
        dx: float = 1e-4,
        use_attention: bool = False,
        phase_aware: bool = False,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.num_layers = num_layers
        self.size = size
        self.use_attention = use_attention
        self.phase_aware = phase_aware

        self.encode = nn.Conv2d(in_channels, 1, kernel_size=1)
        self.layers = nn.ModuleList(
            [
                DiffractiveLayer(
                    height=size,
                    width=size,
                    wavelength=wavelength,
                    z=z,
                    dx=dx,
                    use_attention=use_attention,
                )
                for _ in range(num_layers)
            ]
        )

    def _to_complex(self, x: torch.Tensor) -> torch.Tensor:
        """Project RGB image to single-channel amplitude in [0, 1] with zero initial phase."""
        amp = torch.tanh(self.encode(x)) * 0.5 + 0.5
        amp = amp.squeeze(1)
        return torch.stack([amp, torch.zeros_like(amp)], dim=1)

    @staticmethod
    def _readout(u: torch.Tensor, phase_aware: bool) -> torch.Tensor:
        """Extract either complex-field (Re, Im) [2ch] or intensity |U|^2 [1ch]."""
        if phase_aware:
            return u[:, 0:2]
        return (u[:, 0] ** 2 + u[:, 1] ** 2).unsqueeze(1)

    @torch.no_grad()
    def extract_layer_intensities(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return per-layer intensity maps |U^(l)|^2 of shape (B, 1, H, W) for visualization."""
        u = self._to_complex(x)
        intensities: List[torch.Tensor] = []
        for layer in self.layers:
            u = layer(u)
            intensities.append(self._readout(u, phase_aware=False))
        return intensities


class DSN(_DiffractiveBase):
    """Diffractive Sequential Network (Section 2.2 & 2.3).

    Cascades L diffractive layers followed by a 3-block Conv-GN-ReLU + 1x1 decoder.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_layers: int = 6,
        size: int = 128,
        wavelength: float = 0.5e-6,
        z: float = 0.02,
        dx: float = 1e-4,
        use_attention: bool = False,
        phase_aware: bool = False,
        decoder_channels: int = 32,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            num_layers=num_layers,
            size=size,
            wavelength=wavelength,
            z=z,
            dx=dx,
            use_attention=use_attention,
            phase_aware=phase_aware,
        )
        readout_ch = 2 if phase_aware else 1
        self.decoder = nn.Sequential(
            _decoder_block(readout_ch, decoder_channels),
            _decoder_block(decoder_channels, decoder_channels),
            _decoder_block(decoder_channels, decoder_channels),
            nn.Conv2d(decoder_channels, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self._to_complex(x)
        for layer in self.layers:
            u = layer(u)
        features = self._readout(u, self.phase_aware)
        return self.decoder(features)


class DUNet(_DiffractiveBase):
    """Diffractive U-Net with beam-splitter skip connections (Section 2.4).

    Taps intermediate optical representations at S={1, 3} (for L=6) and concatenates
    them progressively into the lightweight digital decoder.
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_layers: int = 6,
        size: int = 128,
        wavelength: float = 0.5e-6,
        z: float = 0.02,
        dx: float = 1e-4,
        use_attention: bool = False,
        phase_aware: bool = False,
        decoder_channels: int = 32,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            num_layers=num_layers,
            size=size,
            wavelength=wavelength,
            z=z,
            dx=dx,
            use_attention=use_attention,
            phase_aware=phase_aware,
        )
        self.skip_indices = _compute_skip_indices(num_layers, max_skips=2)
        readout_ch = 2 if phase_aware else 1

        self.dec_blocks = nn.ModuleList(
            [_decoder_block(readout_ch, decoder_channels)]
            + [_decoder_block(decoder_channels + readout_ch, decoder_channels) for _ in self.skip_indices]
        )
        self.final_conv = nn.Conv2d(decoder_channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self._to_complex(x)
        skip_features: Dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.layers):
            u = layer(u)
            if idx in self.skip_indices:
                skip_features[idx] = self._readout(u, self.phase_aware)

        h = self.dec_blocks[0](self._readout(u, self.phase_aware))
        for block_idx, skip_idx in enumerate(reversed(self.skip_indices), start=1):
            h = torch.cat([h, skip_features[skip_idx]], dim=1)
            h = self.dec_blocks[block_idx](h)

        return self.final_conv(h)


VARIANTS: Dict[str, Dict[str, object]] = {
    "dsn": {"arch": "dsn", "phase_aware": False, "use_attention": False},
    "pa_dsn": {"arch": "dsn", "phase_aware": True, "use_attention": False},
    "dsn_attn": {"arch": "dsn", "phase_aware": False, "use_attention": True},
    "pa_dsn_attn": {"arch": "dsn", "phase_aware": True, "use_attention": True},
    "dunet": {"arch": "dunet", "phase_aware": False, "use_attention": False},
    "dunet_attn": {"arch": "dunet", "phase_aware": False, "use_attention": True},
    "pa_dunet": {"arch": "dunet", "phase_aware": True, "use_attention": False},
    "pa_dunet_attn": {"arch": "dunet", "phase_aware": True, "use_attention": True},
}


def build_model(
    variant: str,
    in_channels: int = 3,
    num_layers: int = 6,
    size: int = 128,
    wavelength: float = 0.5e-6,
    z: float = 0.02,
    dx: float = 1e-4,
) -> _DiffractiveBase:
    """Instantiate one of the 8 DRONE model variants by name."""
    key = variant.lower()
    if key not in VARIANTS:
        raise ValueError(f"Unknown variant '{variant}'. Choose from: {list(VARIANTS.keys())}")
    spec = VARIANTS[key]
    cls = DSN if spec["arch"] == "dsn" else DUNet
    return cls(
        in_channels=in_channels,
        num_layers=num_layers,
        size=size,
        wavelength=wavelength,
        z=z,
        dx=dx,
        use_attention=bool(spec["use_attention"]),
        phase_aware=bool(spec["phase_aware"]),
    )


def count_parameters(model: _DiffractiveBase) -> Dict[str, int]:
    """Return total, optical (phase + transmittance masks), and electronic parameter counts."""
    optical = 0
    for layer in model.layers:
        optical += layer.phase.numel()
        if hasattr(layer, "transmittance"):
            optical += layer.transmittance.numel()
    total = sum(p.numel() for p in model.parameters())
    return {"total": total, "optical": optical, "electronic": total - optical}


def load_checkpoint(
    checkpoint: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
    variant: Optional[str] = None,
) -> Tuple[_DiffractiveBase, Dict[str, Any], Path]:
    """Load a trained DRONE model and config from a checkpoint directory or .pt file."""
    ckpt_path = Path(checkpoint)
    if ckpt_path.is_dir():
        ckpt_path = ckpt_path / "best.pt"

    cfg_path = ckpt_path.parent / "config.json"
    cfg: Dict[str, Any] = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if not cfg and isinstance(ckpt, dict) and "config" in ckpt:
        cfg = dict(ckpt["config"])

    resolved_variant = variant or cfg.get("variant")
    if resolved_variant is None:
        raise ValueError(
            "Model variant not found in config.json or checkpoint; pass --variant explicitly."
        )

    num_layers = int(cfg.get("num_layers", 6))
    size = int(cfg.get("size", 128))
    model = build_model(resolved_variant, num_layers=num_layers, size=size).to(device)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    resolved_cfg = {**cfg, "variant": resolved_variant, "num_layers": num_layers, "size": size}
    return model, resolved_cfg, ckpt_path
