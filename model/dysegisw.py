"""DySegISW for spatio-temporal ISW segmentation.

This public implementation contains TDAM (the original Stage I), ASAM,
a SegFormer-B2 encoder, a fine-structure reconstruction decoder, and DySample.
It intentionally does not include TDAM Stage II.

Input:  ``(B, T, 1, H, W)`` grayscale image sequences.
Output: ``(B, T, num_classes, H, W)`` logits.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
from torch import Tensor, nn
import torch.nn.functional as F

try:
    from transformers import SegformerConfig, SegformerModel
except ImportError:  # pragma: no cover
    SegformerConfig = None
    SegformerModel = None


class ConvGRUCell(nn.Module):
    """Convolutional GRU cell used by TDAM."""

    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_dim = hidden_dim
        self.conv_rz = nn.Conv2d(input_dim + hidden_dim, 2 * hidden_dim, kernel_size, padding=padding)
        self.conv_x_n = nn.Conv2d(input_dim, hidden_dim, kernel_size, padding=padding)
        self.conv_h_n = nn.Conv2d(hidden_dim, hidden_dim, kernel_size, padding=padding, bias=False)

    def forward(self, x_t: Tensor, h_prev: Tensor) -> Tensor:
        reset, update = torch.chunk(self.conv_rz(torch.cat([x_t, h_prev], dim=1)), 2, dim=1)
        reset, update = torch.sigmoid(reset), torch.sigmoid(update)
        candidate = torch.tanh(self.conv_x_n(x_t) + self.conv_h_n(reset * h_prev))
        return (1.0 - update) * h_prev + update * candidate


class TDAM(nn.Module):
    """Temporal Difference and Attention Module (the original TDAM Stage I)."""

    def __init__(self, out_channels: int = 4) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.gru = ConvGRUCell(input_dim=4, hidden_dim=out_channels)

    @staticmethod
    def _normalize_delta(delta: Tensor, eps: float = 1e-6) -> Tensor:
        batch = delta.shape[0]
        flat = delta.reshape(batch, -1)
        d_min = flat.min(dim=1, keepdim=True).values.reshape(batch, 1, 1, 1)
        d_max = flat.max(dim=1, keepdim=True).values.reshape(batch, 1, 1, 1)
        return 2.0 * (delta - d_min) / (d_max - d_min + eps) - 1.0

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5:
            raise ValueError(f"TDAM expects (B,T,1,H,W), got {tuple(x.shape)}")
        batch, frames, channels, height, width = x.shape
        if channels != 1 or frames < 1:
            raise ValueError("TDAM requires at least one grayscale frame.")
        hidden = x.new_zeros((batch, self.out_channels, height, width))
        outputs: list[Tensor] = []
        for index in range(frames):
            previous = x[:, index - 1] if index else x[:, 0]
            current = x[:, index]
            following = x[:, index + 1] if index < frames - 1 else x[:, -1]
            difference = self._normalize_delta(following - previous)
            hidden = self.gru(torch.cat([previous, current, following, difference], dim=1), hidden)
            outputs.append(hidden + current)
        return torch.stack(outputs, dim=1)


class ASAM(nn.Module):
    """Anisotropic Strip Attention Module with 0, 45, 90 and 135 degree contexts."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.proj = nn.Conv2d(channels, 1, kernel_size=1)
        self.direction_mlp = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, 4))

    @staticmethod
    def _rotate(x: Tensor, degrees: float) -> Tensor:
        radians = math.radians(degrees)
        cos, sin = math.cos(radians), math.sin(radians)
        affine = x.new_tensor([[cos, -sin, 0.0], [sin, cos, 0.0]]).unsqueeze(0).repeat(x.shape[0], 1, 1)
        grid = F.affine_grid(affine, x.size(), align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    def _attention(self, context: Tensor, target_hw: tuple[int, int]) -> Tensor:
        if context.shape[-2:] != target_hw:
            context = F.interpolate(context, size=target_hw, mode="bilinear", align_corners=False)
        return torch.sigmoid(self.proj(context))

    def forward(self, feature: Tensor) -> Tensor:
        batch, _, height, width = feature.shape
        horizontal = self._attention(feature.mean(dim=2, keepdim=True).expand(-1, -1, height, -1), (height, width))
        vertical = self._attention(feature.mean(dim=3, keepdim=True).expand(-1, -1, -1, width), (height, width))
        diagonal_45 = self._rotate(feature, 45.0).mean(dim=2, keepdim=True).expand(-1, -1, height, -1)
        diagonal_45 = self._attention(self._rotate(diagonal_45, -45.0), (height, width))
        diagonal_135 = self._rotate(feature, 135.0).mean(dim=2, keepdim=True).expand(-1, -1, height, -1)
        diagonal_135 = self._attention(self._rotate(diagonal_135, -135.0), (height, width))
        weights = torch.softmax(self.direction_mlp(feature.mean(dim=(2, 3))), dim=1)
        attention = (
            weights[:, 0].reshape(batch, 1, 1, 1) * horizontal
            + weights[:, 1].reshape(batch, 1, 1, 1) * diagonal_45
            + weights[:, 2].reshape(batch, 1, 1, 1) * vertical
            + weights[:, 3].reshape(batch, 1, 1, 1) * diagonal_135
        )
        return feature * attention + feature


class DySample(nn.Module):
    """Content-aware dynamic upsampling used by the FSR decoder."""

    def __init__(self, in_channels: int, scale: int = 2, groups: int = 4) -> None:
        super().__init__()
        if in_channels < groups or in_channels % groups:
            raise ValueError("in_channels must be divisible by groups")
        self.scale, self.groups = scale, groups
        self.offset = nn.Conv2d(in_channels, 2 * groups * scale**2, kernel_size=1)
        nn.init.normal_(self.offset.weight, std=0.001)
        nn.init.constant_(self.offset.bias, 0)
        points = torch.arange((-scale + 1) / 2, (scale - 1) / 2 + 1) / scale
        initial = torch.stack(torch.meshgrid([points, points], indexing="ij")).transpose(1, 2)
        self.register_buffer("initial_offsets", initial.repeat(1, groups, 1).reshape(1, -1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        batch, _, height, width = x.shape
        offset = (self.offset(x) * 0.25 + self.initial_offsets).reshape(batch, 2, -1, height, width)
        coords_h = torch.arange(height, device=x.device, dtype=x.dtype) + 0.5
        coords_w = torch.arange(width, device=x.device, dtype=x.dtype) + 0.5
        coords = torch.stack(torch.meshgrid([coords_w, coords_h], indexing="ij")).transpose(1, 2)
        coords = coords.unsqueeze(0).unsqueeze(0)
        normalizer = x.new_tensor([width, height]).reshape(1, 2, 1, 1, 1)
        coords = 2 * (coords + offset) / normalizer - 1
        coords = F.pixel_shuffle(coords.reshape(batch, -1, height, width), self.scale)
        coords = coords.reshape(batch, 2, -1, self.scale * height, self.scale * width)
        coords = coords.permute(0, 2, 3, 4, 1).contiguous().flatten(0, 1)
        grouped = x.reshape(batch * self.groups, -1, height, width)
        return F.grid_sample(grouped, coords, mode="bilinear", padding_mode="border", align_corners=False).reshape(
            batch, -1, self.scale * height, self.scale * width
        )


class SegFormerB2Encoder(nn.Module):
    """SegFormer-B2 with its first patch embedding adapted to TDAM channels."""

    hidden_sizes = [64, 128, 320, 512]

    def __init__(self, in_channels: int = 4, pretrained: bool = False) -> None:
        super().__init__()
        if SegformerModel is None or SegformerConfig is None:
            raise ImportError("Install the 'transformers' package to use SegFormer-B2.")
        if pretrained:
            self.backbone = SegformerModel.from_pretrained("nvidia/mit-b2")
            self._adapt_input_channels(self.backbone, in_channels)
            self.backbone.config.num_channels = in_channels
        else:
            self.backbone = SegformerModel(self._build_config(in_channels))
        self.backbone.config.output_hidden_states = True
        self.backbone.config.return_dict = True

    @classmethod
    def _build_config(cls, num_channels: int) -> "SegformerConfig":
        return SegformerConfig(num_channels=num_channels, hidden_sizes=cls.hidden_sizes,
            num_attention_heads=[1, 2, 5, 8], depths=[3, 4, 6, 3], sr_ratios=[8, 4, 2, 1],
            patch_sizes=[7, 3, 3, 3], strides=[4, 2, 2, 2], mlp_ratios=[4, 4, 4, 4],
            hidden_act="gelu", layer_norm_eps=1e-6, drop_path_rate=0.1,
            output_hidden_states=True, return_dict=True)

    @staticmethod
    def _adapt_input_channels(backbone: nn.Module, in_channels: int) -> None:
        projection = backbone.encoder.patch_embeddings[0].proj
        if projection.in_channels == in_channels:
            return
        adapted = nn.Conv2d(in_channels, projection.out_channels, projection.kernel_size,
            stride=projection.stride, padding=projection.padding, dilation=projection.dilation,
            groups=projection.groups, bias=projection.bias is not None)
        with torch.no_grad():
            mean_weight = projection.weight.mean(dim=1, keepdim=True)
            adapted.weight.copy_(mean_weight.repeat(1, in_channels, 1, 1))
            if projection.bias is not None:
                adapted.bias.copy_(projection.bias)
        backbone.encoder.patch_embeddings[0].proj = adapted

    def forward(self, x: Tensor) -> list[Tensor]:
        hidden_states = self.backbone(x).hidden_states
        if hidden_states is None:
            raise RuntimeError("SegFormer-B2 did not return hidden states.")
        return list(hidden_states[-4:])


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class FSRDecoder(nn.Module):
    """Fine-structure reconstruction decoder with concatenated skip connections."""

    def __init__(self, channels: Iterable[int], decoder_channels: Iterable[int], num_classes: int, use_dysample: bool) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        d3, d2, d1 = decoder_channels
        self.use_dysample = use_dysample
        self.bottom, self.skip3 = nn.Conv2d(c4, d3, 1, bias=False), nn.Conv2d(c3, d3, 1, bias=False)
        self.skip2, self.skip1 = nn.Conv2d(c2, d2, 1, bias=False), nn.Conv2d(c1, d1, 1, bias=False)
        self.dec3, self.dec2, self.dec1 = ConvBNReLU(2 * d3, d3), ConvBNReLU(d3 + d2, d2), ConvBNReLU(d2 + d1, d1)
        self.upsamplers = nn.ModuleList([DySample(d3), DySample(d3), DySample(d2), DySample(d1), DySample(d1)]) if use_dysample else None
        self.head = nn.Conv2d(d1, num_classes, 1)

    @staticmethod
    def _match_size(x: Tensor, hw: tuple[int, int]) -> Tensor:
        return F.interpolate(x, size=hw, mode="bilinear", align_corners=False) if x.shape[-2:] != hw else x

    def _up(self, x: Tensor, target_hw: tuple[int, int], module: nn.Module | None) -> Tensor:
        if self.upsamplers is None:
            return self._match_size(x, target_hw)
        if module is None:
            raise RuntimeError("Missing DySample module")
        while x.shape[-2] < target_hw[0] or x.shape[-1] < target_hw[1]:
            x = module(x)
        return self._match_size(x, target_hw)

    def forward(self, features: list[Tensor], out_hw: tuple[int, int]) -> Tensor:
        f1, f2, f3, f4 = features
        d4, s3, s2, s1 = self.bottom(f4), self.skip3(f3), self.skip2(f2), self.skip1(f1)
        modules = list(self.upsamplers) if self.upsamplers is not None else [None] * 5
        d3 = self.dec3(torch.cat([self._up(d4, s3.shape[-2:], modules[0]), s3], dim=1))
        d2 = self.dec2(torch.cat([self._up(d3, s2.shape[-2:], modules[1]), s2], dim=1))
        d1 = self.dec1(torch.cat([self._up(d2, s1.shape[-2:], modules[2]), s1], dim=1))
        y = self._up(d1, (s1.shape[-2] * 2, s1.shape[-1] * 2), modules[3])
        return self.head(self._up(y, out_hw, modules[4]))


class DySegISW(nn.Module):
    """DySegISW without TDAM Stage II; returns per-frame segmentation logits."""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, fpn_channels: int = 128,
                 td_out_channels: int = 4, encoder_pretrained: bool = False,
                 decoder_channels: Iterable[int] | None = None, enable_tdam: bool = True,
                 enable_asam: bool = True, use_dysample: bool = True) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError("DySegISW requires grayscale input (in_channels=1).")
        if decoder_channels is None:
            decoder_channels = (fpn_channels * 2, fpn_channels, max(fpn_channels // 2, 32))
        decoder_channels = list(decoder_channels)
        if len(decoder_channels) != 3:
            raise ValueError("decoder_channels must contain three values.")
        self.enable_tdam, self.enable_asam = enable_tdam, enable_asam
        encoder_channels = td_out_channels if enable_tdam else in_channels
        self.tdam = TDAM(td_out_channels) if enable_tdam else None
        self.encoder = SegFormerB2Encoder(encoder_channels, pretrained=encoder_pretrained)
        self.asam3 = ASAM(320) if enable_asam else None
        self.asam4 = ASAM(512) if enable_asam else None
        self.decoder = FSRDecoder(self.encoder.hidden_sizes, decoder_channels, num_classes, use_dysample)

    @staticmethod
    def _per_frame(module: nn.Module | None, feature: Tensor) -> Tensor:
        if module is None:
            return feature
        batch, frames, channels, height, width = feature.shape
        return module(feature.reshape(batch * frames, channels, height, width)).reshape(batch, frames, channels, height, width)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 5 or x.shape[2] != 1:
            raise ValueError(f"Expected (B,T,1,H,W), got {tuple(x.shape)}")
        batch, frames, _, height, width = x.shape
        encoded_input = self.tdam(x) if self.tdam is not None else x
        encoded = self.encoder(encoded_input.reshape(batch * frames, encoded_input.shape[2], height, width))
        features = [item.reshape(batch, frames, item.shape[1], item.shape[2], item.shape[3]) for item in encoded]
        features[2] = self._per_frame(self.asam3, features[2])
        features[3] = self._per_frame(self.asam4, features[3])
        logits = self.decoder([item.reshape(batch * frames, item.shape[2], item.shape[3], item.shape[4]) for item in features], (height, width))
        return logits.reshape(batch, frames, logits.shape[1], height, width)
