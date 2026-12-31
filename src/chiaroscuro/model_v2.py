# model_v2.py
"""Lightweight wide-context multi-task 1D architecture (TROGDORv2) for the
DBNascent -> 5'-cap pilot.

Key changes over v0.1 (`trogdor.TROGDOR`):
- ~2.1M parameters (vs. 18M) to prevent single-cell-line memorization.
- GroupNorm + SiLU everywhere (zero BatchNorm train/eval batch-composition shift).
- Strided convolutions instead of MaxPool1d (preserves read-count integrals).
- Dilated residual bottleneck expanding receptive field to ~33 kb (+/-16.5 kb)
  so internal gene-body pauses can be separated from true TSSs.
- High-resolution default output_stride=4 bp (configurable 1, 2, 4, 8, 16).
- Multi-task fp32 output heads: calibrated binary initiation probability +
  stranded 5'-cap local-tile profile logits and log1p count predictions.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .triton_ops import cheri_block_infer, triton_supported_for


def _pick_groups(channels: int, max_groups: int = 8) -> int:
    for g in range(min(max_groups, channels), 0, -1):
        if channels % g == 0:
            return g
    return 1


class ResBlock1D(nn.Module):
    """Pre-activation 1D residual block with GroupNorm, SiLU, and dilated conv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        pad = (kernel_size // 2) * dilation
        self.norm1 = nn.GroupNorm(_pick_groups(in_channels), in_channels)
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
        )
        self.norm2 = nn.GroupNorm(_pick_groups(out_channels), out_channels)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return h + self.skip(x)


class ChannelLayerNorm1d(nn.Module):
    """Per-position LayerNorm over channels for ``(B, C, L)`` tensors.

    Unlike GroupNorm/BatchNorm, this never aggregates statistics across the
    sequence axis ``L`` or the batch axis ``B``, making predictions strictly
    translation-equivariant and invariant to window/chunk length and distant
    gene density.
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class CheriBlock1D(nn.Module):
    """ConvNeXt / Cherimoya-style 1D residual block.

    Factorizes spatial and channel mixing:
      1. Optional 1x1 channel projection when ``in_channels != out_channels``
      2. Dilated depthwise convolution (``groups=out_channels``)
      3. Per-position LayerNorm over channels (no chunk-length stat leakage)
      4. Inverted-bottleneck channel-mixing MLP (``C -> expansion*C -> C``)
         with GELU activation (2D Linear weights compatible with Muon)
      5. Learnable per-channel LayerScale initialized to ``residual_scale``
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        dilation: int = 1,
        expansion: int = 2,
        residual_scale: float = 0.15,
        dropout: float = 0.0,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}")
        pad = (kernel_size // 2) * dilation
        hidden = max(out_channels, int(round(out_channels * expansion)))
        self.in_proj = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv1d(in_channels, out_channels, kernel_size=1)
        )
        self.dwconv = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=out_channels,
        )
        self.norm = nn.LayerNorm(out_channels)
        self.linear1 = nn.Linear(out_channels, hidden)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.linear2 = nn.Linear(hidden, out_channels)
        self.gamma = nn.Parameter(torch.full((1, out_channels, 1), float(residual_scale)))
        self.use_triton: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0 = self.in_proj(x)
        if (
            self.use_triton
            and not self.training
            and not torch.is_grad_enabled()
            and triton_supported_for(h0)
            and self.dwconv.weight.shape[0] <= 256
        ):
            return cheri_block_infer(
                h0,
                self.dwconv.weight,
                self.dwconv.bias,
                self.norm.weight,
                self.norm.bias,
                self.linear1.weight,
                self.linear1.bias,
                self.linear2.weight,
                self.linear2.bias,
                self.gamma,
                int(self.dwconv.dilation[0]),
                float(self.norm.eps),
            )
        h = self.dwconv(h0).transpose(1, 2)  # (B, L, C)
        h = self.linear2(self.drop(F.gelu(self.linear1(self.norm(h)))))
        return h0 + self.gamma * h.transpose(1, 2)


def _make_conv_block(
    block_type: str,
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    dilation: int = 1,
    dropout: float = 0.0,
    cheri_expansion: int = 2,
    residual_scale: float = 0.15,
) -> nn.Module:
    if block_type == "res":
        return ResBlock1D(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            dropout=dropout,
        )
    if block_type == "cheri":
        return CheriBlock1D(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            expansion=cheri_expansion,
            residual_scale=residual_scale,
            dropout=dropout,
        )
    raise ValueError(f"Unknown block_type={block_type!r}; expected 'res' or 'cheri'")


class DownBlock1D(nn.Module):
    """Residual block followed by learned stride-2 downsampling (no MaxPool)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dropout: float = 0.0,
        block_type: str = "res",
        cheri_expansion: int = 2,
        residual_scale: float = 0.15,
    ):
        super().__init__()
        self.res = _make_conv_block(
            block_type,
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dropout=dropout,
            cheri_expansion=cheri_expansion,
            residual_scale=residual_scale,
        )
        self.down = nn.Conv1d(out_channels, out_channels, kernel_size=4, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skip = self.res(x)
        pooled = self.down(skip)
        return skip, pooled


class UpBlock1D(nn.Module):
    """Nearest-neighbor 2x upsample + 1x1 projection + skip concat + Res/Cheri block."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        dropout: float = 0.0,
        block_type: str = "res",
        cheri_expansion: int = 2,
        residual_scale: float = 0.15,
    ):
        super().__init__()
        self.proj = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.res = _make_conv_block(
            block_type,
            out_channels + skip_channels,
            out_channels,
            kernel_size=kernel_size,
            dropout=dropout,
            cheri_expansion=cheri_expansion,
            residual_scale=residual_scale,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-1], mode="nearest")
        x = self.proj(x)
        return self.res(torch.cat([x, skip], dim=1))


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply 1D Rotary Positional Embeddings to ``(B, H, L, D)`` queries and keys."""
    L, D = q.shape[-2], q.shape[-1]
    half = D // 2
    # Compute frequencies in fp32 for numerical stability under bf16 autocast
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half))
    pos = torch.arange(L, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (L, D/2)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t[..., :half], t[..., half:]
        return torch.cat([t1 * cos - t2 * sin, t1 * sin + t2 * cos], dim=-1)

    return _rot(q), _rot(k)


class RoPETransformerBlock1D(nn.Module):
    """Pre-LayerNorm 1D Transformer block with RoPE and FlashAttention (SDPA).

    Operates on channel-first ``(B, C, L)`` tensors so it drops directly into
    the U-Net bottleneck.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        dropout: float = 0.05,
    ):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        if (channels // num_heads) % 2 != 0:
            raise ValueError(f"head_dim ({channels // num_heads}) must be even for RoPE")
        self.channels = channels
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.dropout = dropout

        self.norm1 = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.proj = nn.Linear(channels, channels)
        self.drop1 = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        hidden = int(round(channels * mlp_ratio))
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(hidden, channels),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, L) -> (B, L, C)
        h = x.transpose(1, 2)
        B, L, C = h.shape
        qkv = self.qkv(self.norm1(h)).reshape(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, L, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = _apply_rope_1d(q, k)
        attn_drop = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(q, k, v, dropout_p=attn_drop)
        attn = attn.transpose(1, 2).reshape(B, L, C)
        h = h + self.drop1(self.proj(attn))
        h = h + self.mlp(self.norm2(h))
        return h.transpose(1, 2)


class _TaskHeadModule(nn.Module):
    """Thin task-specific output head bundle (optionally per-clade & joint stranded)."""

    def __init__(
        self,
        ch: int,
        *,
        block_type: str,
        kernel_size: int,
        cheri_expansion: int,
        residual_scale: float,
        dropout: float,
        tile_bins: int,
        split_task_heads: bool,
        predict_binary: bool,
        predict_profile: bool,
        predict_summit: bool,
        stranded_heads: bool,
        joint_stranded_heads: bool,
    ):
        super().__init__()
        self.block_type = block_type
        self.tile_bins = tile_bins
        self.split_task_heads = bool(split_task_heads)
        self.joint_stranded_heads = bool(joint_stranded_heads)

        def _norm() -> nn.Module:
            return ChannelLayerNorm1d(ch) if block_type == "cheri" else nn.GroupNorm(_pick_groups(ch), ch)

        def _adapter() -> nn.Module:
            return _make_conv_block(
                block_type,
                ch,
                ch,
                kernel_size=kernel_size,
                dilation=1,
                dropout=dropout,
                cheri_expansion=cheri_expansion,
                residual_scale=residual_scale,
            )

        if self.split_task_heads:
            self.binary_adapter: nn.Module | None = _adapter() if predict_binary else None
            self.profile_adapter: nn.Module | None = _adapter() if (predict_summit or predict_profile) else None
            self.binary_out_norm: nn.Module | None = _norm() if predict_binary else None
            self.profile_out_norm: nn.Module | None = _norm() if (predict_summit or predict_profile) else None
            self.out_norm: nn.Module | None = None
        else:
            self.binary_adapter = None
            self.profile_adapter = None
            self.binary_out_norm = None
            self.profile_out_norm = None
            self.out_norm = _norm()

        n_bin_ch = 2 if (stranded_heads and not joint_stranded_heads) else 1
        self.binary_head = nn.Conv1d(ch, n_bin_ch, kernel_size=1) if predict_binary else None
        if self.binary_head is not None:
            nn.init.constant_(self.binary_head.bias, -4.0)
        self.summit_head = nn.Conv1d(ch, n_bin_ch, kernel_size=1) if predict_summit else None
        if self.summit_head is not None:
            nn.init.constant_(self.summit_head.bias, -4.0)
        self.profile_head = nn.Conv1d(ch, 2, kernel_size=1) if predict_profile else None
        self.count_head = nn.Conv1d(ch, 2, kernel_size=1) if predict_profile else None

        if self.joint_stranded_heads:
            self.stranded_adapter: nn.Module | None = _adapter()
            self.stranded_out_norm: nn.Module | None = _norm()
            self.stranded_binary_head: nn.Module | None = nn.Conv1d(ch, 2, kernel_size=1)
            nn.init.constant_(self.stranded_binary_head.bias, -4.0)
            self.stranded_summit_head: nn.Module | None = nn.Conv1d(ch, 2, kernel_size=1)
            nn.init.constant_(self.stranded_summit_head.bias, -4.0)
        else:
            self.stranded_adapter = None
            self.stranded_out_norm = None
            self.stranded_binary_head = None
            self.stranded_summit_head = None

    def forward(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        act = F.gelu if self.block_type == "cheri" else F.silu
        if self.split_task_heads:
            hb = act(self.binary_out_norm(self.binary_adapter(h))) if self.binary_adapter is not None else None
            hp = act(self.profile_out_norm(self.profile_adapter(h))) if self.profile_adapter is not None else None
        else:
            h_shared = act(self.out_norm(h))
            hb = h_shared
            hp = h_shared
        hs = (
            act(self.stranded_out_norm(self.stranded_adapter(h)))
            if self.stranded_adapter is not None
            else None
        )

        out: dict[str, torch.Tensor] = {}
        with torch.autocast(device_type=h.device.type, enabled=False):
            if self.binary_head is not None and hb is not None:
                out["binary_logits"] = self.binary_head(hb.float())
            if self.summit_head is not None and hp is not None:
                out["summit_logits"] = self.summit_head(hp.float())
            if self.profile_head is not None and hp is not None:
                hpf = hp.float()
                out["profile_logits"] = self.profile_head(hpf)
                if hpf.shape[-1] % self.tile_bins == 0:
                    pooled = F.avg_pool1d(hpf, kernel_size=self.tile_bins, stride=self.tile_bins)
                    out["tile_log_counts"] = self.count_head(pooled)
            if self.stranded_binary_head is not None and hs is not None:
                hsf = hs.float()
                out["stranded_binary_logits"] = self.stranded_binary_head(hsf)
                out["stranded_summit_logits"] = self.stranded_summit_head(hsf)
        return out


class TROGDORv2(nn.Module):
    """Lightweight wide-context multi-task 1D U-Net + dilated bottleneck.

    Parameters
    ----------
    in_channels : int, default 2
        Stranded nascent RNA channels (plus, minus).
    output_stride : int, default 4
        Output bin width in bp (power of 2: 1, 2, 4, 8, or 16).
    stem_channels : int, default 32
        Channel width after the initial 1 bp stem conv.
    base_channels : int, default 64
        Channel width at output resolution.
    inner_channels : tuple of int, default (96, 128, 160)
        Channel widths for inner U-Net encoder levels below output resolution.
    dilations : tuple of int, default (1, 2, 4, 8, 16, 32, 64, 128)
        Dilation schedule for the residual bottleneck at the coarsest scale.
    kernel_size : int, default 5
        Odd convolution kernel size for residual blocks.
    tile_bp : int, default 1024
        Local tile width in bp for the stranded count head. Must be divisible
        by ``output_stride``.
    predict_binary : bool, default True
        Whether to include the calibrated binary initiation head.
    predict_profile : bool, default True
        Whether to include the stranded 5'-cap profile + tile-count heads.
    dropout : float, default 0.05
        Dropout inside residual blocks.
    """

    def __init__(
        self,
        in_channels: int = 2,
        output_stride: int = 4,
        stem_channels: int = 32,
        base_channels: int = 64,
        inner_channels: tuple[int, ...] = (96, 128, 160),
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128),
        kernel_size: int = 5,
        block_type: str = "res",
        cheri_expansion: int = 2,
        residual_scale: float = 0.15,
        head_refine_dilations: tuple[int, ...] = (),
        split_task_heads: bool = False,
        tile_bp: int = 1024,
        predict_binary: bool = True,
        predict_profile: bool = True,
        predict_summit: bool = False,
        stranded_heads: bool = False,
        joint_stranded_heads: bool = False,
        clade_heads: tuple[str, ...] = (),
        attn_layers: int = 0,
        attn_heads: int = 8,
        dropout: float = 0.05,
    ):
        super().__init__()
        n_out = int(round(math.log2(output_stride)))
        if output_stride < 1 or (1 << n_out) != output_stride:
            raise ValueError(f"output_stride must be a power of 2, got {output_stride}")
        if tile_bp % output_stride != 0:
            raise ValueError(f"tile_bp ({tile_bp}) must be divisible by output_stride ({output_stride})")
        if not (predict_binary or predict_profile or predict_summit):
            raise ValueError("At least one output head must be enabled.")
        if block_type not in ("res", "cheri"):
            raise ValueError(f"Unknown block_type={block_type!r}; expected 'res' or 'cheri'")

        self.in_channels = in_channels
        self.output_stride = output_stride
        self.tile_bp = tile_bp
        self.tile_bins = tile_bp // output_stride
        self.predict_binary = predict_binary
        self.predict_profile = predict_profile
        self.predict_summit = predict_summit
        self.stranded_heads = bool(stranded_heads)
        self.joint_stranded_heads = bool(joint_stranded_heads)
        self.clade_heads = tuple(clade_heads)
        self.inner_channels = tuple(inner_channels)
        self.dilations = tuple(dilations)
        self.kernel_size = kernel_size
        self.block_type = block_type
        self.cheri_expansion = cheri_expansion
        self.residual_scale = residual_scale
        self.head_refine_dilations = tuple(head_refine_dilations)
        self.split_task_heads = bool(split_task_heads)
        self.attn_layers = attn_layers
        self.attn_heads = attn_heads

        # 1 bp stem
        if block_type == "cheri":
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, stem_channels, kernel_size=15, padding=7),
                ChannelLayerNorm1d(stem_channels),
                nn.GELU(),
            )
        else:
            self.stem = nn.Sequential(
                nn.Conv1d(in_channels, stem_channels, kernel_size=15, padding=7),
                nn.GroupNorm(_pick_groups(stem_channels), stem_channels),
                nn.SiLU(),
            )

        # Outer encoder: 1 bp -> output_stride (learned stride-2 convs, no MaxPool)
        self.outer_encoders = nn.ModuleList()
        ch = stem_channels
        for level in range(n_out):
            frac = (level + 1) / n_out
            out_ch = int(round((stem_channels + frac * (base_channels - stem_channels)) / 8)) * 8
            out_ch = max(16, out_ch)
            self.outer_encoders.append(
                DownBlock1D(
                    ch,
                    out_ch,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    block_type=block_type,
                    cheri_expansion=cheri_expansion,
                    residual_scale=residual_scale,
                )
            )
            ch = out_ch

        if ch != base_channels:
            self.outer_proj = nn.Conv1d(ch, base_channels, kernel_size=1)
            ch = base_channels
        else:
            self.outer_proj = nn.Identity()

        # Inner encoder: output_stride -> output_stride * 2^len(inner_channels)
        self.inner_encoders = nn.ModuleList()
        skip_channels: list[int] = []
        for out_ch in inner_channels:
            self.inner_encoders.append(
                DownBlock1D(
                    ch,
                    out_ch,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    block_type=block_type,
                    cheri_expansion=cheri_expansion,
                    residual_scale=residual_scale,
                )
            )
            skip_channels.append(out_ch)
            ch = out_ch

        # Dilated residual bottleneck (+ optional RoPE Transformer global context)
        b_layers: list[nn.Module] = [
            _make_conv_block(
                block_type,
                ch,
                ch,
                kernel_size=kernel_size,
                dilation=d,
                dropout=dropout,
                cheri_expansion=cheri_expansion,
                residual_scale=residual_scale,
            )
            for d in dilations
        ]
        for _ in range(attn_layers):
            b_layers.append(RoPETransformerBlock1D(ch, num_heads=attn_heads, dropout=dropout))
        self.bottleneck = nn.Sequential(*b_layers)

        # Decoder back to output_stride
        self.decoders = nn.ModuleList()
        dec_out_widths = list(reversed(inner_channels[:-1])) + [base_channels]
        for skip_ch, out_ch in zip(reversed(skip_channels), dec_out_widths):
            self.decoders.append(
                UpBlock1D(
                    ch,
                    skip_ch,
                    out_ch,
                    kernel_size=kernel_size,
                    dropout=dropout,
                    block_type=block_type,
                    cheri_expansion=cheri_expansion,
                    residual_scale=residual_scale,
                )
            )
            ch = out_ch

        # Optional high-resolution refinement blocks at output_stride before heads
        if self.head_refine_dilations:
            self.head_refine: nn.Module = nn.Sequential(
                *[
                    _make_conv_block(
                        block_type,
                        ch,
                        ch,
                        kernel_size=kernel_size,
                        dilation=d,
                        dropout=dropout,
                        cheri_expansion=cheri_expansion,
                        residual_scale=residual_scale,
                    )
                    for d in self.head_refine_dilations
                ]
            )
        else:
            self.head_refine = nn.Identity()

        # Output head(s): either Enformer/Borzoi-style clade-specific head dict or flat heads
        if self.clade_heads:
            self.clade_head_modules: nn.ModuleDict | None = nn.ModuleDict(
                {
                    cname: _TaskHeadModule(
                        ch,
                        block_type=block_type,
                        kernel_size=kernel_size,
                        cheri_expansion=cheri_expansion,
                        residual_scale=residual_scale,
                        dropout=dropout,
                        tile_bins=self.tile_bins,
                        split_task_heads=self.split_task_heads,
                        predict_binary=predict_binary,
                        predict_profile=predict_profile,
                        predict_summit=predict_summit,
                        stranded_heads=self.stranded_heads,
                        joint_stranded_heads=self.joint_stranded_heads,
                    )
                    for cname in self.clade_heads
                }
            )
            self.binary_adapter = None
            self.profile_adapter = None
            self.binary_out_norm = None
            self.profile_out_norm = None
            self.out_norm = None
            self.binary_head = None
            self.summit_head = None
            self.profile_head = None
            self.count_head = None
            self.stranded_adapter = None
            self.stranded_out_norm = None
            self.stranded_binary_head = None
            self.stranded_summit_head = None
        else:
            self.clade_head_modules = None
            # Optional thin task-specific adapters separating binary vs summit/profile heads
            if self.split_task_heads:
                self.binary_adapter = (
                    _make_conv_block(
                        block_type,
                        ch,
                        ch,
                        kernel_size=kernel_size,
                        dilation=1,
                        dropout=dropout,
                        cheri_expansion=cheri_expansion,
                        residual_scale=residual_scale,
                    )
                    if predict_binary
                    else None
                )
                self.profile_adapter = (
                    _make_conv_block(
                        block_type,
                        ch,
                        ch,
                        kernel_size=kernel_size,
                        dilation=1,
                        dropout=dropout,
                        cheri_expansion=cheri_expansion,
                        residual_scale=residual_scale,
                    )
                    if (predict_summit or predict_profile)
                    else None
                )
                self.binary_out_norm = (
                    (ChannelLayerNorm1d(ch) if block_type == "cheri" else nn.GroupNorm(_pick_groups(ch), ch))
                    if predict_binary
                    else None
                )
                self.profile_out_norm = (
                    (ChannelLayerNorm1d(ch) if block_type == "cheri" else nn.GroupNorm(_pick_groups(ch), ch))
                    if (predict_summit or predict_profile)
                    else None
                )
            else:
                self.binary_adapter = None
                self.profile_adapter = None
                self.binary_out_norm = None
                self.profile_out_norm = None

            self.out_norm = (
                None
                if self.split_task_heads
                else (ChannelLayerNorm1d(ch) if block_type == "cheri" else nn.GroupNorm(_pick_groups(ch), ch))
            )

            # Output heads (always evaluated in fp32 under bf16 autocast)
            n_bin_ch = 2 if (self.stranded_heads and not self.joint_stranded_heads) else 1
            self.binary_head = nn.Conv1d(ch, n_bin_ch, kernel_size=1) if predict_binary else None
            if self.binary_head is not None:
                nn.init.constant_(self.binary_head.bias, -4.0)
            self.summit_head = nn.Conv1d(ch, n_bin_ch, kernel_size=1) if predict_summit else None
            if self.summit_head is not None:
                nn.init.constant_(self.summit_head.bias, -4.0)
            self.profile_head = nn.Conv1d(ch, 2, kernel_size=1) if predict_profile else None
            self.count_head = nn.Conv1d(ch, 2, kernel_size=1) if predict_profile else None

            if self.joint_stranded_heads:
                self.stranded_adapter = _make_conv_block(
                    block_type,
                    ch,
                    ch,
                    kernel_size=kernel_size,
                    dilation=1,
                    dropout=dropout,
                    cheri_expansion=cheri_expansion,
                    residual_scale=residual_scale,
                )
                self.stranded_out_norm = (
                    ChannelLayerNorm1d(ch) if block_type == "cheri" else nn.GroupNorm(_pick_groups(ch), ch)
                )
                self.stranded_binary_head = nn.Conv1d(ch, 2, kernel_size=1)
                nn.init.constant_(self.stranded_binary_head.bias, -4.0)
                self.stranded_summit_head = nn.Conv1d(ch, 2, kernel_size=1)
                nn.init.constant_(self.stranded_summit_head.bias, -4.0)
            else:
                self.stranded_adapter = None
                self.stranded_out_norm = None
                self.stranded_binary_head = None
                self.stranded_summit_head = None

    def set_triton_enabled(self, enabled: bool) -> "TROGDORv2":
        """Enable or disable the fused Triton inference megakernel on all ``CheriBlock1D`` layers."""
        for m in self.modules():
            if isinstance(m, CheriBlock1D):
                m.use_triton = bool(enabled)
        return self

    def muon_param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """Partition trainable parameters into ``(muon_params, adam_params)``.

        Follows Cherimoya's convention: 2D linear block weights (e.g.
        ``linear1.weight``, ``linear2.weight``, transformer projections) use
        Muon; convolutions, norms, biases, LayerScale ``gamma``, and 1x1 output
        heads use AdamW.
        """
        muon_params: list[nn.Parameter] = []
        adam_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim == 2 and name.endswith(".weight"):
                muon_params.append(param)
            else:
                adam_params.append(param)
        return muon_params, adam_params

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def receptive_field_bp(self) -> int:
        """Approximate theoretical receptive field in input base pairs."""
        rf = 15  # stem
        stride = 1
        k_half = self.kernel_size - 1
        for _ in self.outer_encoders:
            rf += k_half * stride
            rf += 3 * stride  # stride-2 k=4 downsampling
            stride *= 2
        for _ in self.inner_encoders:
            rf += k_half * stride
            rf += 3 * stride
            stride *= 2
        for d in self.dilations:
            rf += k_half * d * stride
        for _ in self.decoders:
            stride //= 2
            rf += k_half * stride
        for d in self.head_refine_dilations:
            rf += k_half * d * stride
        if self.split_task_heads:
            rf += k_half * stride
        return rf

    def forward(
        self,
        x: torch.Tensor,
        *,
        head: str | None = None,
        clades: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run forward pass.

        Parameters
        ----------
        x : torch.Tensor, shape (B, 2, L)
            Depth-normalized stranded nascent RNA coverage. ``L`` should be
            divisible by ``output_stride * 2**len(inner_channels)`` (e.g. 32).
        head : str, optional
            Explicit clade head name when ``clade_heads`` is enabled (defaults
            to ``clade_heads[0]``).
        clades : sequence of str, optional
            Per-sample clade names of length ``B`` for mixed-clade training
            batches when ``clade_heads`` is enabled.
        """
        h = self.stem(x)
        for enc in self.outer_encoders:
            _, h = enc(h)
        h = self.outer_proj(h)

        skips = []
        for enc in self.inner_encoders:
            skip, h = enc(h)
            skips.append(skip)

        h = self.bottleneck(h)

        for dec, skip in zip(self.decoders, reversed(skips)):
            h = dec(h, skip)

        h = self.head_refine(h)

        if self.clade_head_modules is not None:
            default_head = head if (head in self.clade_head_modules) else self.clade_heads[0]
            if clades is None or head is not None:
                return self.clade_head_modules[default_head](h)

            # Mixed-clade training batch: route each sample through its clade head
            resolved = [c if c in self.clade_head_modules else default_head for c in clades]
            if len(set(resolved)) == 1:
                out = self.clade_head_modules[resolved[0]](h)
                # Touch absent heads with 0.0 for DDP unused-parameter safety
                if self.training:
                    zero_touch = sum(
                        0.0 * sum(p.sum() for p in mod.parameters())
                        for cname, mod in self.clade_head_modules.items()
                        if cname != resolved[0]
                    )
                    first_k = next(iter(out))
                    out[first_k] = out[first_k] + zero_touch
                return out

            B = h.shape[0]
            grouped: dict[str, list[int]] = {}
            for i, cname in enumerate(resolved):
                grouped.setdefault(cname, []).append(i)

            sub_outs: list[tuple[list[int], dict[str, torch.Tensor]]] = []
            for cname, idxs in grouped.items():
                idx_t = torch.tensor(idxs, device=h.device, dtype=torch.long)
                sub_outs.append((idxs, self.clade_head_modules[cname](h.index_select(0, idx_t))))

            out_keys = list(sub_outs[0][1].keys())
            out: dict[str, torch.Tensor] = {}
            for k in out_keys:
                sample_t = sub_outs[0][1][k]
                merged = torch.empty((B, *sample_t.shape[1:]), device=sample_t.device, dtype=sample_t.dtype)
                for idxs, sd in sub_outs:
                    idx_t = torch.tensor(idxs, device=merged.device, dtype=torch.long)
                    merged.index_copy_(0, idx_t, sd[k])
                out[k] = merged

            if self.training and len(grouped) < len(self.clade_head_modules):
                zero_touch = sum(
                    0.0 * sum(p.sum() for p in mod.parameters())
                    for cname, mod in self.clade_head_modules.items()
                    if cname not in grouped
                )
                first_k = out_keys[0]
                out[first_k] = out[first_k] + zero_touch
            return out

        act = F.gelu if self.block_type == "cheri" else F.silu

        if self.split_task_heads:
            hb = act(self.binary_out_norm(self.binary_adapter(h))) if self.binary_adapter is not None else None
            hp = act(self.profile_out_norm(self.profile_adapter(h))) if self.profile_adapter is not None else None
        else:
            h_shared = act(self.out_norm(h))
            hb = h_shared
            hp = h_shared
        hs = (
            act(self.stranded_out_norm(self.stranded_adapter(h)))
            if self.stranded_adapter is not None
            else None
        )

        out = {}
        with torch.autocast(device_type=h.device.type, enabled=False):
            if self.binary_head is not None and hb is not None:
                out["binary_logits"] = self.binary_head(hb.float())
            if self.summit_head is not None and hp is not None:
                out["summit_logits"] = self.summit_head(hp.float())
            if self.profile_head is not None and hp is not None:
                hpf = hp.float()
                out["profile_logits"] = self.profile_head(hpf)
                if hpf.shape[-1] % self.tile_bins == 0:
                    pooled = F.avg_pool1d(hpf, kernel_size=self.tile_bins, stride=self.tile_bins)
                    out["tile_log_counts"] = self.count_head(pooled)
            if self.stranded_binary_head is not None and hs is not None:
                hsf = hs.float()
                out["stranded_binary_logits"] = self.stranded_binary_head(hsf)
                out["stranded_summit_logits"] = self.stranded_summit_head(hsf)
        return out


def center_crop_1d(t: torch.Tensor, crop_len: int) -> torch.Tensor:
    """Center-crop the last dimension of ``t`` to ``crop_len``."""
    cur = t.shape[-1]
    if crop_len > cur:
        raise ValueError(f"crop_len ({crop_len}) exceeds tensor length ({cur})")
    if crop_len == cur:
        return t
    margin = (cur - crop_len) // 2
    return t[..., margin : margin + crop_len]


class MultiTaskCapLoss(nn.Module):
    """Combined masked binary BCE + optional summit heatmap BCE + local-tile
    stranded profile KL + log1p count MSE.

    All terms operate on the center-cropped interior (``crop_bins``) so edge
    positions without full receptive-field context never enter the loss.
    """

    def __init__(
        self,
        tile_bins: int = 256,
        pos_weight: float = 1.0,
        w_binary: float = 1.0,
        w_summit: float = 0.0,
        w_stranded_binary: float = 0.0,
        w_stranded_summit: float = 0.0,
        w_profile: float = 1.0,
        w_count: float = 0.5,
        min_tile_counts: float = 10.0,
        profile_peaks_only: bool = True,
        profile_smooth_sigma: float = 0.0,
        profile_random_shift: bool = False,
    ):
        super().__init__()
        self.tile_bins = tile_bins
        self.pos_weight = pos_weight
        self.w_binary = w_binary
        self.w_summit = w_summit
        self.w_stranded_binary = w_stranded_binary
        self.w_stranded_summit = w_stranded_summit
        self.w_profile = w_profile
        self.w_count = w_count
        self.min_tile_counts = min_tile_counts
        self.profile_peaks_only = profile_peaks_only
        self.profile_smooth_sigma = profile_smooth_sigma
        self.profile_random_shift = profile_random_shift

        if profile_smooth_sigma > 0.0:
            rad = max(1, int(math.ceil(3.0 * profile_smooth_sigma)))
            grid = torch.arange(-rad, rad + 1, dtype=torch.float32)
            k = torch.exp(-0.5 * (grid / profile_smooth_sigma) ** 2)
            k = k / k.sum()
            self.register_buffer("_prof_kernel", k.view(1, 1, -1))
        else:
            self._prof_kernel = None

    def forward(
        self,
        outputs: dict[str, torch.Tensor],
        y_binary: torch.Tensor | None = None,
        y_profile_raw: torch.Tensor | None = None,
        y_mask: torch.Tensor | None = None,
        target_scale: torch.Tensor | None = None,
        crop_bins: int | None = None,
        y_summit: torch.Tensor | None = None,
        y_stranded_binary: torch.Tensor | None = None,
        y_stranded_summit: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute multi-task loss and detached scalar component breakdown."""
        device = next(iter(outputs.values())).device
        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        logs: dict[str, float] = {}

        # --- 1. Masked calibrated binary BCE ---
        if self.w_binary > 0.0 and "binary_logits" in outputs and y_binary is not None:
            logits = outputs["binary_logits"]
            yb = y_binary
            ym = y_mask if y_mask is not None else torch.ones_like(yb)
            if crop_bins is not None:
                logits = center_crop_1d(logits, crop_bins)
                yb = center_crop_1d(yb, crop_bins)
                ym = center_crop_1d(ym, crop_bins)
            pw = torch.tensor([self.pos_weight], device=device, dtype=torch.float32)
            bce = F.binary_cross_entropy_with_logits(logits, yb, pos_weight=pw, reduction="none")
            ym_e = ym.expand_as(logits)
            denom = ym_e.sum().clamp_min(1.0)
            loss_bin = (bce * ym_e).sum() / denom
            total_loss = total_loss + self.w_binary * loss_bin
            logs["loss_binary"] = float(loss_bin.detach().item())

        # --- 1b. Masked CenterNet Gaussian summit heatmap soft-BCE ---
        if self.w_summit > 0.0 and "summit_logits" in outputs and y_summit is not None:
            s_logits = outputs["summit_logits"]
            ys = y_summit
            ym = y_mask if y_mask is not None else torch.ones_like(ys)
            if crop_bins is not None:
                s_logits = center_crop_1d(s_logits, crop_bins)
                ys = center_crop_1d(ys, crop_bins)
                ym = center_crop_1d(ym, crop_bins)
            s_bce = F.binary_cross_entropy_with_logits(s_logits, ys, reduction="none")
            ym_e = ym.expand_as(s_logits)
            denom = ym_e.sum().clamp_min(1.0)
            loss_sum = (s_bce * ym_e).sum() / denom
            total_loss = total_loss + self.w_summit * loss_sum
            logs["loss_summit"] = float(loss_sum.detach().item())

        # --- 1c. Joint auxiliary stranded (+/-) binary + summit heads (PINTS-style TSSs) ---
        if (
            self.w_stranded_binary > 0.0
            and "stranded_binary_logits" in outputs
            and y_stranded_binary is not None
        ):
            sb_logits = outputs["stranded_binary_logits"]
            ysb = y_stranded_binary
            ym = y_mask if y_mask is not None else torch.ones_like(ysb)
            if crop_bins is not None:
                sb_logits = center_crop_1d(sb_logits, crop_bins)
                ysb = center_crop_1d(ysb, crop_bins)
                ym = center_crop_1d(ym, crop_bins)
            sb_bce = F.binary_cross_entropy_with_logits(sb_logits, ysb, reduction="none")
            ym_e = ym.expand_as(sb_logits)
            loss_sb = (sb_bce * ym_e).sum() / ym_e.sum().clamp_min(1.0)
            total_loss = total_loss + self.w_stranded_binary * loss_sb
            logs["loss_str_bin"] = float(loss_sb.detach().item())

        if (
            self.w_stranded_summit > 0.0
            and "stranded_summit_logits" in outputs
            and y_stranded_summit is not None
        ):
            ss_logits = outputs["stranded_summit_logits"]
            yss = y_stranded_summit
            ym = y_mask if y_mask is not None else torch.ones_like(yss)
            if crop_bins is not None:
                ss_logits = center_crop_1d(ss_logits, crop_bins)
                yss = center_crop_1d(yss, crop_bins)
                ym = center_crop_1d(ym, crop_bins)
            ss_bce = F.binary_cross_entropy_with_logits(ss_logits, yss, reduction="none")
            ym_e = ym.expand_as(ss_logits)
            loss_ss = (ss_bce * ym_e).sum() / ym_e.sum().clamp_min(1.0)
            total_loss = total_loss + self.w_stranded_summit * loss_ss
            logs["loss_str_sum"] = float(loss_ss.detach().item())

        # --- 2. Local-tile stranded profile KL + depth-normalized log1p count MSE ---
        if (self.w_profile > 0.0 or self.w_count > 0.0) and "profile_logits" in outputs and y_profile_raw is not None:
            plogits = outputs["profile_logits"]
            yprof = y_profile_raw
            ym = y_mask if y_mask is not None else torch.ones(
                (yprof.shape[0], 1, yprof.shape[-1]), device=device, dtype=yprof.dtype
            )
            if crop_bins is not None:
                plogits = center_crop_1d(plogits, crop_bins)
                yprof = center_crop_1d(yprof, crop_bins)
                ym = center_crop_1d(ym, crop_bins)

            B, C, L = yprof.shape
            if L % self.tile_bins != 0:
                raise ValueError(f"Cropped length ({L}) must be divisible by tile_bins ({self.tile_bins})")
            n_tiles = L // self.tile_bins

            # Depth-normalized log1p(tile_counts) MSE on aligned tiles
            yprof_aligned = yprof.reshape(B, C, n_tiles, self.tile_bins)
            ym_aligned = ym.reshape(B, 1, n_tiles, self.tile_bins).mean(dim=-1)
            tile_valid_aligned = (ym_aligned >= 0.99).expand(B, C, n_tiles)
            tile_counts_aligned = yprof_aligned.sum(dim=-1)

            if self.w_count > 0.0 and "tile_log_counts" in outputs:
                pred_lc = outputs["tile_log_counts"]
                if pred_lc.shape[-1] != n_tiles:
                    pred_lc = center_crop_1d(pred_lc, n_tiles)
                scale = target_scale if target_scale is not None else torch.ones((B, 1, 1), device=device)
                true_lc = torch.log1p(tile_counts_aligned * scale)
                if tile_valid_aligned.any():
                    loss_cnt = F.mse_loss(pred_lc[tile_valid_aligned], true_lc[tile_valid_aligned])
                else:
                    loss_cnt = torch.zeros((), device=device, dtype=torch.float32)
                total_loss = total_loss + self.w_count * loss_cnt
                logs["loss_count"] = float(loss_cnt.detach().item())

            # Shape KL divergence on active peak tiles (with optional target smoothing + random tile phase)
            if self.w_profile > 0.0:
                yb_p = (
                    (center_crop_1d(y_binary, crop_bins) if crop_bins is not None else y_binary)
                    if (self.profile_peaks_only and y_binary is not None)
                    else None
                )
                yprof_kl = yprof.float()
                if self._prof_kernel is not None:
                    kern = self._prof_kernel.to(device=yprof_kl.device, dtype=yprof_kl.dtype).expand(C, 1, -1)
                    pad = kern.shape[-1] // 2
                    yprof_kl = F.conv1d(yprof_kl, kern, padding=pad, groups=C)

                # Optional shift-invariant random tile phase during training
                if self.profile_random_shift and self.training and n_tiles > 1:
                    shift = int(torch.randint(0, self.tile_bins, (1,)).item())
                    if shift > 0:
                        end_i = shift + (n_tiles - 1) * self.tile_bins
                        plog_s = plogits[:, :, shift:end_i]
                        yprof_s = yprof_kl[:, :, shift:end_i]
                        yraw_s = yprof[:, :, shift:end_i]
                        ym_s = ym[:, :, shift:end_i]
                        yb_s = yb_p[:, :, shift:end_i] if yb_p is not None else None
                        nt_kl = n_tiles - 1
                    else:
                        plog_s, yprof_s, yraw_s, ym_s, yb_s, nt_kl = plogits, yprof_kl, yprof, ym, yb_p, n_tiles
                else:
                    plog_s, yprof_s, yraw_s, ym_s, yb_s, nt_kl = plogits, yprof_kl, yprof, ym, yb_p, n_tiles

                plogits_t = plog_s.reshape(B, C, nt_kl, self.tile_bins)
                yprof_t = yprof_s.reshape(B, C, nt_kl, self.tile_bins)
                yraw_counts = yraw_s.reshape(B, C, nt_kl, self.tile_bins).sum(dim=-1)
                ym_t = ym_s.reshape(B, 1, nt_kl, self.tile_bins).mean(dim=-1)
                tile_valid = (ym_t >= 0.99).expand(B, C, nt_kl)

                active = tile_valid & (yraw_counts >= self.min_tile_counts)
                if yb_s is not None:
                    yb_any = yb_s.max(dim=1, keepdim=True).values
                    has_peak = (yb_any.reshape(B, 1, nt_kl, self.tile_bins).max(dim=-1).values > 0.5).expand(
                        B, C, nt_kl
                    )
                    active = active & has_peak
                if active.any():
                    t_sum = yprof_t[active].sum(dim=-1, keepdim=True).clamp_min(1e-8)
                    p_true = yprof_t[active] / t_sum
                    log_p_pred = F.log_softmax(plogits_t[active], dim=-1)
                    ent = torch.where(
                        p_true > 0, p_true * torch.log(p_true.clamp_min(1e-12)), torch.zeros_like(p_true)
                    ).sum(dim=-1)
                    ce = -(p_true * log_p_pred).sum(dim=-1)
                    loss_prof = (ce + ent).mean()
                else:
                    loss_prof = torch.zeros((), device=device, dtype=torch.float32)
                total_loss = total_loss + self.w_profile * loss_prof
                logs["loss_profile"] = float(loss_prof.detach().item())

        logs["loss_total"] = float(total_loss.detach().item())
        return total_loss, logs
