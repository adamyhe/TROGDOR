# predict_v2.py
"""Fast, production inference and peak calling for TROGDORv2 models.

Provides:
- ``load_trogdor_v2`` & ``bundle_checkpoint_v2``: load either a raw state dict
  with sibling ``config.json`` or a self-contained bundled ``.torch`` file.
- ``resolve_clade_head``: map user-facing organism/clade names onto a
  multi-clade model's head names (e.g. ``mammal`` vs ``invertebrate``).
- ``predict_genome_v2``: fast sliding-window whole-genome inference with:
    * 262,144 bp chunk / 196,608 bp crop (32,768 bp margin > 24,807 bp half-RF
      for seam-free exact receptive field, ~2.3 GB VRAM at batch_size=8),
    * lossless all-zero desert chunk skipping (20-45% fewer GPU passes),
    * optional ``torch.compile`` on a static fixed-head wrapper,
    * 1-slot background bigWig prefetching overlapping I/O with GPU compute.
- ``call_summit_peaks_1d`` & ``call_pints_peaks_1d``: calibrated unstranded TRE
  peak calling and PINTS-style strand-resolved (+/-) TSS & divergent-pair BEDs.
- ``run_pipeline_v2``: end-to-end streaming inference -> BEDs (+ optional bigWigs).
"""

from __future__ import annotations

import gzip
import io
import json
import math
import os
import queue
import shutil
import statistics
import subprocess
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from .bigwig import IntervalWriter, chrom_sizes as bw_chrom_sizes, open_bigwig, read_values
from .model_v2 import TROGDORv2
from .pilot_dataset import bw_sum_data, input_channels_for_mode, make_input_features

_MAMMAL_ALIASES = frozenset(
    {"mammal", "mammals", "mammalian", "human", "mouse", "rat", "hamster", "primate", "vertebrate", "vertebrates"}
)
_NONMAMMAL_ALIASES = frozenset(
    {
        "invertebrate",
        "invertebrates",
        "fly",
        "drosophila",
        "worm",
        "elegans",
        "yeast",
        "fungi",
        "fungus",
        "plant",
        "plants",
        "arabidopsis",
        "nonmammal",
        "non-mammal",
        "non_mammal",
    }
)


@dataclass
class ChromPredictionV2:
    """Per-chromosome probability tracks produced by ``predict_genome_v2``."""

    chrom: str
    chrom_len: int
    output_stride: int
    binary_probs: np.ndarray | None
    summit_probs: np.ndarray | None
    stranded_binary_probs: np.ndarray | None  # (2, n_bins) when available
    stranded_summit_probs: np.ndarray | None  # (2, n_bins) when available
    profile_counts: np.ndarray | None  # (2, n_bins) when requested
    n_chunks_total: int = 0
    n_chunks_skipped: int = 0


def resolve_device(device: str | torch.device = "cuda") -> torch.device:
    """Resolve requested PyTorch device with safe MPS/CPU fallback."""
    dev_str = str(device)
    if dev_str.startswith("cuda") and not torch.cuda.is_available():
        if torch.backends.mps.is_available():
            warnings.warn("CUDA not available; falling back to MPS.")
            return torch.device("mps")
        warnings.warn("CUDA not available; falling back to CPU.")
        return torch.device("cpu")
    if dev_str == "mps" and not torch.backends.mps.is_available():
        warnings.warn("MPS not available; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(dev_str)


def _default_inductor_cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "trogdor" / "torchinductor"


def _configure_inductor_cache(cache_dir: str | Path | None = None) -> Path | None:
    """Enable PyTorch Inductor persistent FX-graph & Triton disk cache across runs/nodes."""
    env_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")
    if cache_dir is not None:
        target = Path(cache_dir)
    elif env_dir and not env_dir.startswith("/tmp/torchinductor"):
        target = Path(env_dir)
    else:
        target = _default_inductor_cache_dir()

    try:
        target.mkdir(parents=True, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(target)
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        try:
            import torch._inductor.config as inductor_cfg

            inductor_cfg.fx_graph_cache = True
        except Exception:
            pass
        return target
    except OSError as exc:
        warnings.warn(f"Could not initialize persistent torch.compile cache at {target} ({exc}); using default /tmp.")
        return None


def _should_compile(compile_model: bool | str, dev: torch.device) -> bool:
    if dev.type != "cuda":
        return False
    if isinstance(compile_model, str):
        if compile_model.lower() == "auto":
            try:
                major, _minor = torch.cuda.get_device_capability(dev)
                return major >= 7
            except Exception:
                return False
        return compile_model.lower() in ("1", "true", "yes", "on")
    return bool(compile_model)


def _has_native_bf16(device: torch.device) -> bool:
    """True only when CUDA hardware supports native (non-emulated) bfloat16 (Ampere sm_80+)."""
    if device.type != "cuda":
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        try:
            major, _minor = torch.cuda.get_device_capability(device)
            return major >= 8
        except Exception:
            return False


def _resolve_dtype(dtype: str | torch.dtype, device: torch.device) -> tuple[torch.dtype, bool]:
    """Return ``(torch_dtype, autocast_enabled)``."""
    if isinstance(dtype, str):
        d_low = dtype.lower()
        if d_low == "auto":
            if _has_native_bf16(device):
                return torch.bfloat16, True
            return torch.float32, False
        if d_low in ("bf16", "bfloat16"):
            return torch.bfloat16, device.type in ("cuda", "cpu")
        if d_low in ("fp32", "float32"):
            return torch.float32, False
        raise ValueError(f"Unsupported dtype={dtype!r}; choose 'auto', 'bf16', or 'fp32'.")
    if dtype == torch.float16:
        raise ValueError("float16 is not supported for TROGDORv2; use 'auto', 'bf16', or 'fp32'.")
    return dtype, (dtype == torch.bfloat16 and device.type in ("cuda", "cpu"))


def _build_model_from_config(cfg: dict) -> TROGDORv2:
    task = cfg.get("task", "multitask")
    input_mode = cfg.get("input_mode", "basic")
    in_channels = int(cfg.get("in_channels", input_channels_for_mode(input_mode)))
    predict_summit = bool(cfg.get("predict_summit", False) or float(cfg.get("w_summit", 0.0)) > 0.0)
    block_type = str(cfg.get("block_type", "res"))
    default_ks = 7 if block_type == "cheri" else 5
    ks_val = cfg.get("kernel_size")
    kernel_size = int(ks_val) if ks_val is not None else default_ks
    return TROGDORv2(
        in_channels=in_channels,
        output_stride=int(cfg.get("output_stride", 4)),
        stem_channels=int(cfg.get("stem_channels", 32)),
        base_channels=int(cfg.get("base_channels", 64)),
        inner_channels=tuple(int(x) for x in cfg.get("inner_channels", [96, 128, 160])),
        dilations=tuple(int(x) for x in cfg.get("dilations", [1, 2, 4, 8, 16, 32, 64, 128])),
        kernel_size=kernel_size,
        block_type=block_type,
        cheri_expansion=int(cfg.get("cheri_expansion", 2)),
        residual_scale=float(cfg.get("residual_scale", 0.15)),
        head_refine_dilations=tuple(int(x) for x in cfg.get("head_refine_dilations", [])),
        split_task_heads=bool(cfg.get("split_task_heads", False)),
        tile_bp=int(cfg.get("tile_bp", 1024)),
        predict_binary=task in ("multitask", "binary"),
        predict_profile=task in ("multitask", "profile"),
        predict_summit=predict_summit,
        stranded_heads=bool(cfg.get("stranded_heads", False)),
        joint_stranded_heads=bool(cfg.get("joint_stranded_heads", False)),
        clade_heads=tuple(str(c) for c in cfg.get("clade_heads", [])),
        attn_layers=int(cfg.get("attn_layers", 0)),
        attn_heads=int(cfg.get("attn_heads", 8)),
        dropout=0.0,
    )


def load_trogdor_v2(
    checkpoint_path: str | Path,
    device: str | torch.device = "cuda",
    config_path: str | Path | None = None,
) -> tuple[TROGDORv2, dict, torch.device]:
    """Load a TROGDORv2 checkpoint (either raw state_dict + config.json or bundled dict)."""
    ckpt_p = Path(checkpoint_path)
    dev = resolve_device(device)
    raw = torch.load(ckpt_p, map_location="cpu", weights_only=True)

    if isinstance(raw, dict) and "state_dict" in raw and "config" in raw:
        state_dict = raw["state_dict"]
        cfg = dict(raw["config"])
    else:
        state_dict = raw
        cfg_p = Path(config_path) if config_path is not None else (ckpt_p.parent / "config.json")
        cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}

    model = _build_model_from_config(cfg)
    model.load_state_dict(state_dict)
    return model.to(dev).eval(), cfg, dev


def bundle_checkpoint_v2(
    checkpoint_path: str | Path,
    output_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    """Package a ``best.torch`` state dict + ``config.json`` into one portable ``.torch`` file."""
    ckpt_p = Path(checkpoint_path)
    cfg_p = Path(config_path) if config_path is not None else (ckpt_p.parent / "config.json")
    if not cfg_p.exists():
        raise FileNotFoundError(f"Config JSON not found at {cfg_p}")
    cfg = json.loads(cfg_p.read_text())
    state_dict = torch.load(ckpt_p, map_location="cpu", weights_only=True)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "trogdor_v2", "config": cfg, "state_dict": state_dict}, out_p)
    return out_p


def resolve_clade_head(model: TROGDORv2, clade: str = "mammal") -> str | None:
    """Resolve a user-facing clade/organism string to one of ``model.clade_heads``."""
    if not model.clade_heads:
        return None
    key = (clade or "mammal").strip().lower()
    if key == "auto":
        return "mammal" if "mammal" in model.clade_heads else model.clade_heads[0]
    for h in model.clade_heads:
        if h.lower() == key:
            return h
    if key in _MAMMAL_ALIASES and "mammal" in model.clade_heads:
        return "mammal"
    if key in _NONMAMMAL_ALIASES:
        if "invertebrate" in model.clade_heads:
            return "invertebrate"
        return model.clade_heads[-1]
    raise ValueError(
        f"Unknown --clade={clade!r} for model with clade_heads={list(model.clade_heads)}. "
        f"Use one of {list(model.clade_heads)} (or aliases like 'human', 'mouse', 'fly', 'worm', 'yeast', 'plant')."
    )


def _is_mito_chrom(name: str) -> bool:
    low = name.strip().lower()
    if low.startswith("chr"):
        low = low[3:]
    return low in ("m", "mt", "mito", "mtdna", "chrm")


def estimate_library_size(
    pl_bigwig: str | Path,
    mn_bigwig: str | Path,
    chroms: Sequence[str] | None = None,
    chunk_bp: int = 1 << 24,
    *,
    robust: bool = True,
    sample_bp: int = 64_000_000,
    bin_bp: int = 1000,
    win_bp: int = 256_000,
    cap_mult: float = 20.0,
    min_robust_bp: int = 1_000_000,
) -> float:
    """Estimate effective nuclear read depth (|plus| + |minus|) for depth normalization.

    When ``robust=True`` (default), performs a fast (~0.7s on hg38) deterministic
    stratified scan across non-mitochondrial chromosomes, winsorizing extreme 1 kb
    jackpots above ``cap_mult * p99`` (e.g. unmasked 45S rDNA clusters, snRNA spikes,
    or un-deduplicated PCR jackpots) so artifact pileups cannot deflate genome-wide
    ``reads_per_10M`` normalization. Clean libraries stay within ~0–6% of the raw
    ``totalSummary`` header sum, and tiny synthetic bigWigs (< ``min_robust_bp``)
    fall back directly to exact unclipped sums.
    """
    s_pl = bw_sum_data(pl_bigwig)
    s_mn = bw_sum_data(mn_bigwig)
    raw_hdr = float(s_pl + s_mn) if (s_pl is not None and s_mn is not None and (s_pl + s_mn) > 0.0) else None

    if not robust and raw_hdr is not None:
        return raw_hdr

    pl_bw = open_bigwig(str(pl_bigwig))
    mn_bw = open_bigwig(str(mn_bigwig))
    pl_c = bw_chrom_sizes(pl_bw)
    mn_c = bw_chrom_sizes(mn_bw)
    shared = {c: min(pl_c[c], mn_c[c]) for c in pl_c if c in mn_c}
    nuc = {c: l for c, l in shared.items() if not _is_mito_chrom(c)}
    use = nuc if nuc else shared
    total_bp = sum(use.values())

    if robust and total_bp >= min_robust_bp:
        bins_list: list[np.ndarray] = []
        sampled_bp = 0
        if total_bp <= sample_bp:
            for c, L in use.items():
                vp = np.abs(np.nan_to_num(read_values(pl_bw, c, 0, L)))
                vm = np.abs(np.nan_to_num(read_values(mn_bw, c, 0, L)))
                n_b = L // bin_bp
                if n_b > 0:
                    bins_list.append((vp[: n_b * bin_bp] + vm[: n_b * bin_bp]).reshape(n_b, bin_bp).sum(axis=1))
                    sampled_bp += n_b * bin_bp
                elif L > 0:
                    bins_list.append(np.array([float(vp.sum() + vm.sum())], dtype=np.float32))
                    sampled_bp += L
        else:
            elig = [(c, l) for c, l in sorted(use.items(), key=lambda x: -x[1]) if l >= win_bp]
            if not elig:
                elig = sorted(use.items(), key=lambda x: -x[1])[:64]
            elig_bp = sum(l for _, l in elig)
            n_wins_tot = max(1, sample_bp // win_bp)
            for c, L in elig:
                k = max(1, int(round(n_wins_tot * (L / elig_bp)))) if (n_wins_tot * L / elig_bp) >= 0.5 else 0
                if k == 0:
                    continue
                w = min(win_bp, L)
                starts = np.array([(L - w) // 2], dtype=np.int64) if k == 1 else np.linspace(0, L - w, k, dtype=np.int64)
                vp = np.abs(np.nan_to_num(pl_bw.read(c, starts, w, missing=0.0)))
                vm = np.abs(np.nan_to_num(mn_bw.read(c, starts, w, missing=0.0)))
                tot = vp + vm
                n_b = w // bin_bp
                if n_b > 0:
                    bins_list.append(tot[:, : n_b * bin_bp].reshape(-1, bin_bp).sum(axis=1))
                    sampled_bp += k * n_b * bin_bp

        if bins_list and sampled_bp > 0:
            all_bins = np.concatenate(bins_list).astype(np.float64)
            p99 = float(np.percentile(all_bins, 99.0))
            if p99 <= 0.0:
                nz = all_bins[all_bins > 0.0]
                p99 = float(np.percentile(nz, 99.0)) if len(nz) >= 100 else 0.0
            if p99 > 0.0:
                cap = cap_mult * p99
                eff = float(np.minimum(all_bins, cap).sum()) * (total_bp / sampled_bp)
            else:
                eff = float(all_bins.sum()) * (total_bp / sampled_bp)
            if eff > 0.0:
                if raw_hdr is not None and eff > raw_hdr:
                    eff = raw_hdr
                return max(eff, 1.0)

    if raw_hdr is not None:
        return raw_hdr

    use_c = list(chroms) if chroms is not None else list(shared.keys())
    total = 0.0
    for c in use_c:
        clen = min(pl_c[c], mn_c[c])
        for off in range(0, clen, chunk_bp):
            end = min(clen, off + chunk_bp)
            total += float(np.abs(np.nan_to_num(read_values(pl_bw, c, off, end))).sum(dtype=np.float64))
            total += float(np.abs(np.nan_to_num(read_values(mn_bw, c, off, end))).sum(dtype=np.float64))
    return max(total, 1.0)


# ---------------------------------------------------------------------------
# Fast static wrapper for torch.compile + lossless empty-desert skipping
# ---------------------------------------------------------------------------


class _FixedHeadInferenceWrapper(nn.Module):
    """Static-graph wrapper returning a fixed tuple of active output tensors.

    Avoids dynamic dict/head branching so ``torch.compile`` captures a single
    clean CUDA graph per model configuration.
    """

    def __init__(
        self,
        model: TROGDORv2,
        clade_head: str | None,
        want_stranded: bool,
        want_profile: bool,
    ):
        super().__init__()
        self.model = model
        self.clade_head = clade_head
        self.keys: list[str] = []
        if model.predict_binary:
            self.keys.append("binary_logits")
        if model.predict_summit:
            self.keys.append("summit_logits")
        if want_stranded and model.joint_stranded_heads:
            self.keys.append("stranded_binary_logits")
            self.keys.append("stranded_summit_logits")
        if want_profile and model.predict_profile:
            self.keys.append("profile_logits")
            self.keys.append("tile_log_counts")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.model(x, head=self.clade_head) if self.model.clade_heads else self.model(x)
        return tuple(out[k] for k in self.keys)


@torch.no_grad()
def _compute_zero_baselines(
    runner: nn.Module,
    keys: Sequence[str],
    in_channels: int,
    chunk_size: int,
    margin_bins: int,
    crop_bins: int,
    device: torch.device,
    dtype: torch.dtype,
    autocast_enabled: bool,
) -> dict[str, np.ndarray]:
    """Evaluate one all-zero chunk to get exact constant interior probabilities for deserts."""
    z = torch.zeros((1, in_channels, chunk_size), device=device, dtype=torch.float32)
    with torch.autocast(device_type=device.type, dtype=dtype, enabled=autocast_enabled):
        outs = runner(z)
    baselines: dict[str, np.ndarray] = {}
    mid = margin_bins + crop_bins // 2
    for k, t in zip(keys, outs):
        if k in ("binary_logits", "summit_logits", "stranded_binary_logits", "stranded_summit_logits"):
            baselines[k] = torch.sigmoid(t[0, :, mid]).float().cpu().numpy()
    return baselines


def _is_chunk_nonzero(x_pad: np.ndarray, start: int, chunk_size: int) -> bool:
    """Zero-allocation short-circuiting check for any non-zero coverage in a chunk."""
    end = start + chunk_size
    for c in range(x_pad.shape[0]):
        if x_pad[c, start:end].any():
            return True
    return False


@torch.no_grad()
def score_chromosome_array_v2(
    model: TROGDORv2,
    x_raw: np.ndarray,
    chrom: str,
    library_size: float,
    *,
    chunk_size: int = 262144,
    crop_size: int = 196608,
    batch_size: int = 8,
    device: torch.device | str = "cuda",
    dtype: str | torch.dtype = "auto",
    input_mode: str = "basic",
    clade_head: str | None = None,
    return_stranded: bool = True,
    return_profile: bool = False,
    skip_empty: bool = True,
    runner: nn.Module | None = None,
    runner_keys: Sequence[str] | None = None,
    zero_baselines: dict[str, np.ndarray] | None = None,
    pad_tail_batch: bool = False,
) -> ChromPredictionV2:
    """Score one pre-loaded chromosome array ``x_raw`` of shape ``(2, chrom_len)``."""
    dev = torch.device(device)
    torch_dtype, autocast_enabled = _resolve_dtype(dtype, dev)
    stride = model.output_stride
    chrom_len = int(x_raw.shape[1])
    n_bins_total = chrom_len // stride

    if chunk_size <= crop_size or (chunk_size - crop_size) % 2 != 0:
        raise ValueError(f"chunk_size ({chunk_size}) must exceed crop_size ({crop_size}) by an even margin.")
    margin = (chunk_size - crop_size) // 2
    if margin % stride != 0 or crop_size % stride != 0:
        raise ValueError(f"margin ({margin}) and crop_size ({crop_size}) must be divisible by stride ({stride}).")
    crop_bins = crop_size // stride
    margin_bins = margin // stride

    if runner is None or runner_keys is None:
        wrapper = _FixedHeadInferenceWrapper(
            model,
            clade_head=clade_head,
            want_stranded=return_stranded,
            want_profile=return_profile,
        )
        runner = wrapper
        runner_keys = wrapper.keys

    x_full = make_input_features(x_raw, library_size=library_size, input_mode=input_mode)
    pad_right = margin + ((crop_size - (chrom_len % crop_size)) % crop_size)
    x_pad = np.pad(x_full, ((0, 0), (margin, pad_right)), mode="constant")
    del x_full

    all_starts = list(range(0, chrom_len, crop_size))
    if skip_empty:
        active_starts = [s for s in all_starts if _is_chunk_nonzero(x_pad, s, chunk_size)]
    else:
        active_starts = all_starts
    n_skipped = len(all_starts) - len(active_starts)

    if zero_baselines is None and skip_empty and n_skipped > 0:
        zero_baselines = _compute_zero_baselines(
            runner,
            runner_keys,
            x_pad.shape[0],
            chunk_size,
            margin_bins,
            crop_bins,
            dev,
            torch_dtype,
            autocast_enabled,
        )

    # Pre-allocate output buffers (initialized to exact zero-desert baseline when skipping)
    pure_stranded = bool(model.stranded_heads and not model.joint_stranded_heads)
    want_joint = bool(return_stranded and model.joint_stranded_heads)

    def _init_1ch(key: str) -> np.ndarray:
        if zero_baselines and key in zero_baselines:
            zb = zero_baselines[key]
            val = float(1.0 - (1.0 - zb[0]) * (1.0 - zb[1])) if len(zb) == 2 else float(zb[0])
            return np.full((n_bins_total,), val, dtype=np.float32)
        return np.zeros((n_bins_total,), dtype=np.float32)

    def _init_2ch(key: str) -> np.ndarray:
        arr = np.zeros((2, n_bins_total), dtype=np.float32)
        if zero_baselines and key in zero_baselines and len(zero_baselines[key]) == 2:
            arr[0, :] = float(zero_baselines[key][0])
            arr[1, :] = float(zero_baselines[key][1])
        return arr

    bin_out = _init_1ch("binary_logits") if model.predict_binary else None
    sum_out = _init_1ch("summit_logits") if model.predict_summit else None
    str_bin_out = (
        _init_2ch("stranded_binary_logits")
        if want_joint
        else (_init_2ch("binary_logits") if (pure_stranded and return_stranded and model.predict_binary) else None)
    )
    str_sum_out = (
        _init_2ch("stranded_summit_logits")
        if want_joint
        else (_init_2ch("summit_logits") if (pure_stranded and return_stranded and model.predict_summit) else None)
    )
    prof_out = np.zeros((2, n_bins_total), dtype=np.float32) if (return_profile and model.predict_profile) else None

    key_to_idx = {k: i for i, k in enumerate(runner_keys)}
    pin = dev.type == "cuda"

    for b0 in range(0, len(active_starts), batch_size):
        batch_starts = active_starts[b0 : b0 + batch_size]
        n_valid = len(batch_starts)
        if pad_tail_batch and n_valid < batch_size:
            chunks = np.zeros((batch_size, x_pad.shape[0], chunk_size), dtype=np.float32)
            for i_b, s in enumerate(batch_starts):
                chunks[i_b] = x_pad[:, s : s + chunk_size]
        else:
            chunks = np.stack([x_pad[:, s : s + chunk_size] for s in batch_starts], axis=0)
        xt = torch.from_numpy(chunks)
        if pin:
            xt = xt.pin_memory().to(dev, non_blocking=True)
        else:
            xt = xt.to(dev)
        with torch.autocast(device_type=dev.type, dtype=torch_dtype, enabled=autocast_enabled):
            outs = runner(xt)

        if bin_out is not None and "binary_logits" in key_to_idx:
            raw_p = torch.sigmoid(
                outs[key_to_idx["binary_logits"]][:n_valid, :, margin_bins : margin_bins + crop_bins]
            ).float().cpu().numpy()
            if raw_p.shape[1] == 2:
                probs = 1.0 - (1.0 - raw_p[:, 0]) * (1.0 - raw_p[:, 1])
                if str_bin_out is not None and pure_stranded:
                    for s, p2 in zip(batch_starts, raw_p):
                        dst = s // stride
                        take = min(crop_bins, n_bins_total - dst)
                        str_bin_out[:, dst : dst + take] = p2[:, :take]
            else:
                probs = raw_p[:, 0]
            for s, p_arr in zip(batch_starts, probs):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                bin_out[dst : dst + take] = p_arr[:take]

        if sum_out is not None and "summit_logits" in key_to_idx:
            raw_sp = torch.sigmoid(
                outs[key_to_idx["summit_logits"]][:n_valid, :, margin_bins : margin_bins + crop_bins]
            ).float().cpu().numpy()
            if raw_sp.shape[1] == 2:
                sprobs = np.maximum(raw_sp[:, 0], raw_sp[:, 1])
                if str_sum_out is not None and pure_stranded:
                    for s, sp2 in zip(batch_starts, raw_sp):
                        dst = s // stride
                        take = min(crop_bins, n_bins_total - dst)
                        str_sum_out[:, dst : dst + take] = sp2[:, :take]
            else:
                sprobs = raw_sp[:, 0]
            for s, sp_arr in zip(batch_starts, sprobs):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                sum_out[dst : dst + take] = sp_arr[:take]

        if str_bin_out is not None and "stranded_binary_logits" in key_to_idx:
            sb_p = torch.sigmoid(
                outs[key_to_idx["stranded_binary_logits"]][:n_valid, :, margin_bins : margin_bins + crop_bins]
            ).float().cpu().numpy()
            for s, p_arr in zip(batch_starts, sb_p):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                str_bin_out[:, dst : dst + take] = p_arr[:, :take]

        if str_sum_out is not None and "stranded_summit_logits" in key_to_idx:
            ss_p = torch.sigmoid(
                outs[key_to_idx["stranded_summit_logits"]][:n_valid, :, margin_bins : margin_bins + crop_bins]
            ).float().cpu().numpy()
            for s, sp_arr in zip(batch_starts, ss_p):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                str_sum_out[:, dst : dst + take] = sp_arr[:, :take]

        if prof_out is not None and "profile_logits" in key_to_idx:
            plog = outs[key_to_idx["profile_logits"]][:n_valid, :, margin_bins : margin_bins + crop_bins].float()
            tile_bins = model.tile_bins
            B, C, L = plog.shape
            n_tiles = L // tile_bins
            p_dist = torch.softmax(plog.reshape(B, C, n_tiles, tile_bins), dim=-1)
            if "tile_log_counts" in key_to_idx:
                m_tiles = margin_bins // tile_bins
                lc = outs[key_to_idx["tile_log_counts"]][:n_valid, :, m_tiles : m_tiles + n_tiles].float()
                counts = torch.expm1(lc.clamp(min=0.0, max=15.0)).unsqueeze(-1)
            else:
                counts = 1.0
            pred_c = (p_dist * counts).reshape(B, C, L).cpu().numpy()
            for s, pc_arr in zip(batch_starts, pred_c):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                prof_out[:, dst : dst + take] = pc_arr[:, :take]

    return ChromPredictionV2(
        chrom=chrom,
        chrom_len=chrom_len,
        output_stride=stride,
        binary_probs=bin_out,
        summit_probs=sum_out,
        stranded_binary_probs=str_bin_out,
        stranded_summit_probs=str_sum_out,
        profile_counts=prof_out,
        n_chunks_total=len(all_starts),
        n_chunks_skipped=n_skipped,
    )


def _prefetch_chroms_worker(
    pl_bigwig: str,
    mn_bigwig: str,
    chrom_list: list[tuple[str, int]],
    q: queue.Queue,
) -> None:
    try:
        pl_bw = open_bigwig(pl_bigwig)
        mn_bw = open_bigwig(mn_bigwig)
        for chrom, clen in chrom_list:
            pl = np.abs(np.nan_to_num(read_values(pl_bw, chrom, 0, clen)))
            mn = np.abs(np.nan_to_num(read_values(mn_bw, chrom, 0, clen)))
            x_raw = np.stack([pl, mn], axis=0)
            del pl, mn
            q.put((chrom, x_raw))
    except BaseException as exc:
        q.put(exc)
    finally:
        q.put(None)


def predict_genome_v2(
    model: TROGDORv2,
    pl_bigwig: str | Path,
    mn_bigwig: str | Path,
    *,
    chroms: Sequence[str] | None = None,
    min_chrom_len: int = 0,
    library_size: float | None = None,
    chunk_size: int = 262144,
    crop_size: int = 196608,
    batch_size: int = 8,
    device: torch.device | str = "cuda",
    dtype: str | torch.dtype = "auto",
    input_mode: str = "basic",
    clade_head: str | None = None,
    return_stranded: bool = True,
    return_profile: bool = False,
    skip_empty: bool = True,
    compile_model: bool | str = "auto",
    compile_cache_dir: str | Path | None = None,
    prefetch: bool = True,
    verbose: bool = False,
) -> Iterator[ChromPredictionV2]:
    """Stream per-chromosome TROGDORv2 predictions across a genome."""
    dev = resolve_device(device)
    torch_dtype, autocast_enabled = _resolve_dtype(dtype, dev)

    pl_bw = open_bigwig(str(pl_bigwig))
    mn_bw = open_bigwig(str(mn_bigwig))
    pl_sizes = bw_chrom_sizes(pl_bw)
    mn_sizes = bw_chrom_sizes(mn_bw)
    shared = {
        c: min(pl_sizes[c], mn_sizes[c])
        for c in pl_sizes
        if c in mn_sizes and min(pl_sizes[c], mn_sizes[c]) >= max(min_chrom_len, model.output_stride)
    }

    if chroms is not None:
        selected = [(c, shared[c]) for c in chroms if c in shared]
    else:
        selected = [(c, shared[c]) for c in shared]

    if not selected:
        return

    lib_size = float(library_size) if (library_size is not None and library_size > 0) else estimate_library_size(
        pl_bigwig, mn_bigwig, chroms=[c for c, _ in selected]
    )

    wrapper = _FixedHeadInferenceWrapper(
        model,
        clade_head=clade_head,
        want_stranded=return_stranded,
        want_profile=return_profile,
    )
    runner: nn.Module = wrapper
    compiled_active = False
    if _should_compile(compile_model, dev):
        _configure_inductor_cache(compile_cache_dir)
        try:
            runner = torch.compile(wrapper, dynamic=False)
            compiled_active = True
        except Exception as exc:
            warnings.warn(f"torch.compile failed ({exc}); falling back to eager mode.")
            runner = wrapper

    stride = model.output_stride
    margin_bins = ((chunk_size - crop_size) // 2) // stride
    crop_bins = crop_size // stride
    in_ch = input_channels_for_mode(input_mode)
    # Always evaluate 1-chunk zero baseline on uncompiled wrapper so compiled runner stays strictly static at batch_size
    zero_baselines = (
        _compute_zero_baselines(
            wrapper,
            wrapper.keys,
            in_ch,
            chunk_size,
            margin_bins,
            crop_bins,
            dev,
            torch_dtype,
            autocast_enabled,
        )
        if skip_empty
        else None
    )

    pbar = tqdm(total=len(selected), desc="TROGDORv2", disable=not verbose)

    if prefetch and len(selected) > 1:
        q: queue.Queue = queue.Queue(maxsize=1)
        t = threading.Thread(
            target=_prefetch_chroms_worker,
            args=(str(pl_bigwig), str(mn_bigwig), selected, q),
            daemon=True,
        )
        t.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                chrom, x_raw = item
                pred = score_chromosome_array_v2(
                    model,
                    x_raw,
                    chrom,
                    library_size=lib_size,
                    chunk_size=chunk_size,
                    crop_size=crop_size,
                    batch_size=batch_size,
                    device=dev,
                    dtype=dtype,
                    input_mode=input_mode,
                    clade_head=clade_head,
                    return_stranded=return_stranded,
                    return_profile=return_profile,
                    skip_empty=skip_empty,
                    runner=runner,
                    runner_keys=wrapper.keys,
                    zero_baselines=zero_baselines,
                    pad_tail_batch=compiled_active,
                )
                del x_raw
                pbar.set_postfix(
                    chrom=chrom,
                    skip=f"{pred.n_chunks_skipped}/{pred.n_chunks_total}",
                    refresh=False,
                )
                pbar.update(1)
                yield pred
        finally:
            t.join(timeout=5.0)
            pbar.close()
    else:
        try:
            for chrom, clen in selected:
                pl = np.abs(np.nan_to_num(read_values(pl_bw, chrom, 0, clen)))
                mn = np.abs(np.nan_to_num(read_values(mn_bw, chrom, 0, clen)))
                x_raw = np.stack([pl, mn], axis=0)
                del pl, mn
                pred = score_chromosome_array_v2(
                    model,
                    x_raw,
                    chrom,
                    library_size=lib_size,
                    chunk_size=chunk_size,
                    crop_size=crop_size,
                    batch_size=batch_size,
                    device=dev,
                    dtype=dtype,
                    input_mode=input_mode,
                    clade_head=clade_head,
                    return_stranded=return_stranded,
                    return_profile=return_profile,
                    skip_empty=skip_empty,
                    runner=runner,
                    runner_keys=wrapper.keys,
                    zero_baselines=zero_baselines,
                    pad_tail_batch=compiled_active,
                )
                del x_raw
                pbar.set_postfix(
                    chrom=chrom,
                    skip=f"{pred.n_chunks_skipped}/{pred.n_chunks_total}",
                    refresh=False,
                )
                pbar.update(1)
                yield pred
        finally:
            pbar.close()


# ---------------------------------------------------------------------------
# Peak callers (unstranded TRE + PINTS-style +/- TSS & divergent pairs)
# ---------------------------------------------------------------------------


def call_summit_peaks_1d(
    scores: np.ndarray,
    output_stride: int,
    min_score: float = 0.5,
    smooth_bp: int = 32,
    min_dist_bp: int = 160,
    boundary_frac: float = 0.5,
    max_half_width_bp: int | None = None,
    valley_merge_frac: float = 1.0,
    summit_track: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized local-maxima summit peak caller for 1D probability tracks.

    Returns ``(starts, ends, peak_scores, summits)`` in bp coordinates.
    """
    n = len(scores)
    if n == 0:
        e_i = np.zeros(0, dtype=np.int64)
        return e_i, e_i, np.zeros(0, dtype=np.float32), e_i

    k = max(1, smooth_bp // output_stride)
    if k > 1:
        kernel = np.ones(k, dtype=np.float32) / k
        sm = np.convolve(scores, kernel, mode="same")
    else:
        sm = scores

    cand = np.flatnonzero(sm >= min_score)
    if len(cand) == 0:
        e_i = np.zeros(0, dtype=np.int64)
        return e_i, e_i, np.zeros(0, dtype=np.float32), e_i

    left = sm[np.maximum(cand - 1, 0)]
    right = sm[np.minimum(cand + 1, n - 1)]
    is_max = (sm[cand] >= left) & (sm[cand] > right)
    peaks = cand[is_max]
    if len(peaks) == 0:
        e_i = np.zeros(0, dtype=np.int64)
        return e_i, e_i, np.zeros(0, dtype=np.float32), e_i

    min_dist_bins = max(1, min_dist_bp // output_stride)
    max_hw_bins = max(1, (max_half_width_bp if max_half_width_bp is not None else min_dist_bp) // output_stride)
    order = np.argsort(-scores[peaks])
    kept = []
    suppressed = np.zeros(n, dtype=bool)
    for idx in peaks[order]:
        if suppressed[idx]:
            continue
        kept.append(int(idx))
        lo = max(0, idx - min_dist_bins)
        hi = min(n, idx + min_dist_bins + 1)
        suppressed[lo:hi] = True

    kept.sort()

    if valley_merge_frac < 1.0 and len(kept) > 1:
        max_merge_bins = 2 * min_dist_bins
        merged = [kept[0]]
        for pk in kept[1:]:
            prev = merged[-1]
            if pk - prev <= max_merge_bins:
                v_min = float(sm[prev : pk + 1].min())
                smaller = min(float(sm[prev]), float(sm[pk]))
                if v_min >= valley_merge_frac * smaller:
                    if (float(scores[pk]), float(sm[pk])) > (float(scores[prev]), float(sm[prev])):
                        merged[-1] = pk
                    continue
            merged.append(pk)
        kept = merged

    m = len(kept)
    valleys = [kept[i] + int(np.argmin(sm[kept[i] : kept[i + 1] + 1])) for i in range(m - 1)]

    starts = np.empty(m, dtype=np.int64)
    ends = np.empty(m, dtype=np.int64)
    p_scores = np.empty(m, dtype=np.float32)
    summits = np.empty(m, dtype=np.int64)

    for i, pk in enumerate(kept):
        sc_sm = float(sm[pk])
        thresh = max(min_score, sc_sm * boundary_frac)
        l_bound = valleys[i - 1] + 1 if i > 0 else 0
        r_bound = valleys[i] if i + 1 < m else n - 1
        l_idx = pk
        while l_idx > l_bound and sm[l_idx - 1] >= thresh and (pk - l_idx) < max_hw_bins:
            l_idx -= 1
        r_idx = pk
        while r_idx < r_bound and sm[r_idx + 1] >= thresh and (r_idx - pk) < max_hw_bins:
            r_idx += 1
        raw_seg = scores[l_idx : r_idx + 1]
        raw_pk = l_idx + int(np.argmax(raw_seg))
        starts[i] = l_idx * output_stride
        ends[i] = (r_idx + 1) * output_stride
        p_scores[i] = float(scores[raw_pk])
        if summit_track is not None:
            s_seg = summit_track[l_idx : r_idx + 1]
            s_pk = l_idx + int(np.argmax(s_seg)) if float(s_seg.max()) > 0.0 else raw_pk
            summits[i] = s_pk * output_stride + output_stride // 2
        else:
            summits[i] = raw_pk * output_stride + output_stride // 2

    return starts, ends, p_scores, summits


def call_pints_peaks_1d(
    bin_probs_2ch: np.ndarray,
    output_stride: int,
    summit_probs_2ch: np.ndarray | None = None,
    threshold: float = 0.5,
    smooth_bp: int = 32,
    min_dist_bp: int = 160,
    boundary_frac: float = 0.5,
    max_half_width_bp: int | None = 300,
    valley_merge_frac: float = 1.0,
    max_divergent_dist_bp: int = 300,
) -> tuple[list[tuple[int, int, float, str, int]], list[tuple[int, int, float, int, int, int]]]:
    """Call PINTS-style strand-resolved (+/-) TSS peaks and divergent pairs on one chromosome."""
    pl_s, pl_e, pl_sc, pl_sum = call_summit_peaks_1d(
        bin_probs_2ch[0],
        output_stride,
        min_score=threshold,
        smooth_bp=smooth_bp,
        min_dist_bp=min_dist_bp,
        boundary_frac=boundary_frac,
        max_half_width_bp=max_half_width_bp,
        valley_merge_frac=valley_merge_frac,
        summit_track=summit_probs_2ch[0] if summit_probs_2ch is not None else None,
    )
    mn_s, mn_e, mn_sc, mn_sum = call_summit_peaks_1d(
        bin_probs_2ch[1],
        output_stride,
        min_score=threshold,
        smooth_bp=smooth_bp,
        min_dist_bp=min_dist_bp,
        boundary_frac=boundary_frac,
        max_half_width_bp=max_half_width_bp,
        valley_merge_frac=valley_merge_frac,
        summit_track=summit_probs_2ch[1] if summit_probs_2ch is not None else None,
    )

    uni: list[tuple[int, int, float, str, int]] = []
    for s, e, sc, sm in zip(pl_s, pl_e, pl_sc, pl_sum):
        uni.append((int(s), int(e), float(sc), "+", int(sm)))
    for s, e, sc, sm in zip(mn_s, mn_e, mn_sc, mn_sum):
        uni.append((int(s), int(e), float(sc), "-", int(sm)))
    uni.sort(key=lambda x: (x[0], x[1], x[3]))

    div: list[tuple[int, int, float, int, int, int]] = []
    if len(mn_sum) > 0 and len(pl_sum) > 0:
        cand_pairs: list[tuple[int, int, int]] = []
        j0 = 0
        for i_m in range(len(mn_sum)):
            ms = int(mn_sum[i_m])
            while j0 < len(pl_sum) and int(pl_sum[j0]) < ms - 50:
                j0 += 1
            j = j0
            while j < len(pl_sum) and int(pl_sum[j]) - ms <= max_divergent_dist_bp:
                cand_pairs.append((abs(int(pl_sum[j]) - ms), i_m, j))
                j += 1
        cand_pairs.sort()
        used_m: set[int] = set()
        used_p: set[int] = set()
        for _dist, i_m, i_p in cand_pairs:
            if i_m in used_m or i_p in used_p:
                continue
            used_m.add(i_m)
            used_p.add(i_p)
            d_start = min(int(mn_s[i_m]), int(pl_s[i_p]))
            d_end = max(int(mn_e[i_m]), int(pl_e[i_p]))
            d_score = float(1.0 - (1.0 - float(mn_sc[i_m])) * (1.0 - float(pl_sc[i_p])))
            nfr = int(pl_sum[i_p]) - int(mn_sum[i_m])
            div.append((d_start, d_end, d_score, int(mn_sum[i_m]), int(pl_sum[i_p]), nfr))
        div.sort(key=lambda x: (x[0], x[1]))

    return uni, div


# ---------------------------------------------------------------------------
# End-to-end streaming pipeline (BEDs + optional probability bigWigs)
# ---------------------------------------------------------------------------


class _BedStream:
    """Context manager writing either plain BED or bgzip/gzip-compressed BED."""

    def __init__(self, path: Path, compress: bool = False):
        self.path = path.with_suffix(path.suffix + ".gz") if (compress and not str(path).endswith(".gz")) else path
        self.compress = compress or str(self.path).endswith(".gz")
        self._proc = None
        self._raw = None
        self._fh = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.compress:
            if shutil.which("bgzip") is not None:
                self._raw = open(self.path, "wb")
                self._proc = subprocess.Popen(["bgzip"], stdin=subprocess.PIPE, stdout=self._raw)
                self._fh = io.TextIOWrapper(self._proc.stdin, encoding="utf-8")
            else:
                self._fh = gzip.open(self.path, "wt", encoding="utf-8")
        else:
            self._fh = open(self.path, "w", encoding="utf-8")
        return self._fh

    def __exit__(self, exc_type, exc, tb):
        if self._fh is not None:
            self._fh.close()
        if self._proc is not None:
            self._proc.wait()
            if self._raw is not None:
                self._raw.close()
            if exc_type is None and self._proc.returncode != 0:
                raise RuntimeError(f"bgzip exited with code {self._proc.returncode} writing {self.path}")
        return False


def _normalize_output_prefix(output_prefix: str | Path) -> Path:
    s = str(output_prefix)
    for suf in (".tre.bed.gz", ".tre.bed", ".peaks.bed.gz", ".peaks.bed", ".bed.gz", ".bed"):
        if s.endswith(suf):
            return Path(s[: -len(suf)])
    return Path(s)


def run_pipeline_v2(
    checkpoint_path: str | Path,
    pl_bigwig: str | Path,
    mn_bigwig: str | Path,
    output_prefix: str | Path,
    *,
    config_path: str | Path | None = None,
    clade: str = "mammal",
    chroms: Sequence[str] | None = None,
    min_chrom_len: int = 0,
    library_size: float | None = None,
    chunk_size: int = 262144,
    crop_size: int = 196608,
    batch_size: int = 8,
    device: str | torch.device = "cuda",
    dtype: str = "auto",
    threshold: float = 0.5,
    min_dist_bp: int = 160,
    smooth_bp: int = 32,
    boundary_frac: float = 0.5,
    max_half_width_bp: int | None = None,
    valley_merge_frac: float = 1.0,
    max_divergent_dist_bp: int = 300,
    emit_pints: bool = True,
    save_bigwig: bool = False,
    save_stranded_bigwigs: bool = False,
    bw_min_score: float = 0.05,
    gzip_beds: bool = False,
    skip_empty: bool = True,
    compile_model: bool | str = "auto",
    compile_cache_dir: str | Path | None = None,
    prefetch: bool = True,
    verbose: bool = False,
) -> dict:
    """Run full TROGDORv2 genome-wide inference and write TRE + PINTS BEDs (and optional bigWigs)."""
    t0 = time.time()
    model, cfg, dev = load_trogdor_v2(checkpoint_path, device=device, config_path=config_path)
    active_head = resolve_clade_head(model, clade)
    in_mode = str(cfg.get("input_mode", "basic"))
    has_stranded = bool(model.joint_stranded_heads or model.stranded_heads)
    want_pints = bool(emit_pints and has_stranded)
    want_str_tracks = want_pints or (save_stranded_bigwigs and has_stranded)

    prefix = _normalize_output_prefix(output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)

    # Determine chrom header for optional bigWig writers
    pl_sizes = bw_chrom_sizes(open_bigwig(str(pl_bigwig)))
    mn_sizes = bw_chrom_sizes(open_bigwig(str(mn_bigwig)))
    shared = {
        c: min(pl_sizes[c], mn_sizes[c])
        for c in pl_sizes
        if c in mn_sizes and min(pl_sizes[c], mn_sizes[c]) >= max(min_chrom_len, model.output_stride)
    }
    ordered_chroms = [c for c in (chroms if chroms is not None else shared.keys()) if c in shared]
    bw_header = {c: shared[c] for c in ordered_chroms}

    will_compile = _should_compile(compile_model, dev)
    if verbose:
        cache_note = ""
        if will_compile:
            env_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")
            cdir = (
                Path(compile_cache_dir)
                if compile_cache_dir is not None
                else (
                    Path(env_dir)
                    if (env_dir and not env_dir.startswith("/tmp/torchinductor"))
                    else _default_inductor_cache_dir()
                )
            )
            cache_note = f" (cache={cdir})"
        print(
            f"TROGDORv2: {model.num_parameters:,} params | head={active_head or 'default'} | "
            f"stride={model.output_stride}bp | chunk={chunk_size}/crop={crop_size} | "
            f"device={dev} | dtype={dtype} | compile={will_compile}{cache_note} | "
            f"skip_empty={skip_empty} | chroms={len(ordered_chroms)}",
            flush=True,
        )

    tre_stream = _BedStream(Path(f"{prefix}.tre.bed"), compress=gzip_beds)
    uni_stream = _BedStream(Path(f"{prefix}.tss_unidirectional.bed"), compress=gzip_beds) if want_pints else None
    div_stream = _BedStream(Path(f"{prefix}.tss_divergent.bed"), compress=gzip_beds) if want_pints else None

    tre_bw = IntervalWriter(f"{prefix}.tre.prob.bw", bw_header) if (save_bigwig and bw_header) else None
    pl_prob_bw = (
        IntervalWriter(f"{prefix}.plus.prob.bw", bw_header)
        if (save_stranded_bigwigs and has_stranded and bw_header)
        else None
    )
    mn_prob_bw = (
        IntervalWriter(f"{prefix}.minus.prob.bw", bw_header)
        if (save_stranded_bigwigs and has_stranded and bw_header)
        else None
    )

    n_tre = 0
    n_uni_pl = 0
    n_uni_mn = 0
    n_div = 0
    nfrs: list[int] = []
    tot_chunks = 0
    tot_skipped = 0

    def _write_prob_bw(writer: IntervalWriter | None, chrom: str, probs: np.ndarray | None, stride: int) -> None:
        if writer is None or probs is None:
            return
        idx = np.flatnonzero(probs >= bw_min_score)
        if len(idx):
            writer.write(chrom, idx * stride, (idx + 1) * stride, probs[idx])

    with tre_stream as tre_fh:
        uni_fh = uni_stream.__enter__() if uni_stream is not None else None
        div_fh = div_stream.__enter__() if div_stream is not None else None
        if tre_bw is not None:
            tre_bw.__enter__()
        if pl_prob_bw is not None:
            pl_prob_bw.__enter__()
        if mn_prob_bw is not None:
            mn_prob_bw.__enter__()
        try:
            for pred in predict_genome_v2(
                model,
                pl_bigwig,
                mn_bigwig,
                chroms=ordered_chroms,
                min_chrom_len=min_chrom_len,
                library_size=library_size,
                chunk_size=chunk_size,
                crop_size=crop_size,
                batch_size=batch_size,
                device=dev,
                dtype=dtype,
                input_mode=in_mode,
                clade_head=active_head,
                return_stranded=want_str_tracks,
                return_profile=False,
                skip_empty=skip_empty,
                compile_model=compile_model,
                compile_cache_dir=compile_cache_dir,
                prefetch=prefetch,
                verbose=verbose,
            ):
                tot_chunks += pred.n_chunks_total
                tot_skipped += pred.n_chunks_skipped
                stride = pred.output_stride

                # 1. Unstranded TRE calls
                if pred.binary_probs is not None:
                    ts, te, tsc, tsum = call_summit_peaks_1d(
                        pred.binary_probs,
                        stride,
                        min_score=threshold,
                        smooth_bp=smooth_bp,
                        min_dist_bp=min_dist_bp,
                        boundary_frac=boundary_frac,
                        max_half_width_bp=max_half_width_bp,
                        valley_merge_frac=valley_merge_frac,
                        summit_track=pred.summit_probs,
                    )
                    for st, en, sc, sm in zip(ts, te, tsc, tsum):
                        n_tre += 1
                        tre_fh.write(f"{pred.chrom}\t{int(st)}\t{int(en)}\ttre_{n_tre}\t{float(sc):.4f}\t.\t{int(sm)}\n")
                    _write_prob_bw(tre_bw, pred.chrom, pred.binary_probs, stride)

                # 2. PINTS-style +/- strand TSS & divergent-pair calls
                if want_pints and pred.stranded_binary_probs is not None:
                    u_pks, d_pks = call_pints_peaks_1d(
                        pred.stranded_binary_probs,
                        stride,
                        summit_probs_2ch=pred.stranded_summit_probs,
                        threshold=threshold,
                        smooth_bp=smooth_bp,
                        min_dist_bp=min_dist_bp,
                        boundary_frac=boundary_frac,
                        max_half_width_bp=max_half_width_bp if max_half_width_bp is not None else 300,
                        valley_merge_frac=valley_merge_frac,
                        max_divergent_dist_bp=max_divergent_dist_bp,
                    )
                    for st, en, sc, strand, sm in u_pks:
                        if strand == "+":
                            n_uni_pl += 1
                        else:
                            n_uni_mn += 1
                        uni_fh.write(
                            f"{pred.chrom}\t{st}\t{en}\tpeak_{n_uni_pl + n_uni_mn}\t{sc:.4f}\t{strand}\t{sm}\n"
                        )
                    for st, en, sc, m_sm, p_sm, nfr in d_pks:
                        n_div += 1
                        nfrs.append(nfr)
                        div_fh.write(
                            f"{pred.chrom}\t{st}\t{en}\tdiv_{n_div}\t{sc:.4f}\t.\t{m_sm}\t{p_sm}\t{nfr}\n"
                        )

                if pred.stranded_binary_probs is not None:
                    _write_prob_bw(pl_prob_bw, pred.chrom, pred.stranded_binary_probs[0], stride)
                    _write_prob_bw(mn_prob_bw, pred.chrom, pred.stranded_binary_probs[1], stride)
        finally:
            if mn_prob_bw is not None:
                mn_prob_bw.__exit__(None, None, None)
            if pl_prob_bw is not None:
                pl_prob_bw.__exit__(None, None, None)
            if tre_bw is not None:
                tre_bw.__exit__(None, None, None)
            if div_stream is not None:
                div_stream.__exit__(None, None, None)
            if uni_stream is not None:
                uni_stream.__exit__(None, None, None)

    elapsed = time.time() - t0
    summary = {
        "elapsed_s": round(elapsed, 2),
        "clade_head": active_head,
        "n_chroms": len(ordered_chroms),
        "n_chunks_total": tot_chunks,
        "n_chunks_skipped": tot_skipped,
        "skip_pct": round(100.0 * tot_skipped / tot_chunks, 1) if tot_chunks else 0.0,
        "n_tre": n_tre,
        "n_tss_plus": n_uni_pl,
        "n_tss_minus": n_uni_mn,
        "n_divergent": n_div,
        "median_nfr_bp": float(statistics.median(nfrs)) if nfrs else float("nan"),
        "outputs": {
            "tre_bed": str(tre_stream.path),
            **({"tss_unidirectional_bed": str(uni_stream.path)} if uni_stream is not None else {}),
            **({"tss_divergent_bed": str(div_stream.path)} if div_stream is not None else {}),
            **({"tre_prob_bw": f"{prefix}.tre.prob.bw"} if tre_bw is not None else {}),
            **(
                {
                    "plus_prob_bw": f"{prefix}.plus.prob.bw",
                    "minus_prob_bw": f"{prefix}.minus.prob.bw",
                }
                if pl_prob_bw is not None
                else {}
            ),
        },
    }
    if verbose:
        nfr_s = f", med_NFR={summary['median_nfr_bp']:.1f}bp" if nfrs else ""
        print(
            f"Done in {elapsed:.1f}s (skipped {tot_skipped}/{tot_chunks} empty chunks = {summary['skip_pct']:.1f}%): "
            f"{n_tre:,} TREs"
            + (f", {n_uni_pl + n_uni_mn:,} +/- TSSs (+:{n_uni_pl:,} / -:{n_uni_mn:,}), {n_div:,} divergent pairs{nfr_s}" if want_pints else ""),
            flush=True,
        )
    return summary
