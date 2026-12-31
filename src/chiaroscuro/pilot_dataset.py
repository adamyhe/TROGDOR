# pilot_dataset.py
"""Multi-sample balanced dataset & depth-consistent transforms for the
DBNascent -> 5'-cap pilot.

Solves the key v0.1 data/loader limitations:
- Global depth-consistent ``log1p(reads_per_10M)`` normalization (no 262 kb
  per-window quantile distortion or saturation).
- Stochastic binomial read downsampling on raw counts during training for
  low-depth robustness.
- Hierarchical balanced sampling across ``(organism, biosample)`` -> condition
  so abundant lines (K562/HEK293/mESC) do not dominate rarer biosamples.
- Explicit 3-regime window sampling: peak-centered positives (50%), active
  gene-body hard negatives flanking peaks (30%), and random genome tiles (20%).
- Observability masking (``y_mask``) that zeroes out loss on clone-discordant
  cap peaks with zero input nascent reads within +/-500 bp.
- Defensive ``abs()`` on both input and target minus-strand tracks (procap-atlas
  stores minus strand negative; DBNascent and nasti-critters store it positive).
"""

from __future__ import annotations

import csv
import gzip
import math
import struct
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig, read_values


def bw_sum_data(path: str | Path) -> float | None:
    """Read ``|sumData|`` from a UCSC bigWig's ``totalSummary`` header in O(1).

    Returns ``None`` if the file has no ``totalSummary`` block (e.g., some
    minimal synthetic bigWigs in tests).
    """
    with open(path, "rb") as f:
        hdr = f.read(64)
        if len(hdr) < 64:
            return None
        magic_le = struct.unpack("<I", hdr[:4])[0]
        if magic_le == 0x888FFC26:
            endian = "<"
        else:
            magic_be = struct.unpack(">I", hdr[:4])[0]
            if magic_be == 0x888FFC26:
                endian = ">"
            else:
                return None
        total_summary_offset = struct.unpack(endian + "Q", hdr[44:52])[0]
        if total_summary_offset == 0:
            return None
        f.seek(total_summary_offset)
        buf = f.read(40)
        if len(buf) < 40:
            return None
        _bases, _min_v, _max_v, sum_data, _sum_sq = struct.unpack(endian + "Qdddd", buf)
        return float(abs(sum_data))


def log1p_depth_normalize(
    x: np.ndarray | torch.Tensor,
    library_size: float,
    scale: float = 1e7,
) -> np.ndarray | torch.Tensor:
    """Global depth-consistent ``log1p(|x| * scale / library_size)``.

    With ``scale=1e7`` (reads per 10M), 1 read in a 10M-read library maps to
    ``log1p(1.0) = 0.693``, high pause peaks never saturate, and multiplicative
    ratios (pause index, strand ratio) become additive differences in log space.
    """
    factor = float(scale) / max(float(library_size), 1.0)
    if isinstance(x, torch.Tensor):
        return torch.log1p(x.abs().float() * factor)
    return np.log1p(np.abs(x).astype(np.float32) * factor)


def _boxcar_mean_1d(arr: np.ndarray, width: int) -> np.ndarray:
    """Fast O(L) centered boxcar moving average using cumulative sums."""
    n = len(arr)
    if width <= 1 or n == 0:
        return arr.astype(np.float32, copy=False)
    half = width // 2
    right = width - half
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(arr, dtype=np.float64, out=cs[1:])
    out = np.empty(n, dtype=np.float32)
    if n <= width:
        idx = np.arange(n, dtype=np.int64)
        lo = np.maximum(0, idx - half)
        hi = np.minimum(n, idx + right)
        out[:] = ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)).astype(np.float32)
        return out
    if half > 0:
        hi_l = np.arange(right, half + right, dtype=np.int64)
        out[:half] = (cs[hi_l] / hi_l).astype(np.float32)
    end_mid = n - right + 1
    inv_w = 1.0 / float(width)
    blk = 16_000_000
    for s in range(half, end_mid, blk):
        e = min(end_mid, s + blk)
        lo0 = s - half
        lo1 = e - half
        out[s:e] = ((cs[lo0 + width : lo1 + width] - cs[lo0:lo1]) * inv_w).astype(np.float32)
    if end_mid < n:
        lo_r = np.arange(end_mid - half, n - half, dtype=np.int64)
        out[end_mid:] = ((cs[n] - cs[lo_r]) / (n - lo_r)).astype(np.float32)
    return out


def make_input_features(
    x_raw: np.ndarray,
    library_size: float,
    scale: float = 1e7,
    input_mode: str = "basic",
    contrast_bp: int = 4096,
) -> np.ndarray:
    """Construct input tensor from raw stranded counts ``(2, L)``.

    Modes:
      - ``"basic"`` (2 channels): ``[log1p(pl_10M), log1p(mn_10M)]``
      - ``"enriched"`` (5 channels):
          0: ``log1p(pl_10M)``
          1: ``log1p(mn_10M)``
          2: ``log1p((pl + mn)_10M)`` (nonlinear total activity)
          3: ``log1p((pl + mn)_10M) - boxcar_4kb(log1p((pl + mn)_10M))`` (local contrast)
          4: constant ``log10(max(library_size, 1e5) / 1e7)`` (explicit depth context)
    """
    x_abs = np.abs(x_raw).astype(np.float32, copy=False)
    factor = float(scale) / max(float(library_size), 1.0)
    pl_n = np.log1p(x_abs[0] * factor)
    mn_n = np.log1p(x_abs[1] * factor)
    if input_mode == "basic":
        return np.stack([pl_n, mn_n], axis=0)
    if input_mode != "enriched":
        raise ValueError(f"Unknown input_mode={input_mode!r}; expected 'basic' or 'enriched'.")

    tot_n = np.log1p((x_abs[0] + x_abs[1]) * factor)
    local_bg = _boxcar_mean_1d(tot_n, contrast_bp)
    contrast = (tot_n - local_bg).astype(np.float32)
    depth_val = float(math.log10(max(float(library_size), 1e5) / float(scale)))
    depth_ch = np.full_like(tot_n, depth_val, dtype=np.float32)
    return np.stack([pl_n, mn_n, tot_n, contrast, depth_ch], axis=0)


def input_channels_for_mode(input_mode: str) -> int:
    return 2 if input_mode == "basic" else 5


def random_gaussian_blur_1d(
    x_raw: np.ndarray,
    max_sigma_bp: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply mild 1D Gaussian smoothing along length to simulate GRO/PRO 3'-end jitter."""
    sigma = float(rng.uniform(0.5, max_sigma_bp))
    rad = max(1, int(math.ceil(3.0 * sigma)))
    grid = np.arange(-rad, rad + 1, dtype=np.float32)
    k = np.exp(-0.5 * (grid / sigma) ** 2)
    k /= k.sum()
    out = np.empty_like(x_raw, dtype=np.float32)
    for c in range(x_raw.shape[0]):
        out[c] = np.convolve(np.abs(x_raw[c]), k, mode="same")
    return out


def build_summit_heatmap(
    y_binary: np.ndarray,
    y_profile: np.ndarray,
    output_stride: int,
    sigma_bp: float = 24.0,
) -> np.ndarray:
    """Build a width-invariant CenterNet-style Gaussian summit heatmap ``(1, L_out)`` in [0, 1].

    For each contiguous positive run in ``y_binary``, locates the peak 5'-cap
    summit bin (argmax of ``y_profile[0] + y_profile[1]``, falling back to run
    midpoint if counts are zero) and paints ``exp(-d^2 / (2 * sigma_bp^2))``.
    """
    n_bins = y_binary.shape[-1]
    heat = np.zeros(n_bins, dtype=np.float32)
    pos = y_binary[0] > 0.5
    if not np.any(pos):
        return heat[None, :]

    tot = y_profile[0] + y_profile[1]
    padded = np.concatenate([[False], pos, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    sigma_bins = max(0.5, float(sigma_bp) / float(output_stride))
    rad = int(math.ceil(3.5 * sigma_bins))
    offsets = np.arange(-rad, rad + 1, dtype=np.float32)
    gauss = np.exp(-0.5 * (offsets / sigma_bins) ** 2).astype(np.float32)

    for s, e in zip(starts, ends):
        seg = tot[s:e]
        mx = float(seg.max())
        center = int(s + np.argmax(seg)) if mx > 0.0 else int((s + e - 1) // 2)
        lo = max(0, center - rad)
        hi = min(n_bins, center + rad + 1)
        g_lo = lo - (center - rad)
        g_hi = g_lo + (hi - lo)
        np.maximum(heat[lo:hi], gauss[g_lo:g_hi], out=heat[lo:hi])

    return heat[None, :]


def build_stranded_targets(
    y_binary: np.ndarray,
    y_profile: np.ndarray,
    output_stride: int,
    sigma_bp: float = 24.0,
    min_strand_reads: float = 2.0,
    min_strand_frac: float = 0.05,
    pad_bp: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Derive strand-resolved ``(2, L_out)`` binary peak masks and Gaussian summit heatmaps.

    For each unstranded truth peak ``[s, e]`` in ``y_binary``, inspects the
    stranded 5'-cap counts ``y_profile[0, s:e]`` (+) and ``y_profile[1, s:e]`` (-)
    separately. Active strands (``>= min_strand_reads`` and ``>= min_strand_frac``
    of the peak's reads, with a dominant-strand fallback for shallow peaks) get:
      - a strand-specific binary interval tightened around that strand's cap
        cluster (padded by ``+/- pad_bp``, clipped to ``[s, e]``), and
      - a CenterNet Gaussian summit heatmap centered at that strand's argmax bin.
    """
    n_bins = y_binary.shape[-1]
    y_bin_s = np.zeros((2, n_bins), dtype=np.float32)
    y_sum_s = np.zeros((2, n_bins), dtype=np.float32)
    pos = y_binary[0] > 0.5
    if not np.any(pos):
        return y_bin_s, y_sum_s

    padded = np.concatenate([[False], pos, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    sigma_bins = max(0.5, float(sigma_bp) / float(output_stride))
    rad = int(math.ceil(3.5 * sigma_bins))
    offsets = np.arange(-rad, rad + 1, dtype=np.float32)
    gauss = np.exp(-0.5 * (offsets / sigma_bins) ** 2).astype(np.float32)
    pad_bins = max(1, int(math.ceil(float(pad_bp) / float(output_stride))))

    for s, e in zip(starts, ends):
        seg_pl = y_profile[0, s:e]
        seg_mn = y_profile[1, s:e]
        pl_sum = float(seg_pl.sum())
        mn_sum = float(seg_mn.sum())
        tot = pl_sum + mn_sum

        active = [
            (pl_sum >= min_strand_reads) and (pl_sum >= min_strand_frac * tot),
            (mn_sum >= min_strand_reads) and (mn_sum >= min_strand_frac * tot),
        ]
        if not active[0] and not active[1]:
            if tot > 0.0:
                active[0 if pl_sum >= mn_sum else 1] = True
            else:
                active = [True, True]

        for c, seg in ((0, seg_pl), (1, seg_mn)):
            if not active[c]:
                continue
            nz = np.flatnonzero(seg > 0.0)
            if len(nz) > 0:
                b_lo = max(int(s), int(s + nz[0]) - pad_bins)
                b_hi = min(int(e), int(s + nz[-1]) + pad_bins + 1)
                center = int(s + np.argmax(seg))
            else:
                b_lo, b_hi = int(s), int(e)
                center = int((s + e - 1) // 2)
            y_bin_s[c, b_lo:b_hi] = 1.0
            lo = max(0, center - rad)
            hi = min(n_bins, center + rad + 1)
            g_lo = lo - (center - rad)
            g_hi = g_lo + (hi - lo)
            np.maximum(y_sum_s[c, lo:hi], gauss[g_lo:g_hi], out=y_sum_s[c, lo:hi])

    return y_bin_s, y_sum_s


def binomial_downsample(
    x_raw: np.ndarray,
    usable_reads: float,
    min_depth: float = 5_000_000.0,
    max_depth: float = 100_000_000.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float]:
    """Thin raw count array ``x_raw`` via exact binomial subsampling.

    Samples a simulated target depth log-uniformly in
    ``[min_depth, min(usable_reads, max_depth)]`` and returns
    ``(x_thinned, effective_depth)``. If ``usable_reads <= min_depth``, returns
    ``(x_raw, usable_reads)`` unchanged.
    """
    upper = min(float(usable_reads), float(max_depth))
    if upper <= float(min_depth) or usable_reads <= 0:
        return x_raw, float(usable_reads)

    gen = rng if rng is not None else np.random.default_rng()
    log_target = gen.uniform(math.log(min_depth), math.log(upper))
    target_depth = math.exp(log_target)
    keep_p = min(1.0, max(1e-6, target_depth / float(usable_reads)))

    x_abs = np.abs(x_raw)
    # Fast path: only draw binomial on nonzero entries (nascent RNA is ~95% zero)
    out = np.zeros_like(x_abs, dtype=np.float32)
    nz = x_abs > 0
    if np.any(nz):
        vals = x_abs[nz]
        int_part = np.floor(vals).astype(np.int64)
        frac_part = vals - int_part
        thinned = gen.binomial(int_part, keep_p).astype(np.float32)
        if np.any(frac_part > 0):
            thinned += (frac_part * keep_p).astype(np.float32)
        out[nz] = thinned
    return out, float(usable_reads) * keep_p


def build_observability_mask(
    x_raw: np.ndarray,
    y_binary: np.ndarray,
    output_stride: int,
    radius_bp: int = 500,
    min_obs_reads: float = 1.0,
) -> np.ndarray:
    """Return a float32 ``(1, L_out)`` mask zeroing unobservable positive bins.

    A positive bin (``y_binary == 1``) is masked to 0 if the paired input has
    fewer than ``min_obs_reads`` total reads (plus + minus) within
    ``+/- radius_bp`` around that bin. Negative bins always have mask = 1.
    """
    n_bins = y_binary.shape[-1]
    if min_obs_reads <= 0.0 or not np.any(y_binary > 0):
        return np.ones((1, n_bins), dtype=np.float32)

    # Bin total input counts to output_stride first, then O(L_out) rolling sum
    total_bp = np.abs(x_raw[0]) + np.abs(x_raw[1])
    binned = total_bp.reshape(n_bins, output_stride).sum(axis=1)
    rad_bins = max(1, int(math.ceil(radius_bp / output_stride)))

    cs = np.concatenate([[0.0], np.cumsum(binned, dtype=np.float64)])
    idx = np.arange(n_bins)
    lo = np.maximum(0, idx - rad_bins)
    hi = np.minimum(n_bins, idx + rad_bins + 1)
    local_reads = cs[hi] - cs[lo]

    mask = np.ones(n_bins, dtype=np.float32)
    pos_any = y_binary.max(axis=0) > 0.5
    unobservable = pos_any & (local_reads < min_obs_reads)
    mask[unobservable] = 0.0
    return mask[None, :]


class _PeakIndex:
    """Fast O(log N) peak interval lookup & binary bin encoding per chromosome."""

    def __init__(self, bed_path: str | Path, allowed_chroms: dict[str, int]):
        opener = gzip.open if str(bed_path).endswith(".gz") else open
        starts_by_c: dict[str, list[int]] = defaultdict(list)
        ends_by_c: dict[str, list[int]] = defaultdict(list)
        with opener(bed_path, "rt") as f:
            for line in f:
                if not line or line.startswith(("#", "track", "browser")):
                    continue
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                chrom = parts[0]
                if chrom not in allowed_chroms:
                    continue
                s, e = int(parts[1]), int(parts[2])
                if e > s:
                    starts_by_c[chrom].append(s)
                    ends_by_c[chrom].append(e)

        self.starts: dict[str, np.ndarray] = {}
        self.ends: dict[str, np.ndarray] = {}
        self.all_peaks: list[tuple[str, int]] = []  # (chrom, midpoint)

        for chrom in sorted(starts_by_c):
            s_arr = np.asarray(starts_by_c[chrom], dtype=np.int64)
            e_arr = np.asarray(ends_by_c[chrom], dtype=np.int64)
            order = np.argsort(s_arr, kind="mergesort")
            s_arr = s_arr[order]
            e_arr = e_arr[order]
            self.starts[chrom] = s_arr
            self.ends[chrom] = e_arr
            mids = (s_arr + e_arr) // 2
            self.all_peaks.extend((chrom, int(m)) for m in mids)

    def encode_window(self, chrom: str, win_start: int, window_size: int, output_stride: int) -> np.ndarray:
        """Return ``(1, window_size // output_stride)`` float32 binary mask."""
        n_bins = window_size // output_stride
        y = np.zeros(n_bins, dtype=np.float32)
        s_arr = self.starts.get(chrom)
        if s_arr is None or len(s_arr) == 0:
            return y[None, :]
        e_arr = self.ends[chrom]
        win_end = win_start + window_size

        # Find peaks with start < win_end; scan backward slightly for long peaks
        hi = int(np.searchsorted(s_arr, win_end, side="left"))
        lo = int(np.searchsorted(s_arr, max(0, win_start - 10_000), side="left"))
        for i in range(lo, hi):
            ps = int(s_arr[i])
            pe = int(e_arr[i])
            if pe <= win_start:
                continue
            b0 = max(0, (ps - win_start) // output_stride)
            b1 = min(n_bins - 1, (pe - 1 - win_start) // output_stride)
            if b0 <= b1:
                y[b0 : b1 + 1] = 1.0
        return y[None, :]


@dataclass(frozen=True)
class SampleEntry:
    condition_id: str
    clade: str
    organism: str
    biosample: str
    protocol: str
    split: str
    usable_reads: float
    input_pl_bw: str
    input_mn_bw: str
    target_id: str
    target_pl_bw: str
    target_mn_bw: str
    target_peaks_bed: str
    target_total_reads: float
    shared_chroms: dict[str, int]


def load_manifest_entries(
    manifest_path: str | Path,
    splits: Sequence[str] = ("train",),
    clades: Sequence[str] | None = ("mammal",),
    organisms: Sequence[str] | None = None,
    biosamples: Sequence[str] | None = None,
    exclude_org_biosamples: Sequence[str] | None = None,
    exclude_protocols: Sequence[str] | None = None,
    exclude_chroms: Sequence[str] = ("chr8", "chr9"),
    include_chroms: Sequence[str] | None = None,
    window_size: int = 65536,
) -> list[SampleEntry]:
    """Parse manifest TSV and resolve shared chromosomes + target read totals."""
    split_set = set(splits)
    clade_set = set(clades) if clades is not None else None
    org_set = set(organisms) if organisms is not None else None
    bio_set = set(biosamples) if biosamples is not None else None
    excl_ob = set(exclude_org_biosamples) if exclude_org_biosamples is not None else set()
    excl_prot = set(exclude_protocols) if exclude_protocols is not None else set()
    excl_chr = set(exclude_chroms) if exclude_chroms is not None else set()
    incl_chr = set(include_chroms) if include_chroms is not None else None

    target_chrom_cache: dict[tuple[str, str], tuple[dict[str, int], float]] = {}
    entries: list[SampleEntry] = []

    with open(manifest_path) as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["suggested_split"] not in split_set:
                continue
            if clade_set is not None and r["clade"] not in clade_set:
                continue
            if org_set is not None and r["organism"] not in org_set:
                continue
            if bio_set is not None and r["biosample"] not in bio_set:
                continue
            if excl_ob and f"{r['organism']}:{r['biosample']}" in excl_ob:
                continue
            if excl_prot and any(p in excl_prot for p in r["protocol"].split(",")):
                continue

            tkey = (r["target_pl_bw"], r["target_mn_bw"])
            if tkey not in target_chrom_cache:
                tpl = open_bigwig(r["target_pl_bw"])
                tmn = open_bigwig(r["target_mn_bw"])
                tc = {c: l for c, l in bw_chrom_sizes(tpl).items() if c in bw_chrom_sizes(tmn)}
                # Target total reads: manifest value or O(1) bigWig totalSummary
                t_reads_str = (r.get("primary_target_reads") or "").strip()
                if t_reads_str:
                    t_reads = float(t_reads_str)
                else:
                    sp = bw_sum_data(r["target_pl_bw"]) or 0.0
                    sm = bw_sum_data(r["target_mn_bw"]) or 0.0
                    t_reads = max(sp + sm, 1.0)
                target_chrom_cache[tkey] = (tc, t_reads)
            t_chroms, t_reads = target_chrom_cache[tkey]

            ipl = open_bigwig(r["input_pl_bw"])
            imn = open_bigwig(r["input_mn_bw"])
            in_pl_c = bw_chrom_sizes(ipl)
            in_mn_c = bw_chrom_sizes(imn)

            shared = {}
            for c, l in in_pl_c.items():
                if c not in in_mn_c or c not in t_chroms:
                    continue
                if c in excl_chr:
                    continue
                if incl_chr is not None and c not in incl_chr:
                    continue
                clen = min(l, in_mn_c[c], t_chroms[c])
                if clen >= window_size:
                    shared[c] = clen
            if not shared:
                continue

            usable = float(r.get("usable_reads") or 0.0)
            if usable <= 0:
                sp = bw_sum_data(r["input_pl_bw"]) or 0.0
                sm = bw_sum_data(r["input_mn_bw"]) or 0.0
                usable = max(sp + sm, 1.0)

            entries.append(
                SampleEntry(
                    condition_id=r["condition_id"],
                    clade=r["clade"],
                    organism=r["organism"],
                    biosample=r["biosample"],
                    protocol=r["protocol"],
                    split=r["suggested_split"],
                    usable_reads=usable,
                    input_pl_bw=r["input_pl_bw"],
                    input_mn_bw=r["input_mn_bw"],
                    target_id=r["primary_target_id"],
                    target_pl_bw=r["target_pl_bw"],
                    target_mn_bw=r["target_mn_bw"],
                    target_peaks_bed=r["target_peaks_bed"],
                    target_total_reads=t_reads,
                    shared_chroms=shared,
                )
            )
    return entries


class MultiSampleCapDataset(Dataset):
    """Balanced multi-sample dataset yielding ``(X, y_binary, y_profile_raw, y_mask, target_scale)``.

    In ``mode="train"``:
        - Each epoch draws ``steps_per_epoch`` windows hierarchically:
          1. Sample ``(organism, biosample)`` with weight ``n_conditions**biosample_temp``
             (``0.0`` = strictly uniform across biosamples).
          2. Sample one condition uniformly within that biosample.
          3. Sample window regime: ``pos_frac`` peak-centered, ``hard_neg_frac``
             flanking gene-body hard negative (+/- 3..25 kb from a peak),
             remainder uniform random genome.
        - Applies optional binomial read downsampling on raw input counts,
          ``log1p_depth_normalize``, observability masking, and reverse-complement
          augmentation (swapping strands on both ``X`` and ``y_profile_raw``).

    In ``mode="val"``:
        - Pre-generates a fixed deterministic list of ``val_windows_per_condition``
          windows per condition (same 50/30/20 regime mix, no augmentation) so
          validation metrics are reproducible across epochs.
    """

    def __init__(
        self,
        entries: list[SampleEntry],
        window_size: int = 65536,
        output_stride: int = 4,
        mode: str = "train",
        steps_per_epoch: int = 2048,
        val_windows_per_condition: int = 64,
        biosample_temp: float = 0.0,
        pos_frac: float = 0.50,
        hard_neg_frac: float = 0.30,
        rc_prob: float = 0.50,
        downsample_prob: float = 0.50,
        min_sim_depth: float = 5_000_000.0,
        max_sim_depth: float = 100_000_000.0,
        norm_scale: float = 1e7,
        input_mode: str = "basic",
        blur_prob: float = 0.0,
        max_blur_sigma_bp: float = 10.0,
        summit_sigma_bp: float = 24.0,
        stranded_heads: bool = False,
        joint_stranded_heads: bool = False,
        obs_radius_bp: int = 500,
        min_obs_reads: float = 1.0,
        seed: int = 42,
    ):
        if not entries:
            raise ValueError("MultiSampleCapDataset received empty entries list.")
        if window_size % output_stride != 0:
            raise ValueError(f"window_size ({window_size}) must be divisible by output_stride ({output_stride})")
        if mode not in ("train", "val"):
            raise ValueError(f"mode must be 'train' or 'val', got {mode!r}")

        self.entries = entries
        self.window_size = window_size
        self.output_stride = output_stride
        self.mode = mode
        self.steps_per_epoch = steps_per_epoch
        self.pos_frac = pos_frac
        self.hard_neg_frac = hard_neg_frac
        self.rc_prob = rc_prob if mode == "train" else 0.0
        self.downsample_prob = downsample_prob if mode == "train" else 0.0
        self.min_sim_depth = min_sim_depth
        self.max_sim_depth = max_sim_depth
        self.norm_scale = norm_scale
        self.input_mode = input_mode
        self.blur_prob = blur_prob if mode == "train" else 0.0
        self.max_blur_sigma_bp = max_blur_sigma_bp
        self.summit_sigma_bp = summit_sigma_bp
        self.stranded_heads = bool(stranded_heads)
        self.joint_stranded_heads = bool(joint_stranded_heads)
        self.obs_radius_bp = obs_radius_bp
        self.min_obs_reads = min_obs_reads
        self.seed = seed

        # Index peaks once per unique (target_peaks_bed, chrom_set)
        self._peak_indices: dict[int, _PeakIndex] = {}
        bed_cache: dict[tuple[str, tuple[str, ...]], _PeakIndex] = {}
        self._chrom_weights: dict[int, tuple[list[str], np.ndarray]] = {}

        for i, e in enumerate(entries):
            ckey = (e.target_peaks_bed, tuple(sorted(e.shared_chroms.keys())))
            if ckey not in bed_cache:
                bed_cache[ckey] = _PeakIndex(e.target_peaks_bed, e.shared_chroms)
            self._peak_indices[i] = bed_cache[ckey]

            chroms = sorted(e.shared_chroms.keys())
            lens = np.asarray([e.shared_chroms[c] - window_size + 1 for c in chroms], dtype=np.float64)
            lens = np.maximum(lens, 1.0)
            self._chrom_weights[i] = (chroms, lens / lens.sum())

        # Group entry indices by (organism, biosample) for balanced hierarchical sampling
        bio_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, e in enumerate(entries):
            bio_groups[(e.organism, e.biosample)].append(i)
        self._bio_keys = sorted(bio_groups.keys())
        self._bio_entries = [bio_groups[k] for k in self._bio_keys]
        raw_w = np.asarray([len(g) ** biosample_temp for g in self._bio_entries], dtype=np.float64)
        self._bio_probs = raw_w / raw_w.sum()

        # Lazy per-worker bigWig handle cache (not pickled across DataLoader workers)
        self._bw_cache: dict[str, object] = {}

        # Pre-generate deterministic validation windows if mode == "val"
        self._val_plan: list[tuple[int, str, int]] = []
        if mode == "val":
            rng = np.random.default_rng(seed)
            for entry_idx in range(len(entries)):
                for _ in range(val_windows_per_condition):
                    chrom, win_start = self._sample_window_coords(entry_idx, rng)
                    self._val_plan.append((entry_idx, chrom, win_start))

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_bw_cache"] = {}
        return state

    def _get_bw(self, path: str):
        bw = self._bw_cache.get(path)
        if bw is None:
            bw = open_bigwig(path)
            self._bw_cache[path] = bw
        return bw

    def _sample_window_coords(self, entry_idx: int, rng: np.random.Generator) -> tuple[str, int]:
        e = self.entries[entry_idx]
        pidx = self._peak_indices[entry_idx]
        u = float(rng.random())

        if pidx.all_peaks and u < self.pos_frac + self.hard_neg_frac:
            chrom, mid = pidx.all_peaks[int(rng.integers(0, len(pidx.all_peaks)))]
            clen = e.shared_chroms[chrom]
            if u < self.pos_frac:
                # Peak-centered with jitter inside the valid interior
                max_jit = self.window_size // 4
                jitter = int(rng.integers(-max_jit, max_jit + 1))
                center = mid + jitter
            else:
                # Flanking active gene-body / neighborhood hard negative (+/- 3..25 kb)
                sign = -1 if rng.random() < 0.5 else 1
                offset = int(rng.integers(3_000, min(25_000, max(3_001, self.window_size // 2))))
                center = mid + sign * offset
            win_start = max(0, min(center - self.window_size // 2, clen - self.window_size))
            return chrom, int(win_start)

        # Uniform random genomic window weighted by chromosome length
        chroms, probs = self._chrom_weights[entry_idx]
        chrom = chroms[int(rng.choice(len(chroms), p=probs))]
        clen = e.shared_chroms[chrom]
        win_start = int(rng.integers(0, max(1, clen - self.window_size + 1)))
        return chrom, win_start

    def __len__(self) -> int:
        return self.steps_per_epoch if self.mode == "train" else len(self._val_plan)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.mode == "val":
            entry_idx, chrom, win_start = self._val_plan[idx]
            rng = None
        else:
            # Per-call entropy independent across forked workers
            rng = np.random.default_rng()
            bio_i = int(rng.choice(len(self._bio_keys), p=self._bio_probs))
            group = self._bio_entries[bio_i]
            entry_idx = group[int(rng.integers(0, len(group)))]
            chrom, win_start = self._sample_window_coords(entry_idx, rng)

        e = self.entries[entry_idx]
        win_end = win_start + self.window_size

        # 1. Read raw input nascent signal (always abs() + nan_to_num)
        in_pl = np.abs(np.nan_to_num(read_values(self._get_bw(e.input_pl_bw), chrom, win_start, win_end)))
        in_mn = np.abs(np.nan_to_num(read_values(self._get_bw(e.input_mn_bw), chrom, win_start, win_end)))
        x_raw = np.stack([in_pl, in_mn], axis=0).astype(np.float32)  # (2, L)

        # 2. Optional training-time depth downsampling (on raw counts!)
        eff_depth = e.usable_reads
        if self.downsample_prob > 0.0 and rng is not None and rng.random() < self.downsample_prob:
            x_raw, eff_depth = binomial_downsample(
                x_raw,
                usable_reads=e.usable_reads,
                min_depth=self.min_sim_depth,
                max_depth=self.max_sim_depth,
                rng=rng,
            )

        # 2b. Optional mild 3'-end Gaussian blur augmentation (bridges PRO-seq <-> GRO-seq)
        if self.blur_prob > 0.0 and rng is not None and rng.random() < self.blur_prob:
            x_raw = random_gaussian_blur_1d(x_raw, max_sigma_bp=self.max_blur_sigma_bp, rng=rng)

        # 3. Depth-consistent (and optional local-contrast + depth-aware) input features
        x_norm = make_input_features(
            x_raw,
            library_size=eff_depth,
            scale=self.norm_scale,
            input_mode=self.input_mode,
        )

        # 4. Read raw stranded 5'-cap targets (always abs()!) and bin to output_stride
        tg_pl = np.abs(np.nan_to_num(read_values(self._get_bw(e.target_pl_bw), chrom, win_start, win_end)))
        tg_mn = np.abs(np.nan_to_num(read_values(self._get_bw(e.target_mn_bw), chrom, win_start, win_end)))
        n_bins = self.window_size // self.output_stride
        y_prof = np.stack(
            [
                tg_pl.reshape(n_bins, self.output_stride).sum(axis=1),
                tg_mn.reshape(n_bins, self.output_stride).sum(axis=1),
            ],
            axis=0,
        ).astype(np.float32)  # (2, L_out)

        # 5. Binary peak labels, width-invariant summit heatmap & observability mask
        y_bin_raw = self._peak_indices[entry_idx].encode_window(
            chrom, win_start, self.window_size, self.output_stride
        )
        y_str_bin = None
        y_str_sum = None
        if self.stranded_heads and not self.joint_stranded_heads:
            y_bin, y_summit = build_stranded_targets(
                y_bin_raw,
                y_prof,
                output_stride=self.output_stride,
                sigma_bp=self.summit_sigma_bp,
            )
        else:
            y_bin = y_bin_raw
            y_summit = build_summit_heatmap(
                y_bin,
                y_prof,
                output_stride=self.output_stride,
                sigma_bp=self.summit_sigma_bp,
            )
            if self.joint_stranded_heads:
                y_str_bin, y_str_sum = build_stranded_targets(
                    y_bin_raw,
                    y_prof,
                    output_stride=self.output_stride,
                    sigma_bp=self.summit_sigma_bp,
                )
        y_mask = build_observability_mask(
            x_raw,
            y_bin,
            output_stride=self.output_stride,
            radius_bp=self.obs_radius_bp,
            min_obs_reads=self.min_obs_reads,
        )

        # 6. Reverse-complement augmentation (swap +/- on BOTH input and stranded targets!)
        if self.rc_prob > 0.0 and rng is not None and rng.random() < self.rc_prob:
            if x_norm.shape[0] == 2:
                x_norm = np.ascontiguousarray(x_norm[[1, 0], ::-1])
            else:
                # Channels 0,1 are stranded (+/-); channels 2.. are strand-symmetric (tot, contrast, depth)
                perm = [1, 0] + list(range(2, x_norm.shape[0]))
                x_norm = np.ascontiguousarray(x_norm[perm, ::-1])
            y_prof = np.ascontiguousarray(y_prof[[1, 0], ::-1])
            if y_bin.shape[0] == 2:
                y_bin = np.ascontiguousarray(y_bin[[1, 0], ::-1])
                y_summit = np.ascontiguousarray(y_summit[[1, 0], ::-1])
            else:
                y_bin = np.ascontiguousarray(y_bin[:, ::-1])
                y_summit = np.ascontiguousarray(y_summit[:, ::-1])
            if y_str_bin is not None and y_str_sum is not None:
                y_str_bin = np.ascontiguousarray(y_str_bin[[1, 0], ::-1])
                y_str_sum = np.ascontiguousarray(y_str_sum[[1, 0], ::-1])
            y_mask = np.ascontiguousarray(y_mask[:, ::-1])

        target_scale = np.array([[self.norm_scale / max(e.target_total_reads, 1.0)]], dtype=np.float32)

        sample: dict[str, torch.Tensor | str] = {
            "x": torch.from_numpy(x_norm),
            "y_binary": torch.from_numpy(y_bin),
            "y_summit": torch.from_numpy(y_summit),
            "y_profile": torch.from_numpy(y_prof),
            "y_mask": torch.from_numpy(y_mask),
            "target_scale": torch.from_numpy(target_scale),
            "clade": e.clade,
        }
        if y_str_bin is not None and y_str_sum is not None:
            sample["y_stranded_binary"] = torch.from_numpy(y_str_bin)
            sample["y_stranded_summit"] = torch.from_numpy(y_str_sum)
        return sample
