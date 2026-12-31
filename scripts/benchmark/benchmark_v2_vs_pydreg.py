#!/usr/bin/env python3
"""Head-to-head benchmark harness: TROGDORv2 checkpoint(s) vs. precomputed pydreg
results in dbnascent-reprocess/results/peaks/ against matched 5'-cap ground truth.

Implements the de-confounded metrics established in docs/peak_calling_handoff.md:
  1. Default peak calling: sensitivity, PPV, F1, call count, median width.
  2. Width-controlled, count-matched peak calling (top N = N_dREG calls placed
     as identical +/-W windows around each caller's center/summit) at BOTH:
       - W = 200 bp (broad TRE scale)
       - W =  25 bp (sharp TSS scale)
  3. Threshold-free continuous bin-level AUPRC & AUROC (at 16 bp resolution).
  4. Point-resolution 5'-TSS localization error: median bp distance from each
     caller's center/summit to the true 5'-cap peak summit (plus stranded
     profile & count correlation when a checkpoint has profile heads).

Can also run with no --checkpoints (pydreg-only) to immediately establish the
pydreg baseline table across val / test / test_proxy / test_species splits.

Examples
--------
Baseline pydreg on held-out splits (fast chrom subset):
    .venv/bin/python scripts/benchmark/benchmark_v2_vs_pydreg.py \
        --manifest data/dbnascent_cap_manifest.tsv \
        --splits val test test_proxy test_species \
        --max_chroms 2 \
        -o data/pydreg_baseline.tsv

Compare multitask & binary TROGDORv2 checkpoints against pydreg:
    .venv/bin/python scripts/benchmark/benchmark_v2_vs_pydreg.py \
        --manifest data/dbnascent_cap_manifest.tsv \
        --splits test test_proxy test_species \
        --checkpoints multitask=models/pilot_multitask/best.torch \
                      binary=models/pilot_binary/best.torch \
        --device cuda \
        -o data/pilot_vs_pydreg.tsv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from chiaroscuro.bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig, read_values
from chiaroscuro.metrics import binary_auprc, binary_auroc
from chiaroscuro.model_v2 import TROGDORv2
from chiaroscuro.pilot_dataset import bw_sum_data, input_channels_for_mode, make_input_features

DEFAULT_DREG_DIR = Path("/oak/stanford/groups/akundaje/ayhe/dbnascent-reprocess/results/peaks")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/dbnascent_cap_manifest.tsv"))
    p.add_argument("--dreg_dir", type=Path, default=DEFAULT_DREG_DIR)
    p.add_argument(
        "--splits",
        nargs="+",
        default=["val", "test", "test_proxy", "test_species", "eval_perturbation"],
        help="Manifest splits to evaluate.",
    )
    p.add_argument("--clades", nargs="+", default=["mammal"])
    p.add_argument("--conditions", nargs="*", default=None, help="Optional explicit condition_id whitelist.")
    p.add_argument(
        "--checkpoints",
        nargs="*",
        default=[],
        help="Checkpoints to benchmark as name=path/to/best.torch (or bare path).",
    )
    p.add_argument(
        "--chroms",
        nargs="*",
        default=None,
        help="Explicit chromosome whitelist (e.g. chr8 chr9). Default: all shared chroms (up to --max_chroms).",
    )
    p.add_argument(
        "--fallback_max_chroms",
        type=int,
        default=None,
        help="If --chroms matches none of a species' chroms (e.g. C. griseus scaffolds), evaluate the top N largest shared chroms instead of skipping.",
    )
    p.add_argument(
        "--max_chroms",
        type=int,
        default=None,
        help="Optional cap on number of shared chromosomes per sample (useful for quick checks).",
    )
    p.add_argument(
        "--min_chrom_len",
        type=int,
        default=0,
        help="Optional minimum chromosome length in bp (skips tiny unplaced contigs, e.g. 100000).",
    )
    p.add_argument(
        "--allow_missing_dreg",
        action="store_true",
        help="Evaluate checkpoints even when precomputed pydreg peaks are absent (matches top-N to truth peak count).",
    )
    p.add_argument("--chunk_size", type=int, default=65536)
    p.add_argument("--crop_size", type=int, default=32768)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--eval_bin_bp", type=int, default=16, help="Bin size for genome-wide AUPRC/AUROC (default: 16).")
    p.add_argument(
        "--default_threshold",
        type=float,
        default=0.5,
        help="Default probability threshold for calibrated TROGDORv2 peak calls (default: 0.5).",
    )
    p.add_argument(
        "--min_dist_bp",
        type=int,
        default=160,
        help="Minimum center-to-center NMS separation in bp for peak calling (default: 160).",
    )
    p.add_argument(
        "--smooth_bp",
        type=int,
        default=32,
        help="Boxcar smoothing width in bp before local-maxima peak detection (default: 32).",
    )
    p.add_argument(
        "--boundary_frac",
        type=float,
        default=0.5,
        help="Peak boundary height fraction relative to smoothed local maximum (default: 0.5).",
    )
    p.add_argument(
        "--max_half_width_bp",
        type=int,
        default=None,
        help="Optional cap on peak half-width expansion in bp (defaults to min_dist_bp).",
    )
    p.add_argument(
        "--valley_merge_frac",
        type=float,
        default=0.75,
        help="Merge adjacent NMS peaks within 2*min_dist_bp if the valley between them stays above this fraction of the smaller peak (1.0 disables; default: 0.75).",
    )
    p.add_argument(
        "--track_source",
        choices=["binary", "summit", "blend"],
        default="binary",
        help="Track used for peak detection & ranking: binary (default), CenterNet summit heatmap, or geometric blend sqrt(binary*summit).",
    )
    p.add_argument(
        "--summit_source",
        choices=["binary", "profile", "summit", "auto"],
        default="binary",
        help="Track used to pinpoint peak summit within each called interval: binary (default), predicted 5'-cap profile, CenterNet summit head, or auto (summit -> profile -> binary).",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument(
        "--clade_head",
        default="auto",
        help="Clade head to select for multi-clade models: 'auto' (match manifest clade, fallback to 'invertebrate' for zero-shot clades or head[0]) or an explicit clade name.",
    )
    p.add_argument("--emit_pints_dir", type=Path, default=None, help="Optional output directory to emit PINTS-style +/- strand TSS and divergent-pair BEDs for stranded or joint-stranded models.")
    p.add_argument("-o", "--output", type=Path, default=None, help="Optional output TSV path.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Fast interval & peak evaluation helpers
# ---------------------------------------------------------------------------


def load_bed_intervals(bed_path: Path, allowed_chroms: set[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load sorted (starts, ends) arrays per chromosome from BED/BED.gz."""
    opener = gzip.open if str(bed_path).endswith(".gz") else open
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with opener(bed_path, "rt") as f:
        for line in f:
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            c = parts[0]
            if c not in allowed_chroms:
                continue
            s, e = int(parts[1]), int(parts[2])
            if e > s:
                by_c[c].append((s, e))
    out = {}
    for c, lst in by_c.items():
        lst.sort()
        arr = np.asarray(lst, dtype=np.int64)
        out[c] = (arr[:, 0], arr[:, 1])
    return out


def load_dreg_peaks(bed_path: Path, allowed_chroms: set[str]):
    """Load dREG peak calls: returns dict[chrom] -> (starts, ends, scores, centers)."""
    opener = gzip.open if str(bed_path).endswith(".gz") else open
    by_c: dict[str, list[tuple[int, int, float, int]]] = defaultdict(list)
    with opener(bed_path, "rt") as f:
        for line in f:
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            c = parts[0]
            if c not in allowed_chroms:
                continue
            s, e = int(parts[1]), int(parts[2])
            score = float(parts[3])
            center = int(round(float(parts[5]))) if len(parts) >= 6 else (s + e) // 2
            by_c[c].append((s, e, score, center))
    out = {}
    for c, lst in by_c.items():
        lst.sort()
        starts = np.asarray([x[0] for x in lst], dtype=np.int64)
        ends = np.asarray([x[1] for x in lst], dtype=np.int64)
        scores = np.asarray([x[2] for x in lst], dtype=np.float32)
        centers = np.asarray([x[3] for x in lst], dtype=np.int64)
        out[c] = (starts, ends, scores, centers)
    return out


def count_overlaps(
    q_starts: np.ndarray, q_ends: np.ndarray, s_starts: np.ndarray, s_ends: np.ndarray
) -> int:
    """Count how many query intervals overlap (>=1 bp) any subject interval.

    Handles unsorted/nested subject intervals safely by merging subject first.
    """
    if len(q_starts) == 0 or len(s_starts) == 0:
        return 0
    order = np.argsort(s_starts, kind="mergesort")
    ss = s_starts[order]
    se = s_ends[order]
    # Merge overlapping subject intervals for O(log N) overlap test
    m_s = [int(ss[0])]
    m_e = [int(se[0])]
    for a, b in zip(ss[1:], se[1:]):
        ai, bi = int(a), int(b)
        if ai <= m_e[-1]:
            if bi > m_e[-1]:
                m_e[-1] = bi
        else:
            m_s.append(ai)
            m_e.append(bi)
    ms = np.asarray(m_s, dtype=np.int64)
    me = np.asarray(m_e, dtype=np.int64)

    # Query [qs, qe) overlaps merged [ms[i], me[i]) iff ms[i] < qe and me[i] > qs
    idx = np.searchsorted(me, q_starts, side="right")
    valid = idx < len(ms)
    hits = np.zeros(len(q_starts), dtype=bool)
    hits[valid] = ms[idx[valid]] < q_ends[valid]
    return int(hits.sum())


def peak_prf(
    pred_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    truth_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    chroms: list[str],
) -> tuple[float, float, float, int]:
    """Compute (sensitivity, ppv, f1, n_pred) across chroms."""
    n_pred = 0
    n_truth = 0
    tp_pred = 0
    tp_truth = 0
    for c in chroms:
        ps, pe = pred_by_c.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        ts, te = truth_by_c.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        n_pred += len(ps)
        n_truth += len(ts)
        tp_pred += count_overlaps(ps, pe, ts, te)
        tp_truth += count_overlaps(ts, te, ps, pe)
    sens = tp_truth / n_truth if n_truth else float("nan")
    ppv = tp_pred / n_pred if n_pred else float("nan")
    f1 = (2 * sens * ppv / (sens + ppv)) if (sens + ppv) > 0 else 0.0
    return sens, ppv, f1, n_pred


def top_n_fixed_width(
    peaks_by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    chrom_lens: dict[str, int],
    top_n: int,
    half_width: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Select top-N peaks by score across chroms and build +/- half_width windows around center."""
    all_items = []
    for c, (_s, _e, scores, centers) in peaks_by_c.items():
        for sc, ctr in zip(scores, centers):
            all_items.append((float(sc), c, int(ctr)))
    if not all_items or top_n <= 0:
        return {}
    all_items.sort(key=lambda x: -x[0])
    chosen = all_items[:top_n]
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _sc, c, ctr in chosen:
        clen = chrom_lens[c]
        by_c[c].append((max(0, ctr - half_width), min(clen, ctr + half_width)))
    out = {}
    for c, lst in by_c.items():
        lst.sort()
        arr = np.asarray(lst, dtype=np.int64)
        out[c] = (arr[:, 0], arr[:, 1])
    return out


def compute_truth_summits(
    truth_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    tgt_pl_bw,
    tgt_mn_bw,
    chrom_lens: dict[str, int],
    chunk_bp: int = 1 << 23,  # 8 Mb chunks (~64 MB peak RAM instead of 3 GB)
) -> dict[str, np.ndarray]:
    """Find the exact 1-bp maximum |pl|+|mn| 5'-cap summit inside each truth peak."""
    summits_by_c: dict[str, np.ndarray] = {}
    for c, (ts, te) in truth_by_c.items():
        if len(ts) == 0:
            summits_by_c[c] = np.zeros(0, dtype=np.int64)
            continue
        clen = chrom_lens[c]
        sums = (ts + te) // 2
        best_val = np.full(len(ts), -1.0, dtype=np.float32)

        for off in range(0, clen, chunk_bp):
            end = min(clen, off + chunk_bp)
            # Peaks overlapping [off, end)
            hi = int(np.searchsorted(ts, end, side="left"))
            lo = int(np.searchsorted(ts, max(0, off - 10_000), side="left"))
            if lo >= hi:
                continue
            pl = np.abs(np.nan_to_num(read_values(tgt_pl_bw, c, off, end)))
            mn = np.abs(np.nan_to_num(read_values(tgt_mn_bw, c, off, end)))
            tot = pl + mn
            for i in range(lo, hi):
                a_i = max(off, int(ts[i]))
                b_i = min(end, int(te[i]))
                if b_i <= a_i:
                    continue
                seg = tot[a_i - off : b_i - off]
                mx = float(seg.max())
                if mx > best_val[i] and mx > 0.0:
                    best_val[i] = mx
                    sums[i] = a_i + int(np.argmax(seg))
        summits_by_c[c] = sums
    return summits_by_c


def read_binned_max(bw, chrom: str, chrom_len: int, bin_bp: int, chunk_bins: int = 1 << 19) -> np.ndarray:
    """Read a bigWig in bounded-memory chunks and max-pool to ``bin_bp`` bins."""
    n_bins = chrom_len // bin_bp
    out = np.zeros(n_bins, dtype=np.float32)
    for b0 in range(0, n_bins, chunk_bins):
        b1 = min(n_bins, b0 + chunk_bins)
        vals = np.nan_to_num(read_values(bw, chrom, b0 * bin_bp, b1 * bin_bp))
        out[b0:b1] = vals.reshape(b1 - b0, bin_bp).max(axis=1)
    return out


def median_summit_error_bp(
    pred_centers_by_c: dict[str, np.ndarray],
    truth_summits_by_c: dict[str, np.ndarray],
    chroms: list[str],
    max_dist: int = 500,
) -> float:
    """Median bp distance from each hit truth 5'-cap summit to nearest called center."""
    dists = []
    for c in chroms:
        pc = pred_centers_by_c.get(c, np.zeros(0, np.int64))
        ts = truth_summits_by_c.get(c, np.zeros(0, np.int64))
        if len(pc) == 0 or len(ts) == 0:
            continue
        pc_s = np.sort(pc)
        idx = np.searchsorted(pc_s, ts)
        d_right = np.where(idx < len(pc_s), np.abs(pc_s[np.minimum(idx, len(pc_s) - 1)] - ts), max_dist + 1)
        d_left = np.where(idx > 0, np.abs(pc_s[np.maximum(idx - 1, 0)] - ts), max_dist + 1)
        d = np.minimum(d_left, d_right)
        hit = d <= max_dist
        if np.any(hit):
            dists.append(d[hit])
    if not dists:
        return float("nan")
    return float(np.median(np.concatenate(dists)))


def encode_truth_bins(
    ts: np.ndarray, te: np.ndarray, chrom_len: int, bin_bp: int
) -> np.ndarray:
    n_bins = chrom_len // bin_bp
    y = np.zeros(n_bins, dtype=np.uint8)
    for a, b in zip(ts, te):
        b0 = max(0, int(a) // bin_bp)
        b1 = min(n_bins - 1, (int(b) - 1) // bin_bp)
        if b0 <= b1:
            y[b0 : b1 + 1] = 1
    return y


# ---------------------------------------------------------------------------
# TROGDORv2 checkpoint loading, whole-chrom inference, and summit peak calling
# ---------------------------------------------------------------------------


def load_v2_checkpoint(path: Path, device: torch.device) -> tuple[TROGDORv2, dict]:
    """Load a TROGDORv2 checkpoint, reading sibling config.json if present."""
    cfg_path = path.parent / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    task = cfg.get("task", "multitask")
    input_mode = cfg.get("input_mode", "basic")
    in_channels = int(cfg.get("in_channels", input_channels_for_mode(input_mode)))
    predict_summit = bool(cfg.get("predict_summit", False) or float(cfg.get("w_summit", 0.0)) > 0.0)
    block_type = str(cfg.get("block_type", "res"))
    default_ks = 7 if block_type == "cheri" else 5
    ks_val = cfg.get("kernel_size")
    kernel_size = int(ks_val) if ks_val is not None else default_ks
    model = TROGDORv2(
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
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval(), cfg


def resolve_clade_head(model: TROGDORv2, manifest_clade: str, requested: str = "auto") -> str | None:
    """Choose which clade head to invoke for a condition."""
    if not model.clade_heads:
        return None
    if requested != "auto":
        return requested if requested in model.clade_heads else model.clade_heads[0]
    if manifest_clade in model.clade_heads:
        return manifest_clade
    if "invertebrate" in model.clade_heads:
        return "invertebrate"
    return model.clade_heads[0]


@torch.no_grad()
def score_chromosome_v2(
    model: TROGDORv2,
    pl_bw,
    mn_bw,
    chrom: str,
    chrom_len: int,
    library_size: float,
    chunk_size: int,
    crop_size: int,
    batch_size: int,
    device: torch.device,
    use_bf16: bool,
    input_mode: str = "basic",
    return_summit: bool = False,
    return_stranded: bool = False,
    return_joint_stranded: bool = False,
    clade_head: str | None = None,
):
    """Slide TROGDORv2 across one chromosome.

    Returns ``(binary_probs, profile_pred_counts)`` by default,
    ``(binary_probs, profile_pred_counts, summit_probs)`` when ``return_summit=True``,
    or ``(binary_probs, profile_pred_counts, summit_probs, stranded_binary_2ch, stranded_summit_2ch)``
    when ``return_joint_stranded=True``.
    For pure ``model.stranded_heads=True``, reduces 2-channel (+/-) outputs to unstranded
    probabilities ``1 - (1 - p+)(1 - p-)`` (binary) and ``max(s+, s-)`` (summit)
    unless ``return_stranded=True``, in which case ``(2, n_bins)`` arrays are returned.
    """
    stride = model.output_stride
    n_bins_total = chrom_len // stride
    margin = (chunk_size - crop_size) // 2
    crop_bins = crop_size // stride
    margin_bins = margin // stride

    pl = np.abs(np.nan_to_num(read_values(pl_bw, chrom, 0, chrom_len)))
    mn = np.abs(np.nan_to_num(read_values(mn_bw, chrom, 0, chrom_len)))
    x_raw = np.stack([pl, mn], axis=0)
    del pl, mn
    x_full = make_input_features(x_raw, library_size=library_size, input_mode=input_mode)
    del x_raw

    # Pad by `margin` on both ends so every interior bin has full context
    pad_right = margin + ((crop_size - (chrom_len % crop_size)) % crop_size)
    x_pad = np.pad(x_full, ((0, 0), (margin, pad_right)), mode="constant")
    del x_full
    starts = list(range(0, chrom_len, crop_size))

    n_bch = 2 if (model.stranded_heads and not model.joint_stranded_heads and return_stranded) else 1
    bin_out = (
        np.zeros((2, n_bins_total) if n_bch == 2 else (n_bins_total,), dtype=np.float32)
        if model.predict_binary
        else None
    )
    prof_out = np.zeros((2, n_bins_total), dtype=np.float32) if model.predict_profile else None
    sum_out = (
        np.zeros((2, n_bins_total) if n_bch == 2 else (n_bins_total,), dtype=np.float32)
        if model.predict_summit
        else None
    )
    str_bin_out = (
        np.zeros((2, n_bins_total), dtype=np.float32)
        if (return_joint_stranded and model.joint_stranded_heads)
        else None
    )
    str_sum_out = (
        np.zeros((2, n_bins_total), dtype=np.float32)
        if (return_joint_stranded and model.joint_stranded_heads)
        else None
    )

    for b0 in range(0, len(starts), batch_size):
        batch_starts = starts[b0 : b0 + batch_size]
        chunks = np.stack([x_pad[:, s : s + chunk_size] for s in batch_starts], axis=0)
        xt = torch.from_numpy(chunks).to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = model(xt, head=clade_head) if model.clade_heads else model(xt)

        if bin_out is not None and "binary_logits" in out:
            raw_p = torch.sigmoid(out["binary_logits"][:, :, margin_bins : margin_bins + crop_bins]).cpu().numpy()
            if n_bch == 2 and raw_p.shape[1] == 2:
                for s, p_arr in zip(batch_starts, raw_p):
                    dst = s // stride
                    take = min(crop_bins, n_bins_total - dst)
                    bin_out[:, dst : dst + take] = p_arr[:, :take]
            else:
                if raw_p.shape[1] == 2:
                    probs = 1.0 - (1.0 - raw_p[:, 0]) * (1.0 - raw_p[:, 1])
                else:
                    probs = raw_p[:, 0]
                for s, p_arr in zip(batch_starts, probs):
                    dst = s // stride
                    take = min(crop_bins, n_bins_total - dst)
                    bin_out[dst : dst + take] = p_arr[:take]

        if sum_out is not None and "summit_logits" in out:
            raw_sp = torch.sigmoid(out["summit_logits"][:, :, margin_bins : margin_bins + crop_bins]).cpu().numpy()
            if n_bch == 2 and raw_sp.shape[1] == 2:
                for s, sp_arr in zip(batch_starts, raw_sp):
                    dst = s // stride
                    take = min(crop_bins, n_bins_total - dst)
                    sum_out[:, dst : dst + take] = sp_arr[:, :take]
            else:
                sprobs = np.maximum(raw_sp[:, 0], raw_sp[:, 1]) if raw_sp.shape[1] == 2 else raw_sp[:, 0]
                for s, sp_arr in zip(batch_starts, sprobs):
                    dst = s // stride
                    take = min(crop_bins, n_bins_total - dst)
                    sum_out[dst : dst + take] = sp_arr[:take]

        if str_bin_out is not None and "stranded_binary_logits" in out:
            sb_p = torch.sigmoid(
                out["stranded_binary_logits"][:, :, margin_bins : margin_bins + crop_bins]
            ).cpu().numpy()
            for s, p_arr in zip(batch_starts, sb_p):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                str_bin_out[:, dst : dst + take] = p_arr[:, :take]

        if str_sum_out is not None and "stranded_summit_logits" in out:
            ss_p = torch.sigmoid(
                out["stranded_summit_logits"][:, :, margin_bins : margin_bins + crop_bins]
            ).cpu().numpy()
            for s, sp_arr in zip(batch_starts, ss_p):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                str_sum_out[:, dst : dst + take] = sp_arr[:, :take]

        if prof_out is not None and "profile_logits" in out:
            plog = out["profile_logits"][:, :, margin_bins : margin_bins + crop_bins]
            tile_bins = model.tile_bins
            B, C, L = plog.shape
            n_tiles = L // tile_bins
            p_dist = torch.softmax(plog.reshape(B, C, n_tiles, tile_bins), dim=-1)
            if "tile_log_counts" in out:
                m_tiles = margin_bins // tile_bins
                lc = out["tile_log_counts"][:, :, m_tiles : m_tiles + n_tiles]
                counts = torch.expm1(lc.clamp(min=0.0, max=15.0)).unsqueeze(-1)
            else:
                counts = 1.0
            pred_c = (p_dist * counts).reshape(B, C, L).cpu().numpy()
            for s, pc_arr in zip(batch_starts, pred_c):
                dst = s // stride
                take = min(crop_bins, n_bins_total - dst)
                prof_out[:, dst : dst + take] = pc_arr[:, :take]

    if return_joint_stranded:
        return bin_out, prof_out, sum_out, str_bin_out, str_sum_out
    if return_summit:
        return bin_out, prof_out, sum_out
    return bin_out, prof_out


def call_summit_peaks_1d(
    scores: np.ndarray,
    output_stride: int,
    min_score: float = 0.05,
    smooth_bp: int = 32,
    min_dist_bp: int = 160,
    boundary_frac: float = 0.5,
    max_half_width_bp: int | None = None,
    valley_merge_frac: float = 0.75,
    summit_track: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast vectorized local-maxima peak caller for continuous 1D tracks.

    Returns ``(starts, ends, peak_scores, summits)`` in bp coordinates.
    Peak intervals are strictly partitioned at inter-peak valleys so adjacent
    peaks never overlap or steal each other's scores/summits, and flat/saturated
    plateaus without a real valley (``valley >= valley_merge_frac * min_peak``
    within ``2 * min_dist_bp``) are merged into a single peak.
    When ``summit_track`` is provided (e.g., total predicted 5'-cap profile
    density from a multitask head), peak detection and interval scoring still
    use ``scores`` while summit coordinates are refined to the maximum of
    ``summit_track`` inside each called interval.
    """
    n = len(scores)
    if n == 0:
        e_i = np.zeros(0, dtype=np.int64)
        return e_i, e_i, np.zeros(0, dtype=np.float32), e_i

    # Light boxcar smoothing for stable local maxima
    k = max(1, smooth_bp // output_stride)
    if k > 1:
        kernel = np.ones(k, dtype=np.float32) / k
        sm = np.convolve(scores, kernel, mode="same")
    else:
        sm = scores

    # Candidate local maxima above min_score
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

    # Greedy non-maximum suppression by raw peak score within min_dist_bp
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

    # Merge adjacent peaks that sit on the same saturated plateau / shoulder
    # (no deep valley between them within 2 * min_dist_bp)
    if valley_merge_frac < 1.0 and len(kept) > 1:
        max_merge_bins = 2 * min_dist_bins
        merged = [kept[0]]
        for pk in kept[1:]:
            prev = merged[-1]
            if pk - prev <= max_merge_bins:
                v_min = float(sm[prev : pk + 1].min())
                smaller = min(float(sm[prev]), float(sm[pk]))
                if v_min >= valley_merge_frac * smaller:
                    # Keep the stronger summit (tie-break by smoothed height)
                    if (float(scores[pk]), float(sm[pk])) > (float(scores[prev]), float(sm[prev])):
                        merged[-1] = pk
                    continue
            merged.append(pk)
        kept = merged

    # Partition territory strictly at inter-peak valleys so intervals never overlap
    # and shoulder peaks can never walk into a neighbor and steal its score/summit.
    m = len(kept)
    valleys = [
        kept[i] + int(np.argmin(sm[kept[i] : kept[i + 1] + 1]))
        for i in range(m - 1)
    ]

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
    """Call PINTS-style strand-resolved (+/-) TSS peaks and divergent pairs on one chromosome.

    Returns
    -------
    unidirectional : list of (start, end, score, strand, summit_bp)
        Every strand-resolved TSS call on '+' and '-' sorted by start.
    divergent : list of (start, end, score, minus_summit_bp, plus_summit_bp, nfr_bp)
        Nearest-neighbor divergent pairs where a '-' TSS lies upstream (left) of a
        '+' TSS with ``0 <= plus_summit - minus_summit <= max_divergent_dist_bp``
        (allowing up to 50 bp overlap for tightly spaced head-to-head TSSs).
    """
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

    # Greedy 1-to-1 pairing of '-' peaks left of '+' peaks within max_divergent_dist_bp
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
# Main benchmark runner
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda") and torch.cuda.is_bf16_supported()

    split_set = set(args.splits)
    clade_set = set(args.clades)
    cond_set = set(args.conditions) if args.conditions else None

    manifest_rows = [
        r
        for r in csv.DictReader(args.manifest.open(), delimiter="\t")
        if r["suggested_split"] in split_set
        and r["clade"] in clade_set
        and (cond_set is None or r["condition_id"] in cond_set)
    ]

    # Parse checkpoints
    models: dict[str, tuple[TROGDORv2, dict]] = {}
    for spec in args.checkpoints:
        if "=" in spec:
            name, path_s = spec.split("=", 1)
        else:
            p_obj = Path(spec)
            name, path_s = p_obj.parent.name, spec
        models[name] = load_v2_checkpoint(Path(path_s), device)

    results = []
    truth_cache: dict[tuple[str, str, str, tuple[str, ...]], tuple] = {}

    for cond_idx, r in enumerate(manifest_rows, 1):
        t_cond0 = time.time()
        cid = r["condition_id"]
        stem = cid.replace("::", "__")
        dreg_full = args.dreg_dir / f"{stem}.dREG.peak.full.bed.gz"
        dreg_raw = args.dreg_dir / f"{stem}.dREG.raw.peak.bed.gz"
        dreg_score_bw_path = args.dreg_dir / f"{stem}.dREG.peak.score.bw"
        has_dreg = dreg_full.exists()
        if not has_dreg and not args.allow_missing_dreg:
            continue

        ipl = open_bigwig(r["input_pl_bw"])
        imn = open_bigwig(r["input_mn_bw"])
        tpl = open_bigwig(r["target_pl_bw"])
        tmn = open_bigwig(r["target_mn_bw"])

        in_c = bw_chrom_sizes(ipl)
        tg_c = bw_chrom_sizes(tpl)
        shared = {
            c: min(in_c[c], tg_c[c])
            for c in in_c
            if c in tg_c and min(in_c[c], tg_c[c]) >= args.min_chrom_len
        }
        if args.chroms:
            eval_chroms = [c for c in args.chroms if c in shared]
            if not eval_chroms and args.fallback_max_chroms is not None:
                eval_chroms = sorted(shared.keys(), key=lambda c: -shared[c])[: args.fallback_max_chroms]
        else:
            # Prefer canonical chromosomes sorted by size descending
            eval_chroms = sorted(shared.keys(), key=lambda c: -shared[c])
            if args.max_chroms is not None:
                eval_chroms = eval_chroms[: args.max_chroms]
        if not eval_chroms:
            continue
        chrom_set = set(eval_chroms)
        chrom_lens = {c: shared[c] for c in eval_chroms}

        tkey = (r["target_peaks_bed"], r["target_pl_bw"], r["target_mn_bw"], tuple(eval_chroms))
        if tkey not in truth_cache:
            t_by_c = load_bed_intervals(Path(r["target_peaks_bed"]), chrom_set)
            t_sums = compute_truth_summits(t_by_c, tpl, tmn, chrom_lens)
            t_bins = {
                c: encode_truth_bins(
                    *t_by_c.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64))),
                    chrom_lens[c],
                    args.eval_bin_bp,
                )
                for c in eval_chroms
            }
            y_all = torch.from_numpy(np.concatenate([t_bins[c] for c in eval_chroms])).long()
            truth_cache[tkey] = (t_by_c, t_sums, y_all)
        truth_by_c, truth_summits_by_c, y_bins_all = truth_cache[tkey]

        # ---- Evaluate pydreg (if available) ----
        if has_dreg:
            dreg_peaks = load_dreg_peaks(dreg_full, chrom_set)
            dreg_raw_peaks = load_dreg_peaks(dreg_raw, chrom_set) if dreg_raw.exists() else dreg_peaks
            dreg_default_iv = {c: (v[0], v[1]) for c, v in dreg_peaks.items()}
            dreg_sens, dreg_ppv, dreg_f1, n_dreg = peak_prf(dreg_default_iv, truth_by_c, eval_chroms)
            dreg_widths = [v[1] - v[0] for v in dreg_peaks.values() if len(v[0])]
            dreg_med_w = float(np.median(np.concatenate(dreg_widths))) if dreg_widths else float("nan")

            dreg_w200_iv = top_n_fixed_width(dreg_peaks, chrom_lens, n_dreg, half_width=200)
            dreg_w25_iv = top_n_fixed_width(dreg_peaks, chrom_lens, n_dreg, half_width=25)
            w200_s, w200_p, w200_f1, _ = peak_prf(dreg_w200_iv, truth_by_c, eval_chroms)
            w25_s, w25_p, w25_f1, _ = peak_prf(dreg_w25_iv, truth_by_c, eval_chroms)
            dreg_summit_err = median_summit_error_bp(
                {c: v[3] for c, v in dreg_peaks.items()}, truth_summits_by_c, eval_chroms
            )

            # Genome-wide 16 bp bin AUPRC/AUROC for pydreg score track
            dreg_auprc = float("nan")
            dreg_auroc = float("nan")
            if dreg_score_bw_path.exists() and y_bins_all.sum() > 0:
                dbw = open_bigwig(str(dreg_score_bw_path))
                d_chroms = bw_chrom_sizes(dbw)
                d_scores = []
                for c in eval_chroms:
                    nb = chrom_lens[c] // args.eval_bin_bp
                    if c in d_chroms:
                        d_scores.append(read_binned_max(dbw, c, chrom_lens[c], args.eval_bin_bp))
                    else:
                        d_scores.append(np.zeros(nb, dtype=np.float32))
                ds_t = torch.from_numpy(np.concatenate(d_scores))
                dreg_auprc = float(binary_auprc(ds_t, y_bins_all).item())
                dreg_auroc = float(binary_auroc(ds_t, y_bins_all).item())

            results.append(
                {
                    "split": r["suggested_split"],
                    "organism": r["organism"],
                    "biosample": r["biosample"],
                    "protocol": r["protocol"],
                    "condition_id": cid,
                    "caller": "pydreg",
                    "n_calls": n_dreg,
                    "med_width": round(dreg_med_w, 1) if not math.isnan(dreg_med_w) else "nan",
                    "def_sens": f"{dreg_sens:.4f}",
                    "def_ppv": f"{dreg_ppv:.4f}",
                    "def_f1": f"{dreg_f1:.4f}",
                    "w200_sens": f"{w200_s:.4f}",
                    "w200_ppv": f"{w200_p:.4f}",
                    "w200_f1": f"{w200_f1:.4f}",
                    "w25_sens": f"{w25_s:.4f}",
                    "w25_ppv": f"{w25_p:.4f}",
                    "w25_f1": f"{w25_f1:.4f}",
                    "bin_auprc": f"{dreg_auprc:.4f}" if not math.isnan(dreg_auprc) else "nan",
                    "bin_auroc": f"{dreg_auroc:.4f}" if not math.isnan(dreg_auroc) else "nan",
                    "summit_med_bp": f"{dreg_summit_err:.1f}" if not math.isnan(dreg_summit_err) else "nan",
                }
            )
        else:
            # No pydreg reference: match top-N count to ground-truth peak count
            n_dreg = sum(len(truth_by_c.get(c, (np.zeros(0),))[0]) for c in eval_chroms)

        # ---- Evaluate each TROGDORv2 checkpoint ----
        lib_size = float(r.get("usable_reads") or 0.0)
        if lib_size <= 0:
            lib_size = max((bw_sum_data(r["input_pl_bw"]) or 0.0) + (bw_sum_data(r["input_mn_bw"]) or 0.0), 1.0)

        for name, (model, cfg) in models.items():
            cand_peaks = {}
            def_peaks_iv = {}
            def_widths = []
            bin_scores_16 = []
            stride = model.output_stride
            pool_k = max(1, args.eval_bin_bp // stride)
            in_mode = cfg.get("input_mode", "basic")
            # For attention models trained on 131kb, match window/crop to training length if larger
            m_chunk = max(args.chunk_size, int(cfg.get("window_size", args.chunk_size))) if model.attn_layers > 0 else args.chunk_size
            m_crop = int(cfg.get("crop_size", args.crop_size)) if m_chunk != args.chunk_size else args.crop_size
            m_bs = max(1, args.batch_size // 2) if (m_chunk > args.chunk_size or stride <= 2) else args.batch_size
            if stride == 1:
                m_bs = max(1, args.batch_size // 4)

            pints_uni_rows: list[tuple] = []
            pints_div_rows: list[tuple] = []
            active_head = resolve_clade_head(model, r["clade"], args.clade_head)
            want_joint_pints = bool(args.emit_pints_dir is not None and model.joint_stranded_heads)
            want_pure_pints = bool(
                args.emit_pints_dir is not None
                and model.stranded_heads
                and not model.joint_stranded_heads
                and model.predict_binary
            )
            want_pints = want_joint_pints or want_pure_pints

            for c in eval_chroms:
                if want_joint_pints:
                    b_probs, p_counts, s_probs, str_bin_2ch, str_sum_2ch = score_chromosome_v2(
                        model,
                        ipl,
                        imn,
                        c,
                        chrom_lens[c],
                        library_size=lib_size,
                        chunk_size=m_chunk,
                        crop_size=m_crop,
                        batch_size=m_bs,
                        device=device,
                        use_bf16=use_bf16,
                        input_mode=in_mode,
                        return_summit=True,
                        return_joint_stranded=True,
                        clade_head=active_head,
                    )
                    if str_bin_2ch is not None:
                        s_2ch = str_sum_2ch if str_sum_2ch is not None else p_counts
                        u_pks, d_pks = call_pints_peaks_1d(
                            str_bin_2ch,
                            stride,
                            summit_probs_2ch=s_2ch,
                            threshold=args.default_threshold,
                            smooth_bp=args.smooth_bp,
                            min_dist_bp=args.min_dist_bp,
                            boundary_frac=args.boundary_frac,
                            max_half_width_bp=args.max_half_width_bp,
                            valley_merge_frac=args.valley_merge_frac,
                        )
                        for st, en, sc, strand, sm in u_pks:
                            pints_uni_rows.append((c, st, en, sc, strand, sm))
                        for st, en, sc, m_sm, p_sm, nfr in d_pks:
                            pints_div_rows.append((c, st, en, sc, m_sm, p_sm, nfr))
                else:
                    b_raw, p_counts, s_raw = score_chromosome_v2(
                        model,
                        ipl,
                        imn,
                        c,
                        chrom_lens[c],
                        library_size=lib_size,
                        chunk_size=m_chunk,
                        crop_size=m_crop,
                        batch_size=m_bs,
                        device=device,
                        use_bf16=use_bf16,
                        input_mode=in_mode,
                        return_summit=True,
                        return_stranded=want_pure_pints,
                        clade_head=active_head,
                    )
                    if want_pure_pints and b_raw is not None and b_raw.ndim == 2:
                        s_2ch = s_raw if (s_raw is not None and s_raw.ndim == 2) else p_counts
                        u_pks, d_pks = call_pints_peaks_1d(
                            b_raw,
                            stride,
                            summit_probs_2ch=s_2ch,
                            threshold=args.default_threshold,
                            smooth_bp=args.smooth_bp,
                            min_dist_bp=args.min_dist_bp,
                            boundary_frac=args.boundary_frac,
                            max_half_width_bp=args.max_half_width_bp,
                            valley_merge_frac=args.valley_merge_frac,
                        )
                        for st, en, sc, strand, sm in u_pks:
                            pints_uni_rows.append((c, st, en, sc, strand, sm))
                        for st, en, sc, m_sm, p_sm, nfr in d_pks:
                            pints_div_rows.append((c, st, en, sc, m_sm, p_sm, nfr))
                        b_probs = 1.0 - (1.0 - b_raw[0]) * (1.0 - b_raw[1])
                        s_probs = np.maximum(s_raw[0], s_raw[1]) if (s_raw is not None and s_raw.ndim == 2) else s_raw
                    else:
                        b_probs, s_probs = b_raw, s_raw
                # Select primary scoring track
                if args.track_source == "summit" and s_probs is not None:
                    track = s_probs
                elif args.track_source == "blend" and b_probs is not None and s_probs is not None:
                    track = np.sqrt(b_probs * s_probs)
                else:
                    track = b_probs if b_probs is not None else (p_counts[0] + p_counts[1])

                # Genome-wide 16bp AUPRC/AUROC always evaluated on binary probs if present
                eval_tr = b_probs if b_probs is not None else track
                nb = chrom_lens[c] // args.eval_bin_bp
                trimmed = eval_tr[: nb * pool_k]
                bin_scores_16.append(trimmed.reshape(nb, pool_k).max(axis=1))

                # Candidate pool down to permissive threshold for top-N matched-count eval
                seed = 0.02 if (b_probs is not None or s_probs is not None) else 0.1
                if args.summit_source == "auto":
                    if s_probs is not None:
                        summit_tr = s_probs
                    elif p_counts is not None:
                        summit_tr = p_counts[0] + p_counts[1]
                    else:
                        summit_tr = None
                elif args.summit_source == "summit" and s_probs is not None:
                    summit_tr = s_probs
                elif args.summit_source == "profile" and p_counts is not None:
                    summit_tr = p_counts[0] + p_counts[1]
                else:
                    summit_tr = None
                cs, ce, csc, csum = call_summit_peaks_1d(
                    track,
                    stride,
                    min_score=seed,
                    smooth_bp=args.smooth_bp,
                    min_dist_bp=args.min_dist_bp,
                    boundary_frac=args.boundary_frac,
                    max_half_width_bp=args.max_half_width_bp,
                    valley_merge_frac=args.valley_merge_frac,
                    summit_track=summit_tr,
                )
                cand_peaks[c] = (cs, ce, csc, csum)

                # Default threshold calls
                def_thr = args.default_threshold if (b_probs is not None or s_probs is not None) else 1.0
                keep = csc >= def_thr
                def_peaks_iv[c] = (cs[keep], ce[keep])
                if np.any(keep):
                    def_widths.append(ce[keep] - cs[keep])

            if want_pints and args.emit_pints_dir is not None:
                args.emit_pints_dir.mkdir(parents=True, exist_ok=True)
                u_path = args.emit_pints_dir / f"{stem}.{name}.peaks_1_unidirectional.bed"
                d_path = args.emit_pints_dir / f"{stem}.{name}.peaks_1_divergent.bed"
                with u_path.open("w") as uf:
                    for idx_p, (ch, st, en, sc, strand, sm) in enumerate(pints_uni_rows, 1):
                        uf.write(f"{ch}\t{st}\t{en}\tpeak_{idx_p}\t{sc:.4f}\t{strand}\t{sm}\n")
                with d_path.open("w") as df:
                    for idx_p, (ch, st, en, sc, m_sm, p_sm, nfr) in enumerate(pints_div_rows, 1):
                        df.write(f"{ch}\t{st}\t{en}\tdiv_{idx_p}\t{sc:.4f}\t.\t{m_sm}\t{p_sm}\t{nfr}\n")

            def_s, def_p, def_f1, n_def = peak_prf(def_peaks_iv, truth_by_c, eval_chroms)
            med_w = float(np.median(np.concatenate(def_widths))) if def_widths else float("nan")

            # Matched-count top-N (N = n_dreg) width-controlled comparisons!
            w200_iv = top_n_fixed_width(cand_peaks, chrom_lens, n_dreg, half_width=200)
            w25_iv = top_n_fixed_width(cand_peaks, chrom_lens, n_dreg, half_width=25)
            w200_s, w200_p, w200_f1, _ = peak_prf(w200_iv, truth_by_c, eval_chroms)
            w25_s, w25_p, w25_f1, _ = peak_prf(w25_iv, truth_by_c, eval_chroms)

            # Summit error on top-N calls (count-matched to dREG!)
            top_n_centers = {}
            all_cands = [
                (float(sc), c, int(ctr))
                for c, (_s, _e, scs, ctrs) in cand_peaks.items()
                for sc, ctr in zip(scs, ctrs)
            ]
            all_cands.sort(key=lambda x: -x[0])
            by_c_ctrs: dict[str, list[int]] = defaultdict(list)
            for _sc, c, ctr in all_cands[:n_dreg]:
                by_c_ctrs[c].append(ctr)
            for c, lst in by_c_ctrs.items():
                top_n_centers[c] = np.asarray(lst, dtype=np.int64)
            summit_err = median_summit_error_bp(top_n_centers, truth_summits_by_c, eval_chroms)

            bs_t = torch.from_numpy(np.concatenate(bin_scores_16))
            m_auprc = float(binary_auprc(bs_t, y_bins_all).item()) if y_bins_all.sum() > 0 else float("nan")
            m_auroc = float(binary_auroc(bs_t, y_bins_all).item()) if y_bins_all.sum() > 0 else float("nan")

            results.append(
                {
                    "split": r["suggested_split"],
                    "organism": r["organism"],
                    "biosample": r["biosample"],
                    "protocol": r["protocol"],
                    "condition_id": cid,
                    "caller": name,
                    "n_calls": n_def,
                    "med_width": round(med_w, 1) if not math.isnan(med_w) else "nan",
                    "def_sens": f"{def_s:.4f}",
                    "def_ppv": f"{def_p:.4f}",
                    "def_f1": f"{def_f1:.4f}",
                    "w200_sens": f"{w200_s:.4f}",
                    "w200_ppv": f"{w200_p:.4f}",
                    "w200_f1": f"{w200_f1:.4f}",
                    "w25_sens": f"{w25_s:.4f}",
                    "w25_ppv": f"{w25_p:.4f}",
                    "w25_f1": f"{w25_f1:.4f}",
                    "bin_auprc": f"{m_auprc:.4f}" if not math.isnan(m_auprc) else "nan",
                    "bin_auroc": f"{m_auroc:.4f}" if not math.isnan(m_auroc) else "nan",
                    "summit_med_bp": f"{summit_err:.1f}" if not math.isnan(summit_err) else "nan",
                }
            )

        print(
            f"[{cond_idx}/{len(manifest_rows)}] {cid} ({len(eval_chroms)} chroms) done in {time.time() - t_cond0:.1f}s",
            flush=True,
        )
        if args.output is not None and results:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = args.output.with_suffix(args.output.suffix + ".tmp")
            with tmp_out.open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(results[0].keys()), delimiter="\t")
                w.writeheader()
                w.writerows(results)
            tmp_out.replace(args.output)

    if args.output is not None and results:
        print(f"Wrote {len(results)} benchmark rows to {args.output}\n", flush=True)

    # Pretty summary table
    hdr = (
        f"{'Split':17s} {'Biosample':14s} {'Proto':7s} {'Caller':12s} {'N':>6s} "
        f"{'DefF1':>6s} {'W200_F1':>7s} {'W25_F1':>7s} {'AUPRC':>7s} {'AUROC':>7s} {'MedBp':>6s}  Condition"
    )
    print(hdr)
    print("-" * len(hdr))
    for x in results:
        print(
            f"{x['split']:17s} {x['biosample']:14s} {x['protocol'][:7]:7s} {x['caller'][:12]:12s} "
            f"{x['n_calls']:6d} {x['def_f1']:>6s} {x['w200_f1']:>7s} {x['w25_f1']:>7s} "
            f"{x['bin_auprc']:>7s} {x['bin_auroc']:>7s} {x['summit_med_bp']:>6s}  {x['condition_id']}"
        )


if __name__ == "__main__":
    main()
