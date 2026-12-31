#!/usr/bin/env python3
"""External Validation, Cross-Protocol Concordance & Tree-of-Life Discovery Suite for TROGDORv2.

Evaluates a frozen TROGDORv2 checkpoint (default: ``models/TROGDORv2_unified.torch``)
using the production fused-Triton + static-compile inference engine across three
complementary regimes defined in ``data/external_eval_manifest.tsv``:

  1. ``paired_cap``: Unseen nascent-RNA + 5'-cap pairs (PRO-cap / GRO-cap / csRNA-seq),
     computing BOTH unstranded TRE metrics (DefF1, W200_F1, W25_F1, AUPRC, AUROC,
     MedBp, plus pydreg comparison when available) AND strand-resolved (+/-) TSS &
     divergent-pair NFR accuracy against true +/- 5'-cap summits.
  2. ``discovery``: Label-free cross-species (e.g. Chivu et al. NSMB 2026 GSE223913
     11-species tree-of-life) and solid-tissue/tumor ChRO-seq discovery, scoring
     BOTH ``mammal`` and ``invertebrate`` clade heads, computing divergent-pair %
     and NFR geometry, head-to-head concordance, and (when a GTF is provided)
     annotated TSS recall/summit error and promoter vs. distal vs. internal gene-body
     breakdown.
  3. ``protocol_pair``: Direct same-biosample cross-protocol / perturbation
     reproducibility (e.g., Jurkat PRO-seq vs ChRO-seq vs leChRO-seq; mESC NELF-B/E
     WT vs dTAG-13 pause-abolition ± heat shock).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from chiaroscuro.bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig, read_values
from chiaroscuro.metrics import binary_auprc, binary_auroc
from chiaroscuro.pilot_dataset import build_stranded_targets, bw_sum_data
from chiaroscuro.predict_v2 import (
    _FixedHeadInferenceWrapper,
    _compute_zero_baselines,
    _configure_inductor_cache,
    _resolve_dtype,
    _should_compile,
    call_pints_peaks_1d,
    call_summit_peaks_1d,
    estimate_library_size,
    load_trogdor_v2,
    resolve_clade_head,
    score_chromosome_array_v2,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/external_eval_manifest.tsv"))
    p.add_argument("--model", type=Path, default=Path("models/TROGDORv2_unified.torch"))
    p.add_argument(
        "--tracks",
        nargs="+",
        default=["paired_cap", "discovery_chro", "discovery_treeoflife", "protocol_pair"],
        help="Manifest tracks to evaluate.",
    )
    p.add_argument("--ids", nargs="*", default=None, help="Optional explicit eval_id whitelist.")
    p.add_argument("--dreg_dir", type=Path, default=Path("/oak/stanford/groups/akundaje/ayhe/dbnascent-reprocess/results/peaks"))
    p.add_argument("--out_dir", type=Path, default=Path("data/external_eval_results"))
    p.add_argument("--out_suffix", type=str, default="", help="Optional suffix appended to output TSV filenames (for parallel jobs).")
    p.add_argument("--chroms", nargs="*", default=None, help="Optional chromosome whitelist (for fast smoke checks).")
    p.add_argument("--max_chroms", type=int, default=None, help="Optional cap on chromosomes per sample.")
    p.add_argument("--min_chrom_len", type=int, default=50_000, help="Skip tiny contigs shorter than this (default: 50000).")
    p.add_argument("--chunk_size", type=int, default=262144)
    p.add_argument("--crop_size", type=int, default=196608)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--eval_bin_bp", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    p.add_argument("--no_compile", action="store_true")
    p.add_argument("--emit_beds", action="store_true", help="Write per-sample TRE and PINTS BEDs under out_dir/beds/.")
    p.add_argument(
        "--only_cached_pairs",
        action="store_true",
        help="In protocol_pair, evaluate only pairs whose endpoints were already scored in this invocation.",
    )
    return p.parse_args()


# ---------------------------------------------------------------------------
# Chromosome-name alias resolution (chrI <-> I, chr1 <-> 1, RefSeq <-> UCSC)
# ---------------------------------------------------------------------------


def _canonical_chrom_key(name: str) -> str:
    low = name.strip()
    if low.lower().startswith("chr"):
        low = low[3:]
    low = low.upper()
    if low in ("M", "MT", "MITO", "CHRM"):
        return "MT"
    return low


def match_chrom_names(
    in_sizes: dict[str, int],
    other_sizes: dict[str, int],
    min_len: int = 0,
) -> dict[str, tuple[str, int]]:
    """Map ``input_chrom -> (other_chrom, min_len_bp)`` across naming conventions."""
    out: dict[str, tuple[str, int]] = {}
    other_by_canon: dict[str, list[str]] = defaultdict(list)
    other_by_len: dict[int, list[str]] = defaultdict(list)
    for oc, ol in other_sizes.items():
        other_by_canon[_canonical_chrom_key(oc)].append(oc)
        other_by_len[ol].append(oc)

    used_other: set[str] = set()
    # Pass 1: exact match
    for ic, il in in_sizes.items():
        if ic in other_sizes:
            ml = min(il, other_sizes[ic])
            if ml >= min_len:
                out[ic] = (ic, ml)
                used_other.add(ic)
    # Pass 2: canonical chr-prefix match (e.g. chrI <-> I, chr1 <-> 1)
    for ic, il in in_sizes.items():
        if ic in out:
            continue
        cands = [oc for oc in other_by_canon.get(_canonical_chrom_key(ic), []) if oc not in used_other]
        if len(cands) == 1:
            oc = cands[0]
            # Sanity-check length within 2% so accidental collisions don't match
            ol = other_sizes[oc]
            if abs(il - ol) <= max(1000, int(0.02 * max(il, ol))):
                ml = min(il, ol)
                if ml >= min_len:
                    out[ic] = (oc, ml)
                    used_other.add(oc)
    # Pass 3: exact unique length match (handles NC_001133.9 <-> chrI)
    in_len_counts: dict[int, int] = defaultdict(int)
    for il in in_sizes.values():
        in_len_counts[il] += 1
    for ic, il in in_sizes.items():
        if ic in out or il < min_len or in_len_counts[il] != 1:
            continue
        cands = [oc for oc in other_by_len.get(il, []) if oc not in used_other]
        if len(cands) == 1:
            oc = cands[0]
            out[ic] = (oc, il)
            used_other.add(oc)
    return out


# ---------------------------------------------------------------------------
# Fast interval, BED, and GTF helpers
# ---------------------------------------------------------------------------


def load_bed_intervals_aliased(
    bed_path: Path,
    other_to_in: dict[str, str],
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Load BED intervals remapped onto input chromosome names."""
    opener = gzip.open if str(bed_path).endswith(".gz") else open
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    canon_map = {_canonical_chrom_key(k): v for k, v in other_to_in.items()}
    with opener(bed_path, "rt") as f:
        for line in f:
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            c_raw = parts[0]
            c_in = other_to_in.get(c_raw) or canon_map.get(_canonical_chrom_key(c_raw))
            if c_in is None:
                continue
            s, e = int(parts[1]), int(parts[2])
            if e > s:
                by_c[c_in].append((s, e))
    out = {}
    for c, lst in by_c.items():
        lst.sort()
        arr = np.asarray(lst, dtype=np.int64)
        out[c] = (arr[:, 0], arr[:, 1])
    return out


def load_dreg_peaks(
    dreg_bed: Path,
    allowed_chroms: set[str],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Load pydreg ``.dREG.peak.full.bed.gz`` -> ``{chrom: (starts, ends, scores, centers)}``."""
    opener = gzip.open if str(dreg_bed).endswith(".gz") else open
    canon_to_in = {_canonical_chrom_key(c): c for c in allowed_chroms}
    by_c: dict[str, list[tuple[int, int, float, int]]] = defaultdict(list)
    with opener(dreg_bed, "rt") as f:
        for line in f:
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            c_raw = parts[0]
            c = c_raw if c_raw in allowed_chroms else canon_to_in.get(_canonical_chrom_key(c_raw))
            if c is None:
                continue
            s, e = int(parts[1]), int(parts[2])
            sc = float(parts[3])
            ctr = int(round(float(parts[5]))) if len(parts) >= 6 else (s + e) // 2
            if e > s:
                by_c[c].append((s, e, sc, ctr))
    out = {}
    for c, lst in by_c.items():
        lst.sort()
        out[c] = (
            np.asarray([x[0] for x in lst], dtype=np.int64),
            np.asarray([x[1] for x in lst], dtype=np.int64),
            np.asarray([x[2] for x in lst], dtype=np.float32),
            np.asarray([x[3] for x in lst], dtype=np.int64),
        )
    return out


def eval_dreg_baseline(
    dreg_dir: Path,
    input_pl_bw: str,
    eval_chroms: list[str],
    chrom_lens: dict[str, int],
    truth_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    u_sums: dict[str, np.ndarray],
    y_u_all: torch.Tensor,
    n_truth: int,
    eval_bin_bp: int = 16,
) -> dict[str, str]:
    """Evaluate companion pydreg peaks + score bigWig if present in ``dreg_dir``."""
    empty = {
        "dreg_n_tre": "",
        "dreg_def_f1": "",
        "dreg_w200_f1": "",
        "dreg_w25_f1": "",
        "dreg_auprc": "",
        "dreg_summit_med_bp": "",
    }
    stem = Path(input_pl_bw).name
    if stem.endswith(".plus.point.bw"):
        stem = stem[: -len(".plus.point.bw")]
    else:
        return empty
    dreg_bed = dreg_dir / f"{stem}.dREG.peak.full.bed.gz"
    if not dreg_bed.exists():
        return empty

    d_pks = load_dreg_peaks(dreg_bed, set(eval_chroms))
    d_def = {c: (v[0], v[1]) for c, v in d_pks.items()}
    _, _, def_f1, n_dreg = peak_prf(d_def, truth_by_c, eval_chroms)
    w200_iv = top_n_fixed_width(d_pks, chrom_lens, n_truth, half_width=200)
    w25_iv = top_n_fixed_width(d_pks, chrom_lens, n_truth, half_width=25)
    _, _, w200_f1, _ = peak_prf(w200_iv, truth_by_c, eval_chroms)
    _, _, w25_f1, _ = peak_prf(w25_iv, truth_by_c, eval_chroms)

    all_cands = sorted(
        [(float(sc), c, int(ctr)) for c, (_s, _e, scs, ctrs) in d_pks.items() for sc, ctr in zip(scs, ctrs)],
        key=lambda x: -x[0],
    )
    top_l: dict[str, list[int]] = defaultdict(list)
    for _sc, c, ctr in all_cands[:n_truth]:
        top_l[c].append(ctr)
    top_ctrs = {c: np.asarray(v, dtype=np.int64) for c, v in top_l.items()}
    med_bp, _, _ = median_nearest_dist_bp(top_ctrs, u_sums, eval_chroms)

    dreg_auprc = float("nan")
    score_bw_p = dreg_dir / f"{stem}.dREG.peak.score.bw"
    if score_bw_p.exists() and y_u_all.sum() > 0:
        try:
            sbw = open_bigwig(str(score_bw_p))
            sbw_c = bw_chrom_sizes(sbw)
            chunks = []
            for c in eval_chroms:
                nb = chrom_lens[c] // eval_bin_bp
                if c in sbw_c and nb > 0:
                    vals = np.nan_to_num(read_values(sbw, c, 0, min(chrom_lens[c], sbw_c[c])))
                    if len(vals) < nb * eval_bin_bp:
                        vals = np.pad(vals, (0, nb * eval_bin_bp - len(vals)))
                    chunks.append(vals[: nb * eval_bin_bp].reshape(nb, eval_bin_bp).max(axis=1).astype(np.float32))
                elif nb > 0:
                    chunks.append(np.zeros(nb, dtype=np.float32))
            if chunks:
                bs = torch.from_numpy(np.concatenate(chunks))
                if len(bs) == len(y_u_all):
                    dreg_auprc = float(binary_auprc(bs, y_u_all).item())
        except Exception:
            pass

    return {
        "dreg_n_tre": str(n_dreg),
        "dreg_def_f1": f"{def_f1:.4f}",
        "dreg_w200_f1": f"{w200_f1:.4f}",
        "dreg_w25_f1": f"{w25_f1:.4f}",
        "dreg_auprc": f"{dreg_auprc:.4f}" if not math.isnan(dreg_auprc) else "nan",
        "dreg_summit_med_bp": f"{med_bp:.1f}" if not math.isnan(med_bp) else "nan",
    }


def load_gtf_annotations(
    gtf_path: Path,
    allowed_chroms: set[str],
) -> tuple[dict[str, np.ndarray], dict[str, tuple[np.ndarray, np.ndarray]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Extract annotated TSS positions, +/-500 bp promoter intervals, and internal gene-body intervals (>500 bp from TSS)."""
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    canon_to_in = {_canonical_chrom_key(c): c for c in allowed_chroms}
    tss_by_c: dict[str, set[int]] = defaultdict(set)
    prom_by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    body_by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)

    with opener(gtf_path, "rt", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 7:
                continue
            ftype = parts[2]
            if ftype not in ("gene", "transcript", "mRNA"):
                continue
            c_raw = parts[0]
            c = c_raw if c_raw in allowed_chroms else canon_to_in.get(_canonical_chrom_key(c_raw))
            if c is None:
                continue
            s = max(0, int(parts[3]) - 1)
            e = int(parts[4])
            strand = parts[6]
            if e <= s:
                continue
            tss = s if strand == "+" else e
            tss_by_c[c].add(tss)
            prom_by_c[c].append((max(0, tss - 500), tss + 500))
            if e - s > 1000:
                if strand == "+":
                    body_by_c[c].append((s + 500, e))
                else:
                    body_by_c[c].append((s, e - 500))

    tss_arr = {c: np.asarray(sorted(v), dtype=np.int64) for c, v in tss_by_c.items()}

    def _pack(d: dict[str, list[tuple[int, int]]]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        res = {}
        for c, lst in d.items():
            lst.sort()
            arr = np.asarray(lst, dtype=np.int64)
            res[c] = (arr[:, 0], arr[:, 1])
        return res

    return tss_arr, _pack(prom_by_c), _pack(body_by_c)


def count_overlaps(q_s: np.ndarray, q_e: np.ndarray, s_s: np.ndarray, s_e: np.ndarray) -> int:
    if len(q_s) == 0 or len(s_s) == 0:
        return 0
    order = np.argsort(s_s, kind="mergesort")
    ss, se = s_s[order], s_e[order]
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
    idx = np.searchsorted(me, q_s, side="right")
    valid = idx < len(ms)
    hits = np.zeros(len(q_s), dtype=bool)
    hits[valid] = ms[idx[valid]] < q_e[valid]
    return int(hits.sum())


def peak_prf(
    pred_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    truth_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    chroms: list[str],
) -> tuple[float, float, float, int]:
    n_pred = n_truth = tp_pred = tp_truth = 0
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


def interval_jaccard(
    a_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    b_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    chroms: list[str],
) -> tuple[float, float, float]:
    na = nb = ha = hb = 0
    for c in chroms:
        as_, ae = a_by_c.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        bs, be = b_by_c.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        na += len(as_)
        nb += len(bs)
        ha += count_overlaps(as_, ae, bs, be)
        hb += count_overlaps(bs, be, as_, ae)
    if na == 0 and nb == 0:
        return 1.0, 1.0, 1.0
    ov = 0.5 * (ha + hb)
    denom = na + nb - ov
    jac = ov / denom if denom > 0 else 0.0
    return jac, (ha / na if na else float("nan")), (hb / nb if nb else float("nan"))


def top_n_fixed_width(
    peaks_by_c: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    chrom_lens: dict[str, int],
    top_n: int,
    half_width: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    all_items = []
    for c, (_s, _e, scores, centers) in peaks_by_c.items():
        for sc, ctr in zip(scores, centers):
            all_items.append((float(sc), c, int(ctr)))
    if not all_items or top_n <= 0:
        return {}
    all_items.sort(key=lambda x: -x[0])
    by_c: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for _sc, c, ctr in all_items[:top_n]:
        clen = chrom_lens[c]
        by_c[c].append((max(0, ctr - half_width), min(clen, ctr + half_width)))
    out = {}
    for c, lst in by_c.items():
        lst.sort()
        arr = np.asarray(lst, dtype=np.int64)
        out[c] = (arr[:, 0], arr[:, 1])
    return out


def median_nearest_dist_bp(
    pred_centers_by_c: dict[str, np.ndarray],
    ref_points_by_c: dict[str, np.ndarray],
    chroms: list[str],
    max_dist: int = 500,
) -> tuple[float, float, float]:
    """Return ``(median_err_bp, recall_within_200bp, recall_within_50bp)``."""
    dists = []
    tot_ref = 0
    hit_200 = 0
    hit_50 = 0
    for c in chroms:
        pc = pred_centers_by_c.get(c, np.zeros(0, np.int64))
        rp = ref_points_by_c.get(c, np.zeros(0, np.int64))
        tot_ref += len(rp)
        if len(pc) == 0 or len(rp) == 0:
            continue
        pc_s = np.sort(pc)
        idx = np.searchsorted(pc_s, rp)
        d_r = np.where(idx < len(pc_s), np.abs(pc_s[np.minimum(idx, len(pc_s) - 1)] - rp), max_dist + 1)
        d_l = np.where(idx > 0, np.abs(pc_s[np.maximum(idx - 1, 0)] - rp), max_dist + 1)
        d = np.minimum(d_l, d_r)
        hit_200 += int((d <= 200).sum())
        hit_50 += int((d <= 50).sum())
        hit = d <= max_dist
        if np.any(hit):
            dists.append(d[hit])
    med = float(np.median(np.concatenate(dists))) if dists else float("nan")
    r200 = hit_200 / tot_ref if tot_ref else float("nan")
    r50 = hit_50 / tot_ref if tot_ref else float("nan")
    return med, r200, r50


def encode_truth_bins(ts: np.ndarray, te: np.ndarray, chrom_len: int, bin_bp: int) -> np.ndarray:
    n_bins = chrom_len // bin_bp
    y = np.zeros(n_bins, dtype=np.uint8)
    for a, b in zip(ts, te):
        b0 = max(0, int(a) // bin_bp)
        b1 = min(n_bins - 1, (int(b) - 1) // bin_bp)
        if b0 <= b1:
            y[b0 : b1 + 1] = 1
    return y


def compute_truth_summits_stranded(
    truth_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    tgt_pl_bw,
    tgt_mn_bw,
    chrom_map: dict[str, tuple[str, int]],
    bin_bp: int = 16,
    chunk_bp: int = 1 << 23,
):
    """Compute unstranded + stranded (+/-) exact 1-bp truth summits, stranded 16 bp truth masks, and truth NFR."""
    unstr_sums: dict[str, np.ndarray] = {}
    pl_sums: dict[str, np.ndarray] = {}
    mn_sums: dict[str, np.ndarray] = {}
    pl_bins: dict[str, np.ndarray] = {}
    mn_bins: dict[str, np.ndarray] = {}
    truth_nfrs: list[int] = []

    for c_in, (c_tg, clen) in chrom_map.items():
        ts, te = truth_by_c.get(c_in, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        nb = clen // bin_bp
        yb_pl = np.zeros(nb, dtype=np.uint8)
        yb_mn = np.zeros(nb, dtype=np.uint8)
        if len(ts) == 0:
            unstr_sums[c_in] = np.zeros(0, dtype=np.int64)
            pl_sums[c_in] = np.zeros(0, dtype=np.int64)
            mn_sums[c_in] = np.zeros(0, dtype=np.int64)
            pl_bins[c_in] = yb_pl
            mn_bins[c_in] = yb_mn
            continue

        sums_u = (ts + te) // 2
        best_u = np.full(len(ts), -1.0, dtype=np.float32)
        best_pl = np.zeros(len(ts), dtype=np.float32)
        best_mn = np.zeros(len(ts), dtype=np.float32)
        pos_pl = np.full(len(ts), -1, dtype=np.int64)
        pos_mn = np.full(len(ts), -1, dtype=np.int64)
        tot_pl = np.zeros(len(ts), dtype=np.float32)
        tot_mn = np.zeros(len(ts), dtype=np.float32)

        for off in range(0, clen, chunk_bp):
            end = min(clen, off + chunk_bp)
            hi = int(np.searchsorted(ts, end, side="left"))
            lo = int(np.searchsorted(ts, max(0, off - 10_000), side="left"))
            if lo >= hi:
                continue
            pl = np.abs(np.nan_to_num(read_values(tgt_pl_bw, c_tg, off, end)))
            mn = np.abs(np.nan_to_num(read_values(tgt_mn_bw, c_tg, off, end)))
            tot = pl + mn
            for i in range(lo, hi):
                a_i = max(off, int(ts[i]))
                b_i = min(end, int(te[i]))
                if b_i <= a_i:
                    continue
                sl = slice(a_i - off, b_i - off)
                seg_t = tot[sl]
                mx = float(seg_t.max())
                if mx > best_u[i] and mx > 0.0:
                    best_u[i] = mx
                    sums_u[i] = a_i + int(np.argmax(seg_t))
                seg_p = pl[sl]
                sp_sum = float(seg_p.sum())
                tot_pl[i] += sp_sum
                mxp = float(seg_p.max())
                if mxp > best_pl[i]:
                    best_pl[i] = mxp
                    pos_pl[i] = a_i + int(np.argmax(seg_p))
                seg_m = mn[sl]
                sm_sum = float(seg_m.sum())
                tot_mn[i] += sm_sum
                mxm = float(seg_m.max())
                if mxm > best_mn[i]:
                    best_mn[i] = mxm
                    pos_mn[i] = a_i + int(np.argmax(seg_m))

        pl_list = []
        mn_list = []
        for i in range(len(ts)):
            denom = float(tot_pl[i] + tot_mn[i])
            if denom <= 0:
                continue
            has_p = (tot_pl[i] / denom >= 0.10) and pos_pl[i] >= 0
            has_m = (tot_mn[i] / denom >= 0.10) and pos_mn[i] >= 0
            if has_p:
                pl_list.append(int(pos_pl[i]))
                b0 = max(0, (int(pos_pl[i]) - 64) // bin_bp)
                b1 = min(nb - 1, (int(pos_pl[i]) + 64) // bin_bp)
                yb_pl[b0 : b1 + 1] = 1
            if has_m:
                mn_list.append(int(pos_mn[i]))
                b0 = max(0, (int(pos_mn[i]) - 64) // bin_bp)
                b1 = min(nb - 1, (int(pos_mn[i]) + 64) // bin_bp)
                yb_mn[b0 : b1 + 1] = 1
            if has_p and has_m:
                nfr = int(pos_pl[i]) - int(pos_mn[i])
                if -50 <= nfr <= 300:
                    truth_nfrs.append(nfr)

        unstr_sums[c_in] = sums_u
        pl_sums[c_in] = np.asarray(pl_list, dtype=np.int64)
        mn_sums[c_in] = np.asarray(mn_list, dtype=np.int64)
        pl_bins[c_in] = yb_pl
        mn_bins[c_in] = yb_mn

    return unstr_sums, pl_sums, mn_sums, pl_bins, mn_bins, truth_nfrs


# ---------------------------------------------------------------------------
# Cached runner manager (reuses compiled static graph per clade_head + chunk)
# ---------------------------------------------------------------------------


class RunnerPool:
    def __init__(self, model, device: torch.device, dtype: str, use_compile: bool):
        self.model = model
        self.device = device
        self.dtype = dtype
        self.torch_dtype, self.autocast_enabled = _resolve_dtype(dtype, device)
        self.use_compile = use_compile and _should_compile("auto", device)
        if self.use_compile:
            _configure_inductor_cache()
        self._cache: dict[tuple[str | None, int, int], tuple] = {}

    def get(self, clade_head: str | None, chunk_size: int, crop_size: int):
        key = (clade_head, chunk_size, crop_size)
        if key not in self._cache:
            wrapper = _FixedHeadInferenceWrapper(
                self.model,
                clade_head=clade_head,
                want_stranded=True,
                want_profile=False,
            )
            runner = wrapper
            compiled_active = False
            if self.use_compile:
                try:
                    runner = torch.compile(wrapper, dynamic=False)
                    compiled_active = True
                except Exception:
                    runner = wrapper
            stride = self.model.output_stride
            zb = _compute_zero_baselines(
                wrapper,
                wrapper.keys,
                2,
                chunk_size,
                ((chunk_size - crop_size) // 2) // stride,
                crop_size // stride,
                self.device,
                self.torch_dtype,
                self.autocast_enabled,
            )
            self._cache[key] = (runner, wrapper.keys, zb, compiled_active)
        return self._cache[key]


def _pick_chunk_crop(
    max_chrom_len: int,
    med_chrom_len: int,
    n_chroms: int,
    default_chunk: int,
    default_crop: int,
    default_bs: int,
) -> tuple[int, int, int]:
    """Choose chunk/crop/batch sizes, avoiding 8x tail-padding waste on fragmented draft scaffolds."""
    if n_chroms > 100 and med_chrom_len < default_chunk:
        return 65536, 32768, 2
    if max_chrom_len >= default_chunk:
        return default_chunk, default_crop, default_bs
    if max_chrom_len >= 65536:
        return 65536, 32768, max(default_bs, 8)
    return 16384, 8192, max(default_bs, 8)


def score_sample(
    pool: RunnerPool,
    pl_bw_path: str,
    mn_bw_path: str,
    chrom_lens: dict[str, int],
    clade_head: str | None,
    args: argparse.Namespace,
    eval_bin_bp: int = 16,
    keep_16bp_tracks: bool = True,
    keep_stranded_16bp: bool = True,
):
    """Score one sample across ``chrom_lens`` and call TRE + PINTS (+/-) peaks."""
    model = pool.model
    stride = model.output_stride
    pool_k = max(1, eval_bin_bp // stride)
    lens = list(chrom_lens.values())
    max_clen = max(lens)
    med_clen = int(statistics.median(lens))
    ch_sz, cr_sz, bs = _pick_chunk_crop(
        max_clen, med_clen, len(lens), args.chunk_size, args.crop_size, args.batch_size
    )
    runner, rkeys, zb, pad_tail = pool.get(clade_head, ch_sz, cr_sz)

    pl_bw = open_bigwig(pl_bw_path)
    mn_bw = open_bigwig(mn_bw_path)
    lib_size = estimate_library_size(pl_bw_path, mn_bw_path, chroms=list(chrom_lens.keys()))

    cand_peaks = {}
    def_iv = {}
    def_widths = []
    bin_16 = {}
    pl_16 = {}
    mn_16 = {}
    pints_pl_sums: dict[str, np.ndarray] = {}
    pints_mn_sums: dict[str, np.ndarray] = {}
    pints_pl_iv: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pints_mn_iv: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    uni_rows: list[tuple] = []
    div_rows: list[tuple] = []
    nfrs: list[int] = []
    tot_chunks = 0
    tot_skipped = 0

    for c, clen in chrom_lens.items():
        pl = np.abs(np.nan_to_num(read_values(pl_bw, c, 0, clen)))
        mn = np.abs(np.nan_to_num(read_values(mn_bw, c, 0, clen)))
        x_raw = np.stack([pl, mn], axis=0)
        del pl, mn

        pred = score_chromosome_array_v2(
            model,
            x_raw,
            c,
            library_size=lib_size,
            chunk_size=ch_sz,
            crop_size=cr_sz,
            batch_size=bs,
            device=pool.device,
            dtype=args.dtype,
            input_mode="basic",
            clade_head=clade_head,
            return_stranded=True,
            return_profile=False,
            skip_empty=True,
            runner=runner,
            runner_keys=rkeys,
            zero_baselines=zb,
            pad_tail_batch=pad_tail,
        )
        del x_raw
        tot_chunks += pred.n_chunks_total
        tot_skipped += pred.n_chunks_skipped

        b_p = pred.binary_probs
        s_p = pred.summit_probs
        nb = clen // eval_bin_bp
        if keep_16bp_tracks and b_p is not None and nb > 0:
            bin_16[c] = b_p[: nb * pool_k].reshape(nb, pool_k).max(axis=1)

        cs, ce, csc, csum = call_summit_peaks_1d(
            b_p,
            stride,
            min_score=0.02,
            smooth_bp=32,
            min_dist_bp=160,
            boundary_frac=0.5,
            valley_merge_frac=1.0,
            summit_track=s_p,
        )
        cand_peaks[c] = (cs, ce, csc, csum)
        keep = csc >= args.threshold
        def_iv[c] = (cs[keep], ce[keep])
        if np.any(keep):
            def_widths.append(ce[keep] - cs[keep])

        if pred.stranded_binary_probs is not None:
            sb = pred.stranded_binary_probs
            ss = pred.stranded_summit_probs
            if keep_16bp_tracks and keep_stranded_16bp and nb > 0:
                pl_16[c] = sb[0, : nb * pool_k].reshape(nb, pool_k).max(axis=1)
                mn_16[c] = sb[1, : nb * pool_k].reshape(nb, pool_k).max(axis=1)
            u_pks, d_pks = call_pints_peaks_1d(
                sb,
                stride,
                summit_probs_2ch=ss,
                threshold=args.threshold,
                smooth_bp=32,
                min_dist_bp=160,
                boundary_frac=0.5,
                max_half_width_bp=300,
                valley_merge_frac=1.0,
            )
            pl_s_l, pl_e_l, pl_sm_l = [], [], []
            mn_s_l, mn_e_l, mn_sm_l = [], [], []
            for st, en, sc, strand, sm in u_pks:
                uni_rows.append((c, st, en, sc, strand, sm))
                if strand == "+":
                    pl_s_l.append(st); pl_e_l.append(en); pl_sm_l.append(sm)
                else:
                    mn_s_l.append(st); mn_e_l.append(en); mn_sm_l.append(sm)
            pints_pl_iv[c] = (np.asarray(pl_s_l, dtype=np.int64), np.asarray(pl_e_l, dtype=np.int64))
            pints_mn_iv[c] = (np.asarray(mn_s_l, dtype=np.int64), np.asarray(mn_e_l, dtype=np.int64))
            pints_pl_sums[c] = np.asarray(pl_sm_l, dtype=np.int64)
            pints_mn_sums[c] = np.asarray(mn_sm_l, dtype=np.int64)
            for st, en, sc, m_sm, p_sm, nfr in d_pks:
                div_rows.append((c, st, en, sc, m_sm, p_sm, nfr))
                nfrs.append(nfr)

    return {
        "lib_size": lib_size,
        "cand_peaks": cand_peaks,
        "def_iv": def_iv,
        "def_widths": np.concatenate(def_widths) if def_widths else np.zeros(0, dtype=np.int64),
        "bin_16": bin_16,
        "pl_16": pl_16,
        "mn_16": mn_16,
        "pints_pl_iv": pints_pl_iv,
        "pints_mn_iv": pints_mn_iv,
        "pints_pl_sums": pints_pl_sums,
        "pints_mn_sums": pints_mn_sums,
        "uni_rows": uni_rows,
        "div_rows": div_rows,
        "nfrs": nfrs,
        "skip_pct": (100.0 * tot_skipped / tot_chunks) if tot_chunks else 0.0,
    }


def _flush_tsv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _write_beds(bed_dir: Path, tag: str, chroms: list[str], res: dict, threshold: float = 0.5) -> None:
    bed_dir.mkdir(parents=True, exist_ok=True)
    with (bed_dir / f"{tag}.tre.bed").open("w") as f:
        i = 0
        for c in chroms:
            cs, ce, csc, csum = res["cand_peaks"][c]
            ds, _ = res["def_iv"][c]
            keep = csc >= threshold if len(ds) else np.zeros(len(cs), dtype=bool)
            for st, en, sc, sm in zip(cs[keep], ce[keep], csc[keep], csum[keep]):
                i += 1
                f.write(f"{c}\t{int(st)}\t{int(en)}\ttre_{i}\t{float(sc):.4f}\t.\t{int(sm)}\n")
    if res["uni_rows"]:
        with (bed_dir / f"{tag}.tss_unidirectional.bed").open("w") as f:
            for i, (c, st, en, sc, strand, sm) in enumerate(res["uni_rows"], 1):
                f.write(f"{c}\t{st}\t{en}\tpeak_{i}\t{sc:.4f}\t{strand}\t{sm}\n")
    if res["div_rows"]:
        with (bed_dir / f"{tag}.tss_divergent.bed").open("w") as f:
            for i, (c, st, en, sc, m_sm, p_sm, nfr) in enumerate(res["div_rows"], 1):
                f.write(f"{c}\t{st}\t{en}\tdiv_{i}\t{sc:.4f}\t.\t{m_sm}\t{p_sm}\t{nfr}\n")


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model, cfg, dev = load_trogdor_v2(args.model, device=args.device)
    pool = RunnerPool(model, dev, args.dtype, use_compile=not args.no_compile)

    manifest_rows = list(csv.DictReader(args.manifest.open(), delimiter="\t"))
    track_set = set(args.tracks)
    id_set = set(args.ids) if args.ids else None

    paired_rows: list[dict] = []
    discovery_rows: list[dict] = []
    pair_rows: list[dict] = []

    # Cache slim scored results ONLY for samples referenced by protocol_pair (saves tens of GB of RAM!)
    needed_for_pairs: set[str] = set()
    if "protocol_pair" in track_set:
        for r in manifest_rows:
            if r["track"] == "protocol_pair":
                needed_for_pairs.add(r["pair_id_a"])
                needed_for_pairs.add(r["pair_id_b"])

    def _slim_for_cache(res: dict) -> dict:
        return {
            "cand_peaks": res["cand_peaks"],
            "def_iv": res["def_iv"],
            "pints_pl_iv": res["pints_pl_iv"],
            "pints_mn_iv": res["pints_mn_iv"],
            "uni_rows": res["uni_rows"],
            "div_rows": res["div_rows"],
            "nfrs": res["nfrs"],
            "bin_16": {c: v.astype(np.float16) for c, v in res["bin_16"].items()},
        }

    scored_cache: dict[tuple[str, str], tuple[list[str], dict[str, int], dict]] = {}
    row_by_id = {r["eval_id"]: r for r in manifest_rows}

    # --- 1. Run paired_cap & discovery tracks ---
    for idx, r in enumerate(manifest_rows, 1):
        track = r["track"]
        eid = r["eval_id"]
        if track == "protocol_pair":
            continue
        if track not in track_set:
            continue
        if id_set is not None and eid not in id_set:
            continue

        t0 = time.time()
        in_pl_p = r["input_pl_bw"]
        in_mn_p = r["input_mn_bw"]
        if not (Path(in_pl_p).exists() and Path(in_mn_p).exists()):
            print(f"[skip] {eid}: missing input bigWigs", flush=True)
            continue

        ipl = open_bigwig(in_pl_p)
        imn = open_bigwig(in_mn_p)
        in_c = bw_chrom_sizes(ipl)
        imn_c = bw_chrom_sizes(imn)
        shared_in = {c: min(in_c[c], imn_c[c]) for c in in_c if c in imn_c}
        # Only apply min_chrom_len if at least one chrom clears it (keeps small microbial/protist contigs!)
        filt_in = {c: l for c, l in shared_in.items() if l >= args.min_chrom_len}
        if filt_in:
            shared_in = filt_in

        if track == "paired_cap":
            tpl_p = r["target_pl_bw"]
            tmn_p = r["target_mn_bw"]
            tbed_p = Path(r["target_peaks_bed"])
            if not (Path(tpl_p).exists() and Path(tmn_p).exists() and tbed_p.exists()):
                print(f"[skip] {eid}: missing target 5'-cap files", flush=True)
                continue
            tpl = open_bigwig(tpl_p)
            tmn = open_bigwig(tmn_p)
            cmap = match_chrom_names(shared_in, bw_chrom_sizes(tpl), min_len=4096)
            if args.chroms:
                cmap = {c: v for c, v in cmap.items() if c in args.chroms}
            if args.max_chroms is not None:
                top_c = sorted(cmap.keys(), key=lambda c: -cmap[c][1])[: args.max_chroms]
                cmap = {c: cmap[c] for c in top_c}
            if not cmap:
                print(f"[skip] {eid}: 0 matched chromosomes between input and target", flush=True)
                continue

            eval_chroms = sorted(cmap.keys(), key=lambda c: -cmap[c][1])
            chrom_lens = {c: cmap[c][1] for c in eval_chroms}
            other_to_in = {v[0]: k for k, v in cmap.items()}
            truth_by_c = load_bed_intervals_aliased(tbed_p, other_to_in)
            n_truth = sum(len(truth_by_c.get(c, (np.zeros(0),))[0]) for c in eval_chroms)
            if n_truth == 0:
                print(f"[skip] {eid}: 0 truth peaks on matched chroms", flush=True)
                continue

            u_sums, pl_sums, mn_sums, pl_tbins, mn_tbins, truth_nfrs = compute_truth_summits_stranded(
                truth_by_c, tpl, tmn, cmap, bin_bp=args.eval_bin_bp
            )
            y_u_all = torch.from_numpy(
                np.concatenate(
                    [
                        encode_truth_bins(
                            *truth_by_c.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64))),
                            chrom_lens[c],
                            args.eval_bin_bp,
                        )
                        for c in eval_chroms
                    ]
                )
            ).long()
            y_pl_all = torch.from_numpy(np.concatenate([pl_tbins[c] for c in eval_chroms])).long()
            y_mn_all = torch.from_numpy(np.concatenate([mn_tbins[c] for c in eval_chroms])).long()
            truth_med_nfr = float(statistics.median(truth_nfrs)) if truth_nfrs else float("nan")

            # Optional pydreg baseline when available in --dreg_dir
            dreg_metrics = eval_dreg_baseline(
                args.dreg_dir, in_pl_p, eval_chroms, chrom_lens, truth_by_c, u_sums, y_u_all, n_truth, args.eval_bin_bp
            )

            # Score default head (and both heads for non-mammals to inspect clade-head transfer!)
            pref_head = resolve_clade_head(model, r["clade"])
            heads_to_run = [pref_head]
            if r["clade"] != "mammal" and model.clade_heads and "mammal" in model.clade_heads and pref_head != "mammal":
                heads_to_run.append("mammal")

            for head in heads_to_run:
                res = score_sample(pool, in_pl_p, in_mn_p, chrom_lens, head, args, eval_bin_bp=args.eval_bin_bp)
                if head == pref_head:
                    if eid in needed_for_pairs:
                        scored_cache[(eid, head or "default")] = (eval_chroms, chrom_lens, _slim_for_cache(res))
                    if args.emit_beds:
                        _write_beds(args.out_dir / "beds", eid, eval_chroms, res, threshold=args.threshold)

                def_s, def_p, def_f1, n_def = peak_prf(res["def_iv"], truth_by_c, eval_chroms)
                w200_iv = top_n_fixed_width(res["cand_peaks"], chrom_lens, n_truth, half_width=200)
                w25_iv = top_n_fixed_width(res["cand_peaks"], chrom_lens, n_truth, half_width=25)
                _, _, w200_f1, _ = peak_prf(w200_iv, truth_by_c, eval_chroms)
                _, _, w25_f1, _ = peak_prf(w25_iv, truth_by_c, eval_chroms)

                # Top-N unstranded summit error
                all_cands = sorted(
                    [
                        (float(sc), c, int(ctr))
                        for c, (_s, _e, scs, ctrs) in res["cand_peaks"].items()
                        for sc, ctr in zip(scs, ctrs)
                    ],
                    key=lambda x: -x[0],
                )
                top_ctrs_l: dict[str, list[int]] = defaultdict(list)
                for _sc, c, ctr in all_cands[:n_truth]:
                    top_ctrs_l[c].append(ctr)
                top_ctrs = {c: np.asarray(v, dtype=np.int64) for c, v in top_ctrs_l.items()}
                u_med_bp, _, _ = median_nearest_dist_bp(top_ctrs, u_sums, eval_chroms)

                bs_u = torch.from_numpy(np.concatenate([res["bin_16"][c] for c in eval_chroms]))
                auprc_u = float(binary_auprc(bs_u, y_u_all).item()) if y_u_all.sum() > 0 else float("nan")
                auroc_u = float(binary_auroc(bs_u, y_u_all).item()) if y_u_all.sum() > 0 else float("nan")

                # Stranded (+/-) evaluation
                pl_auprc = mn_auprc = pl_auroc = mn_auroc = str_med_bp = float("nan")
                if res["pl_16"] and y_pl_all.sum() > 0 and y_mn_all.sum() > 0:
                    bs_pl = torch.from_numpy(np.concatenate([res["pl_16"][c] for c in eval_chroms]))
                    bs_mn = torch.from_numpy(np.concatenate([res["mn_16"][c] for c in eval_chroms]))
                    pl_auprc = float(binary_auprc(bs_pl, y_pl_all).item())
                    mn_auprc = float(binary_auprc(bs_mn, y_mn_all).item())
                    pl_auroc = float(binary_auroc(bs_pl, y_pl_all).item())
                    mn_auroc = float(binary_auroc(bs_mn, y_mn_all).item())
                    e_pl, _, _ = median_nearest_dist_bp(res["pints_pl_sums"], pl_sums, eval_chroms)
                    e_mn, _, _ = median_nearest_dist_bp(res["pints_mn_sums"], mn_sums, eval_chroms)
                    str_med_bp = float(np.nanmean([e_pl, e_mn]))

                n_uni = len(res["uni_rows"])
                n_div = len(res["div_rows"])
                pct_pair = (200.0 * n_div / n_uni) if n_uni else 0.0
                pred_nfr = float(statistics.median(res["nfrs"])) if res["nfrs"] else float("nan")

                paired_rows.append(
                    {
                        "eval_id": eid,
                        "clade": r["clade"],
                        "taxonomy": r.get("taxonomy", ""),
                        "overlap_status": r.get("overlap_status", ""),
                        "organism": r["organism"],
                        "biosample": r["biosample"],
                        "protocol": r["protocol"],
                        "target_assay": r.get("target_assay", ""),
                        "head": head or "default",
                        "n_chroms": len(eval_chroms),
                        "n_truth": n_truth,
                        "n_tre": n_def,
                        "def_f1": f"{def_f1:.4f}",
                        "w200_f1": f"{w200_f1:.4f}",
                        "w25_f1": f"{w25_f1:.4f}",
                        "bin_auprc": f"{auprc_u:.4f}",
                        "bin_auroc": f"{auroc_u:.4f}",
                        "summit_med_bp": f"{u_med_bp:.1f}" if not math.isnan(u_med_bp) else "nan",
                        "str_auprc": f"{0.5 * (pl_auprc + mn_auprc):.4f}" if not math.isnan(pl_auprc) else "nan",
                        "str_auroc": f"{0.5 * (pl_auroc + mn_auroc):.4f}" if not math.isnan(pl_auroc) else "nan",
                        "str_med_bp": f"{str_med_bp:.1f}" if not math.isnan(str_med_bp) else "nan",
                        "n_tss_uni": n_uni,
                        "n_div": n_div,
                        "pct_paired": f"{pct_pair:.1f}",
                        "pred_nfr_bp": f"{pred_nfr:.1f}" if not math.isnan(pred_nfr) else "nan",
                        "truth_nfr_bp": f"{truth_med_nfr:.1f}" if not math.isnan(truth_med_nfr) else "nan",
                        **dreg_metrics,
                    }
                )
            _flush_tsv(args.out_dir / f"external_eval_paired{args.out_suffix}.tsv", paired_rows)
            print(f"[paired_cap] {eid} ({len(eval_chroms)} chroms) done in {time.time() - t0:.1f}s", flush=True)

        elif track.startswith("discovery"):
            eval_chroms = sorted(shared_in.keys(), key=lambda c: -shared_in[c])
            if args.chroms:
                eval_chroms = [c for c in eval_chroms if c in args.chroms]
            if args.max_chroms is not None:
                eval_chroms = eval_chroms[: args.max_chroms]
            if not eval_chroms:
                continue
            chrom_lens = {c: shared_in[c] for c in eval_chroms}
            span_mb = sum(chrom_lens.values()) / 1e6

            # Optional GTF annotation validation
            gtf_p = Path(r["gtf_path"]) if r.get("gtf_path") else None
            has_gtf = bool(gtf_p and gtf_p.exists())
            tss_ann = prom_ann = body_ann = None
            if has_gtf:
                tss_ann, prom_ann, body_ann = load_gtf_annotations(gtf_p, set(eval_chroms))

            # Score BOTH mammal and invertebrate heads to measure clade-head specialization!
            heads = list(model.clade_heads) if model.clade_heads else [None]
            res_by_head: dict[str, dict] = {}
            for head in heads:
                res = score_sample(
                    pool, in_pl_p, in_mn_p, chrom_lens, head, args, eval_bin_bp=args.eval_bin_bp, keep_stranded_16bp=False
                )
                res_by_head[head or "default"] = res

            pref_head = resolve_clade_head(model, r["clade"]) or "default"
            if eid in needed_for_pairs:
                scored_cache[(eid, pref_head)] = (eval_chroms, chrom_lens, _slim_for_cache(res_by_head[pref_head]))
            if args.emit_beds:
                _write_beds(args.out_dir / "beds", eid, eval_chroms, res_by_head[pref_head], threshold=args.threshold)

            # Cross-head agreement (mammal vs invertebrate)
            head_r = head_jac = float("nan")
            if "mammal" in res_by_head and "invertebrate" in res_by_head:
                a16 = np.concatenate([res_by_head["mammal"]["bin_16"][c] for c in eval_chroms if c in res_by_head["mammal"]["bin_16"]])
                b16 = np.concatenate([res_by_head["invertebrate"]["bin_16"][c] for c in eval_chroms if c in res_by_head["invertebrate"]["bin_16"]])
                if len(a16) > 10 and a16.std() > 0 and b16.std() > 0:
                    head_r = float(np.corrcoef(a16, b16)[0, 1])
                head_jac, _, _ = interval_jaccard(res_by_head["mammal"]["def_iv"], res_by_head["invertebrate"]["def_iv"], eval_chroms)

            for hname, res in res_by_head.items():
                n_tre = sum(len(res["def_iv"][c][0]) for c in eval_chroms)
                med_w = float(np.median(res["def_widths"])) if len(res["def_widths"]) else float("nan")
                n_uni = len(res["uni_rows"])
                n_pl = sum(1 for x in res["uni_rows"] if x[4] == "+")
                n_mn = n_uni - n_pl
                n_div = len(res["div_rows"])
                pct_pair = (200.0 * n_div / n_uni) if n_uni else 0.0
                med_nfr = float(statistics.median(res["nfrs"])) if res["nfrs"] else float("nan")
                iqr_nfr = (
                    float(np.percentile(res["nfrs"], 75) - np.percentile(res["nfrs"], 25))
                    if len(res["nfrs"]) >= 4
                    else float("nan")
                )

                tss_med = tss_r200 = tss_r50 = pct_prom = pct_body = pct_dist = float("nan")
                if has_gtf and tss_ann:
                    pred_ctrs = {}
                    for c in eval_chroms:
                        cs, ce, csc, csum = res["cand_peaks"][c]
                        keep = csc >= args.threshold
                        pred_ctrs[c] = csum[keep]
                    tss_med, tss_r200, tss_r50 = median_nearest_dist_bp(pred_ctrs, tss_ann, eval_chroms)
                    if n_tre > 0:
                        n_prom = sum(
                            count_overlaps(*res["def_iv"][c], *prom_ann.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64))))
                            for c in eval_chroms
                        )
                        n_body = sum(
                            count_overlaps(*res["def_iv"][c], *body_ann.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64))))
                            for c in eval_chroms
                        )
                        pct_prom = 100.0 * n_prom / n_tre
                        pct_body = 100.0 * max(0, n_body - 0) / n_tre
                        # Distal = neither promoter nor gene body (approx lower bound; exact via union)
                        n_any_gene = 0
                        for c in eval_chroms:
                            ps, pe = res["def_iv"][c]
                            if len(ps) == 0:
                                continue
                            s1, e1 = prom_ann.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
                            s2, e2 = body_ann.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
                            n_any_gene += count_overlaps(ps, pe, np.concatenate([s1, s2]), np.concatenate([e1, e2]))
                        pct_dist = 100.0 * (n_tre - n_any_gene) / n_tre
                        pct_body = 100.0 * (n_any_gene - n_prom) / n_tre

                discovery_rows.append(
                    {
                        "track": track,
                        "eval_id": eid,
                        "clade": r["clade"],
                        "taxonomy": r.get("taxonomy", ""),
                        "overlap_status": r.get("overlap_status", ""),
                        "organism": r["organism"],
                        "biosample": r["biosample"],
                        "protocol": r["protocol"],
                        "head": hname,
                        "is_pref_head": int(hname == pref_head),
                        "span_mb": f"{span_mb:.1f}",
                        "est_reads_m": f"{res['lib_size'] / 1e6:.1f}",
                        "n_tre": n_tre,
                        "tre_per_mb": f"{n_tre / max(span_mb, 1e-3):.1f}",
                        "med_width": f"{med_w:.0f}" if not math.isnan(med_w) else "nan",
                        "n_tss_pl": n_pl,
                        "n_tss_mn": n_mn,
                        "n_div": n_div,
                        "pct_paired": f"{pct_pair:.1f}",
                        "med_nfr_bp": f"{med_nfr:.1f}" if not math.isnan(med_nfr) else "nan",
                        "iqr_nfr_bp": f"{iqr_nfr:.1f}" if not math.isnan(iqr_nfr) else "nan",
                        "head_bin_r": f"{head_r:.4f}" if not math.isnan(head_r) else "nan",
                        "head_tre_jac": f"{head_jac:.4f}" if not math.isnan(head_jac) else "nan",
                        "gtf_tss_r200": f"{tss_r200:.4f}" if not math.isnan(tss_r200) else "nan",
                        "gtf_tss_r50": f"{tss_r50:.4f}" if not math.isnan(tss_r50) else "nan",
                        "gtf_tss_med_bp": f"{tss_med:.1f}" if not math.isnan(tss_med) else "nan",
                        "pct_promoter": f"{pct_prom:.1f}" if not math.isnan(pct_prom) else "nan",
                        "pct_genebody": f"{pct_body:.1f}" if not math.isnan(pct_body) else "nan",
                        "pct_distal": f"{pct_dist:.1f}" if not math.isnan(pct_dist) else "nan",
                    }
                )
            _flush_tsv(args.out_dir / f"external_eval_discovery{args.out_suffix}.tsv", discovery_rows)
            print(f"[{track}] {eid} ({len(eval_chroms)} chroms, {span_mb:.1f} Mb) done in {time.time() - t0:.1f}s", flush=True)

    # --- 2. Run protocol_pair comparisons (reusing cached predictions whenever available!) ---
    if "protocol_pair" in track_set:
        for r in manifest_rows:
            if r["track"] != "protocol_pair":
                continue
            eid = r["eval_id"]
            if id_set is not None and eid not in id_set:
                continue
            id_a = r["pair_id_a"]
            id_b = r["pair_id_b"]
            if id_a not in row_by_id or id_b not in row_by_id:
                print(f"[skip pair] {eid}: missing {id_a} or {id_b}", flush=True)
                continue
            ra, rb = row_by_id[id_a], row_by_id[id_b]
            head = resolve_clade_head(model, r["clade"]) or "default"
            if args.only_cached_pairs and ((id_a, head) not in scored_cache or (id_b, head) not in scored_cache):
                continue

            # Ensure both are scored on shared chromosomes
            def _get_or_score(rr: dict, rid: str):
                if (rid, head) in scored_cache:
                    return scored_cache[(rid, head)]
                ipl = open_bigwig(rr["input_pl_bw"])
                imn = open_bigwig(rr["input_mn_bw"])
                sh = {c: min(bw_chrom_sizes(ipl)[c], bw_chrom_sizes(imn)[c]) for c in bw_chrom_sizes(ipl) if c in bw_chrom_sizes(imn)}
                filt = {c: l for c, l in sh.items() if l >= args.min_chrom_len}
                if filt:
                    sh = filt
                ec = sorted(sh.keys(), key=lambda c: -sh[c])
                if args.chroms:
                    ec = [c for c in ec if c in args.chroms]
                if args.max_chroms is not None:
                    ec = ec[: args.max_chroms]
                cl = {c: sh[c] for c in ec}
                res = score_sample(pool, rr["input_pl_bw"], rr["input_mn_bw"], cl, head if head != "default" else None, args, eval_bin_bp=args.eval_bin_bp)
                scored_cache[(rid, head)] = (ec, cl, res)
                return ec, cl, res

            ec_a, cl_a, res_a = _get_or_score(ra, id_a)
            ec_b, cl_b, res_b = _get_or_score(rb, id_b)
            common_c = [c for c in ec_a if c in cl_b]
            if not common_c:
                continue

            # 16 bp bin correlation
            va = np.concatenate([res_a["bin_16"][c][: min(len(res_a["bin_16"][c]), len(res_b["bin_16"][c]))] for c in common_c]).astype(np.float32)
            vb = np.concatenate([res_b["bin_16"][c][: min(len(res_a["bin_16"][c]), len(res_b["bin_16"][c]))] for c in common_c]).astype(np.float32)
            bin_r = float(np.corrcoef(va, vb)[0, 1]) if len(va) > 10 and va.std() > 0 and vb.std() > 0 else float("nan")

            tre_jac, a_in_b, b_in_a = interval_jaccard(res_a["def_iv"], res_b["def_iv"], common_c)
            pl_jac, _, _ = interval_jaccard(res_a["pints_pl_iv"], res_b["pints_pl_iv"], common_c)
            mn_jac, _, _ = interval_jaccard(res_a["pints_mn_iv"], res_b["pints_mn_iv"], common_c)

            ctrs_a = {c: res_a["cand_peaks"][c][3][res_a["cand_peaks"][c][2] >= args.threshold] for c in common_c}
            ctrs_b = {c: res_b["cand_peaks"][c][3][res_b["cand_peaks"][c][2] >= args.threshold] for c in common_c}
            sum_agree_bp, _, _ = median_nearest_dist_bp(ctrs_b, ctrs_a, common_c)

            n_a = sum(len(res_a["def_iv"][c][0]) for c in common_c)
            n_b = sum(len(res_b["def_iv"][c][0]) for c in common_c)
            nfr_a = float(statistics.median(res_a["nfrs"])) if res_a["nfrs"] else float("nan")
            nfr_b = float(statistics.median(res_b["nfrs"])) if res_b["nfrs"] else float("nan")
            pair_a = (200.0 * len(res_a["div_rows"]) / len(res_a["uni_rows"])) if res_a["uni_rows"] else 0.0
            pair_b = (200.0 * len(res_b["div_rows"]) / len(res_b["uni_rows"])) if res_b["uni_rows"] else 0.0

            pair_rows.append(
                {
                    "pair_id": eid,
                    "clade": r["clade"],
                    "organism": r["organism"],
                    "comparison": r.get("biosample", ""),
                    "id_a": id_a,
                    "id_b": id_b,
                    "n_chroms": len(common_c),
                    "n_tre_a": n_a,
                    "n_tre_b": n_b,
                    "bin_r": f"{bin_r:.4f}" if not math.isnan(bin_r) else "nan",
                    "tre_jaccard": f"{tre_jac:.4f}",
                    "a_in_b": f"{a_in_b:.4f}",
                    "b_in_a": f"{b_in_a:.4f}",
                    "tss_pl_jac": f"{pl_jac:.4f}",
                    "tss_mn_jac": f"{mn_jac:.4f}",
                    "summit_agree_bp": f"{sum_agree_bp:.1f}" if not math.isnan(sum_agree_bp) else "nan",
                    "pct_paired_a": f"{pair_a:.1f}",
                    "pct_paired_b": f"{pair_b:.1f}",
                    "nfr_a_bp": f"{nfr_a:.1f}" if not math.isnan(nfr_a) else "nan",
                    "nfr_b_bp": f"{nfr_b:.1f}" if not math.isnan(nfr_b) else "nan",
                }
            )
            _flush_tsv(args.out_dir / f"external_eval_pairs{args.out_suffix}.tsv", pair_rows)
            print(
                f"[pair] {eid}: bin_r={bin_r:.4f} tre_jac={tre_jac:.4f} (A={n_a:,}, B={n_b:,}) summit={sum_agree_bp:.1f}bp",
                flush=True,
            )

    print(
        f"\nCompleted external suite: paired={len(paired_rows)} rows, discovery={len(discovery_rows)} rows, pairs={len(pair_rows)} rows -> {args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
