#!/usr/bin/env python3
"""Score val conditions once on GPU and sweep TROGDORv2 peak-calling parameters.

Tests:
  1. NMS separation (`min_dist_bp`) to de-confound sub-peak over-splitting inside
     wide 5'-cap truth regions.
  2. Default probability threshold (`default_threshold`) for calibrated F1.
  3. Summit localization source (`binary` vs predicted 5'-cap `profile` head).
  4. TROGDOR's `call_profile_peaks` (valley-splitting caller) for comparison.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

# Import helpers directly from benchmark_v2_vs_pydreg.py in the same directory
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_v2_vs_pydreg import (  # noqa: E402
    DEFAULT_DREG_DIR,
    call_summit_peaks_1d,
    compute_truth_summits,
    load_bed_intervals,
    load_dreg_peaks,
    load_v2_checkpoint,
    median_summit_error_bp,
    peak_prf,
    score_chromosome_v2,
    top_n_fixed_width,
)
from chiaroscuro.bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig  # noqa: E402
from chiaroscuro.peaks import call_profile_peaks  # noqa: E402
from chiaroscuro.pilot_dataset import bw_sum_data  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/dbnascent_cap_manifest.tsv"))
    p.add_argument("--dreg_dir", type=Path, default=DEFAULT_DREG_DIR)
    p.add_argument("--splits", nargs="+", default=["val"])
    p.add_argument("--clades", nargs="+", default=["mammal"])
    p.add_argument("--chroms", nargs="*", default=["chr8", "chr9"])
    p.add_argument("--checkpoints", nargs="+", required=True, help="name=path/to/best.torch")
    p.add_argument("--min_dists", nargs="+", type=int, default=[160, 250, 350, 450, 600, 800])
    p.add_argument("--valley_merge_fracs", nargs="+", type=float, default=[0.75])
    p.add_argument("--thresholds", nargs="+", type=float, default=[0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50])
    p.add_argument("--smooth_bp", type=int, default=32)
    p.add_argument("--boundary_frac", type=float, default=0.5)
    p.add_argument("--max_half_width_bp", type=int, default=300)
    p.add_argument("--skip_trogdor_profile", action="store_true", help="Skip slow legacy call_profile_peaks sweep.")
    p.add_argument("--chunk_size", type=int, default=65536)
    p.add_argument("--crop_size", type=int, default=32768)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("-o", "--output", type=Path, default=Path("data/val_peak_calling_sweep.tsv"))
    return p.parse_args()


def _eval_cand_peaks(
    cand_peaks: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    truth_by_c: dict[str, tuple[np.ndarray, np.ndarray]],
    truth_summits_by_c: dict[str, np.ndarray],
    chrom_lens: dict[str, int],
    eval_chroms: list[str],
    n_dreg: int,
    thresholds: list[float],
) -> tuple[dict[str, float], dict[float, dict[str, float]]]:
    """Evaluate matched-count W200/W25/summit metrics plus default-threshold grid."""
    w200_iv = top_n_fixed_width(cand_peaks, chrom_lens, n_dreg, half_width=200)
    w25_iv = top_n_fixed_width(cand_peaks, chrom_lens, n_dreg, half_width=25)
    w200_s, w200_p, w200_f1, _ = peak_prf(w200_iv, truth_by_c, eval_chroms)
    w25_s, w25_p, w25_f1, _ = peak_prf(w25_iv, truth_by_c, eval_chroms)

    all_cands = [
        (float(sc), c, int(ctr))
        for c, (_s, _e, scs, ctrs) in cand_peaks.items()
        for sc, ctr in zip(scs, ctrs)
    ]
    all_cands.sort(key=lambda x: -x[0])
    by_c_ctrs: dict[str, list[int]] = defaultdict(list)
    for _sc, c, ctr in all_cands[:n_dreg]:
        by_c_ctrs[c].append(ctr)
    top_n_centers = {c: np.asarray(lst, dtype=np.int64) for c, lst in by_c_ctrs.items()}
    summit_err = median_summit_error_bp(top_n_centers, truth_summits_by_c, eval_chroms)

    base = {
        "w200_sens": w200_s,
        "w200_ppv": w200_p,
        "w200_f1": w200_f1,
        "w25_sens": w25_s,
        "w25_ppv": w25_p,
        "w25_f1": w25_f1,
        "summit_med_bp": summit_err,
    }

    by_thr: dict[float, dict[str, float]] = {}
    for thr in thresholds:
        def_iv = {}
        widths = []
        for c in eval_chroms:
            cs, ce, csc, _ = cand_peaks[c]
            keep = csc >= thr
            def_iv[c] = (cs[keep], ce[keep])
            if np.any(keep):
                widths.append(ce[keep] - cs[keep])
        ds, dp, df1, nd = peak_prf(def_iv, truth_by_c, eval_chroms)
        mw = float(np.median(np.concatenate(widths))) if widths else float("nan")
        by_thr[thr] = {
            "n_calls": float(nd),
            "med_width": mw,
            "def_sens": ds,
            "def_ppv": dp,
            "def_f1": df1,
        }
    return base, by_thr


def _call_trogdor_profile_peaks(
    track: np.ndarray,
    stride: int,
    min_score: float,
    seed_score: float = 0.05,
    boundary_fraction: float = 0.5,
    max_gap: int = 160,
    max_merge_distance: int | None = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run TROGDOR's `call_profile_peaks` on a dense 1D score array."""
    n = len(track)
    starts = np.arange(n, dtype=np.int64) * stride
    ends = starts + stride
    peaks = call_profile_peaks(
        (starts, ends, track.astype(np.float64)),
        min_score=min_score,
        seed_score=min(seed_score, min_score),
        max_gap=max_gap,
        min_width=0,
        smooth_bins=max(1, 32 // stride),
        valley_fraction=0.75,
        boundary_fraction=boundary_fraction,
        max_merge_distance=max_merge_distance,
    )
    if not peaks:
        e_i = np.zeros(0, dtype=np.int64)
        return e_i, e_i, np.zeros(0, dtype=np.float32), e_i
    ps = np.asarray([p["start"] for p in peaks], dtype=np.int64)
    pe = np.asarray([p["end"] for p in peaks], dtype=np.int64)
    psc = np.asarray([p["score"] for p in peaks], dtype=np.float32)
    psum = np.asarray([(p["summit_start"] + p["summit_end"]) // 2 for p in peaks], dtype=np.int64)
    return ps, pe, psc, psum


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    use_bf16 = (not args.no_bf16) and (device.type == "cuda") and torch.cuda.is_bf16_supported()

    split_set = set(args.splits)
    clade_set = set(args.clades)
    manifest_rows = [
        r
        for r in csv.DictReader(args.manifest.open(), delimiter="\t")
        if r["suggested_split"] in split_set and r["clade"] in clade_set
    ]

    models = {}
    for spec in args.checkpoints:
        name, path_s = spec.split("=", 1) if "=" in spec else (Path(spec).parent.name, spec)
        models[name] = load_v2_checkpoint(Path(path_s), device)

    # Accumulate per-config metric lists across conditions
    accum: dict[tuple, list[dict[str, float]]] = defaultdict(list)
    truth_cache: dict[tuple, tuple] = {}

    for r in manifest_rows:
        cid = r["condition_id"]
        stem = cid.replace("::", "__")
        dreg_full = args.dreg_dir / f"{stem}.dREG.peak.full.bed.gz"
        if not dreg_full.exists():
            continue

        ipl = open_bigwig(r["input_pl_bw"])
        imn = open_bigwig(r["input_mn_bw"])
        tpl = open_bigwig(r["target_pl_bw"])
        tmn = open_bigwig(r["target_mn_bw"])

        in_c = bw_chrom_sizes(ipl)
        tg_c = bw_chrom_sizes(tpl)
        shared = {c: min(in_c[c], tg_c[c]) for c in in_c if c in tg_c}
        eval_chroms = [c for c in args.chroms if c in shared] if args.chroms else sorted(shared.keys(), key=lambda c: -shared[c])
        if not eval_chroms:
            continue
        chrom_set = set(eval_chroms)
        chrom_lens = {c: shared[c] for c in eval_chroms}

        tkey = (r["target_peaks_bed"], r["target_pl_bw"], r["target_mn_bw"], tuple(eval_chroms))
        if tkey not in truth_cache:
            t_by_c = load_bed_intervals(Path(r["target_peaks_bed"]), chrom_set)
            t_sums = compute_truth_summits(t_by_c, tpl, tmn, chrom_lens)
            truth_cache[tkey] = (t_by_c, t_sums)
        truth_by_c, truth_summits_by_c = truth_cache[tkey]

        # pydreg baseline on identical chroms
        dreg_peaks = load_dreg_peaks(dreg_full, chrom_set)
        dreg_iv = {c: (v[0], v[1]) for c, v in dreg_peaks.items()}
        ds, dp, df1, n_dreg = peak_prf(dreg_iv, truth_by_c, eval_chroms)
        dw = [v[1] - v[0] for v in dreg_peaks.values() if len(v[0])]
        dmw = float(np.median(np.concatenate(dw))) if dw else float("nan")
        w200_s, w200_p, w200_f1, _ = peak_prf(top_n_fixed_width(dreg_peaks, chrom_lens, n_dreg, 200), truth_by_c, eval_chroms)
        w25_s, w25_p, w25_f1, _ = peak_prf(top_n_fixed_width(dreg_peaks, chrom_lens, n_dreg, 25), truth_by_c, eval_chroms)
        derr = median_summit_error_bp({c: v[3] for c, v in dreg_peaks.items()}, truth_summits_by_c, eval_chroms)
        accum[("pydreg", "dreg", 0, "dreg", 0.0)].append(
            {
                "n_calls": float(n_dreg),
                "med_width": dmw,
                "def_sens": ds,
                "def_ppv": dp,
                "def_f1": df1,
                "w200_sens": w200_s,
                "w200_ppv": w200_p,
                "w200_f1": w200_f1,
                "w25_sens": w25_s,
                "w25_ppv": w25_p,
                "w25_f1": w25_f1,
                "summit_med_bp": derr,
            }
        )

        lib_size = float(r.get("usable_reads") or 0.0)
        if lib_size <= 0:
            lib_size = max((bw_sum_data(r["input_pl_bw"]) or 0.0) + (bw_sum_data(r["input_mn_bw"]) or 0.0), 1.0)

        print(f"Scoring {cid} on {eval_chroms} (n_dreg={n_dreg})...", flush=True)
        for mname, (model, _cfg) in models.items():
            stride = model.output_stride
            scored: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
            for c in eval_chroms:
                b_probs, p_counts = score_chromosome_v2(
                    model,
                    ipl,
                    imn,
                    c,
                    chrom_lens[c],
                    library_size=lib_size,
                    chunk_size=args.chunk_size,
                    crop_size=args.crop_size,
                    batch_size=args.batch_size,
                    device=device,
                    use_bf16=use_bf16,
                )
                track = b_probs if b_probs is not None else (p_counts[0] + p_counts[1])
                prof_sum = (p_counts[0] + p_counts[1]) if p_counts is not None else None
                scored[c] = (track, prof_sum)

            summit_sources = ["binary", "profile"] if model.predict_profile else ["binary"]

            # 1) Sweep NMS min_dist_bp x valley_merge_frac x summit_source x default_threshold
            for ssrc in summit_sources:
                for vm in args.valley_merge_fracs:
                    for md in args.min_dists:
                        cand_peaks = {}
                        for c in eval_chroms:
                            tr, psum = scored[c]
                            cand_peaks[c] = call_summit_peaks_1d(
                                tr,
                                stride,
                                min_score=0.02,
                                smooth_bp=args.smooth_bp,
                                min_dist_bp=md,
                                boundary_frac=args.boundary_frac,
                                max_half_width_bp=args.max_half_width_bp,
                                valley_merge_frac=vm,
                                summit_track=psum if ssrc == "profile" else None,
                            )
                        base, by_thr = _eval_cand_peaks(
                            cand_peaks, truth_by_c, truth_summits_by_c, chrom_lens, eval_chroms, n_dreg, args.thresholds
                        )
                        cname = f"nms_vm{vm:.2f}"
                        for thr, dmet in by_thr.items():
                            accum[(mname, cname, md, ssrc, thr)].append({**base, **dmet})

            # 2) Optionally test TROGDOR's valley-splitting `call_profile_peaks`
            if not args.skip_trogdor_profile:
                for bfrac in (0.5, 0.95):
                    cand_prof = {
                        c: _call_trogdor_profile_peaks(
                            scored[c][0],
                            stride,
                            min_score=0.02,
                            seed_score=0.02,
                            boundary_fraction=bfrac,
                            max_gap=160,
                            max_merge_distance=400,
                        )
                        for c in eval_chroms
                    }
                    base, by_thr = _eval_cand_peaks(
                        cand_prof,
                        truth_by_c,
                        truth_summits_by_c,
                        chrom_lens,
                        eval_chroms,
                        n_dreg,
                        [0.20, 0.30, 0.40, 0.50],
                    )
                    for thr, dmet in by_thr.items():
                        accum[(mname, f"profile_bf{bfrac}", 400, "binary", thr)].append({**base, **dmet})

    # Aggregate mean across val conditions
    def _mean(lst: list[dict[str, float]], key: str) -> float:
        vals = [x[key] for x in lst if not math.isnan(x[key])]
        return float(np.mean(vals)) if vals else float("nan")

    out_rows = []
    for (mname, caller, md, ssrc, thr), lst in sorted(accum.items()):
        out_rows.append(
            {
                "model": mname,
                "caller": caller,
                "min_dist_bp": md,
                "summit_source": ssrc,
                "threshold": thr,
                "n_conds": len(lst),
                "n_calls": round(_mean(lst, "n_calls"), 1),
                "med_width": round(_mean(lst, "med_width"), 1),
                "def_sens": f"{_mean(lst, 'def_sens'):.4f}",
                "def_ppv": f"{_mean(lst, 'def_ppv'):.4f}",
                "def_f1": f"{_mean(lst, 'def_f1'):.4f}",
                "w200_sens": f"{_mean(lst, 'w200_sens'):.4f}",
                "w200_ppv": f"{_mean(lst, 'w200_ppv'):.4f}",
                "w200_f1": f"{_mean(lst, 'w200_f1'):.4f}",
                "w25_sens": f"{_mean(lst, 'w25_sens'):.4f}",
                "w25_ppv": f"{_mean(lst, 'w25_ppv'):.4f}",
                "w25_f1": f"{_mean(lst, 'w25_f1'):.4f}",
                "summit_med_bp": f"{_mean(lst, 'summit_med_bp'):.1f}",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nWrote {len(out_rows)} sweep rows to {args.output}\n")

    # Print concise top table per model
    hdr = (
        f"{'Model':14s} {'Caller':14s} {'Dist':>4s} {'SumSrc':7s} {'Thr':>4s} "
        f"{'N':>6s} {'Width':>5s} {'DefF1':>6s} {'W200_S':>6s} {'W200_P':>6s} {'W200F1':>6s} {'W25_F1':>6s} {'MedBp':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    # Print pydreg first, then best threshold per (model, caller, min_dist, ssrc)
    grouped = defaultdict(list)
    for row in out_rows:
        grouped[(row["model"], row["caller"], row["min_dist_bp"], row["summit_source"])].append(row)
    for key in sorted(grouped.keys()):
        best = max(grouped[key], key=lambda x: float(x["def_f1"]))
        print(
            f"{best['model'][:14]:14s} {best['caller'][:14]:14s} {best['min_dist_bp']:4d} "
            f"{best['summit_source'][:7]:7s} {best['threshold']:4.2f} {best['n_calls']:6.0f} "
            f"{best['med_width']:5.0f} {best['def_f1']:>6s} {best['w200_sens']:>6s} "
            f"{best['w200_ppv']:>6s} {best['w200_f1']:>6s} {best['w25_f1']:>6s} {best['summit_med_bp']:>5s}"
        )


if __name__ == "__main__":
    main()
