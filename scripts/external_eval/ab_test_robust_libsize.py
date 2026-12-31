#!/usr/bin/env python3
"""GPU A/B test of raw vs spike-winsorized estimate_library_size() on real jackpot & clean libraries."""
from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_external_suite import (
    RunnerPool,
    compute_truth_summits_stranded,
    encode_truth_bins,
    load_bed_intervals_aliased,
    match_chrom_names,
    median_nearest_dist_bp,
    peak_prf,
    top_n_fixed_width,
)
from chiaroscuro.bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig, read_values
from chiaroscuro.metrics import binary_auprc
from chiaroscuro.predict_v2 import (
    call_summit_peaks_1d,
    estimate_library_size,
    load_trogdor_v2,
    score_chromosome_array_v2,
)

OAK = Path("/oak/stanford/groups/akundaje/ayhe")
POOL = OAK / "dbnascent-reprocess/results/pooled"
CSRNA = OAK / "csRNANet/data/csrna"
NASTI = OAK / "nasti-critters/data/procap"
GEO = Path("data/external_geo/GSE223913/GSE223913_mESCs_NELF-B_bigwig")

CASES = [
    ("HepG2_Xiao_BAD", POOL/"Xiao2019pervasive__hepg2_sictl.plus.point.bw", POOL/"Xiao2019pervasive__hepg2_sictl.minus.point.bw",
     CSRNA/"H.sapiens-HepG2-untreated_pl.bw", CSRNA/"H.sapiens-HepG2-untreated_mn.bw", CSRNA/"H.sapiens-HepG2-untreated_peaks.bed.gz", ["chr1", "chr2", "chr3"]),
    ("HepG2_Bouvy_CLN", POOL/"Bouvyliivrand2017analysis__hepg2_untreated.plus.point.bw", POOL/"Bouvyliivrand2017analysis__hepg2_untreated.minus.point.bw",
     CSRNA/"H.sapiens-HepG2-untreated_pl.bw", CSRNA/"H.sapiens-HepG2-untreated_mn.bw", CSRNA/"H.sapiens-HepG2-untreated_peaks.bed.gz", ["chr1", "chr2", "chr3"]),
    ("U2OS_GRO_rDNA", POOL/"Elkon2015myc__u2os_myc_uninduced_5h.plus.point.bw", POOL/"Elkon2015myc__u2os_myc_uninduced_5h.minus.point.bw",
     CSRNA/"H.sapiens-U2OS-GFP-control-siRNA_pl.bw", CSRNA/"H.sapiens-U2OS-GFP-control-siRNA_mn.bw", CSRNA/"H.sapiens-U2OS-GFP-control-siRNA_peaks.bed.gz", ["chr1", "chr2", "chr3"]),
    ("NELFB_WT_GEO", GEO/"NELF.B_0min_plus.bw", GEO/"NELF.B_0min_minus.bw",
     NASTI/"M.musculus-ESC_PROcap_pl.bw", NASTI/"M.musculus-ESC_PROcap_mn.bw", NASTI/"M.musculus-ESC_PROcap_peaks.bed.gz", ["chr1", "chr2", "chr3"]),
    ("NELFB_60m_GEO", GEO/"NELF.B_60min.dTAG_plus.bw", GEO/"NELF.B_60min.dTAG_minus.bw",
     NASTI/"M.musculus-ESC_PROcap_pl.bw", NASTI/"M.musculus-ESC_PROcap_mn.bw", NASTI/"M.musculus-ESC_PROcap_peaks.bed.gz", ["chr1", "chr2", "chr3"]),
    ("A375_PRO_CLN", POOL/"Santoriello2020rna__a375_dmso_24h.plus.point.bw", POOL/"Santoriello2020rna__a375_dmso_24h.minus.point.bw",
     CSRNA/"H.sapiens-A375_Illumina_pl.bw", CSRNA/"H.sapiens-A375_Illumina_mn.bw", CSRNA/"H.sapiens-A375_Illumina_peaks.bed.gz", ["chr1", "chr2", "chr3"]),
]

def main():
    model, _cfg, dev = load_trogdor_v2("models/TROGDORv2_unified.torch", device="cuda")
    pool = RunnerPool(model, dev, "auto", use_compile=True)
    runner, rkeys, zb, pad_tail = pool.get("mammal", 262144, 196608)
    stride = model.output_stride
    eval_bin_bp = 16
    pool_k = eval_bin_bp // stride

    print(f"{'Case':16s} | {'Mode':6s} | {'Lib(M)':>7s} | {'n_tre':>6s} | {'DefF1':>6s} | {'Sens':>6s} | {'PPV':>6s} | {'W200F1':>6s} | {'AUPRC':>6s} | {'MedBp':>5s}", flush=True)
    print("-" * 102, flush=True)
    for tag, in_pl, in_mn, tg_pl, tg_mn, tg_bed, chroms in CASES:
        ipl, imn = open_bigwig(str(in_pl)), open_bigwig(str(in_mn))
        tpl, tmn = open_bigwig(str(tg_pl)), open_bigwig(str(tg_mn))
        shared = {c: min(bw_chrom_sizes(ipl)[c], bw_chrom_sizes(imn)[c]) for c in chroms}
        cmap = match_chrom_names(shared, bw_chrom_sizes(tpl), min_len=4096)
        eval_c = [c for c in chroms if c in cmap]
        clens = {c: cmap[c][1] for c in eval_c}
        truth = load_bed_intervals_aliased(tg_bed, {cmap[c][0]: c for c in eval_c})
        n_truth = sum(len(truth.get(c, (np.zeros(0),))[0]) for c in eval_c)
        u_sums, *_ = compute_truth_summits_stranded(truth, tpl, tmn, cmap, bin_bp=eval_bin_bp)
        y_u = torch.from_numpy(np.concatenate([encode_truth_bins(*truth.get(c, (np.zeros(0, np.int64), np.zeros(0, np.int64))), clens[c], eval_bin_bp) for c in eval_c])).long()

        # Pre-load raw chromosome arrays once so both modes use identical arrays
        x_by_c = {}
        for c in eval_c:
            pl = np.abs(np.nan_to_num(read_values(ipl, c, 0, clens[c])))
            mn = np.abs(np.nan_to_num(read_values(imn, c, 0, clens[c])))
            x_by_c[c] = np.stack([pl, mn], axis=0)

        for mode, rob in (("raw", False), ("robust", True)):
            lib = estimate_library_size(in_pl, in_mn, robust=rob)
            cand, def_iv, bin16 = {}, {}, {}
            for c in eval_c:
                pred = score_chromosome_array_v2(
                    model, x_by_c[c], c, library_size=lib, chunk_size=262144, crop_size=196608,
                    batch_size=8, device=dev, dtype="auto", input_mode="basic", clade_head="mammal",
                    return_stranded=False, return_profile=False, skip_empty=True,
                    runner=runner, runner_keys=rkeys, zero_baselines=zb, pad_tail_batch=pad_tail,
                )
                bp = pred.binary_probs
                nb = clens[c] // eval_bin_bp
                bin16[c] = bp[: nb * pool_k].reshape(nb, pool_k).max(axis=1)
                cs, ce, csc, csum = call_summit_peaks_1d(bp, stride, min_score=0.02, smooth_bp=32, min_dist_bp=160, boundary_frac=0.5, valley_merge_frac=1.0, summit_track=pred.summit_probs)
                cand[c] = (cs, ce, csc, csum)
                keep = csc >= 0.5
                def_iv[c] = (cs[keep], ce[keep])
            sens, ppv, def_f1, n_tre = peak_prf(def_iv, truth, eval_c)
            _, _, w200_f1, _ = peak_prf(top_n_fixed_width(cand, clens, n_truth, 200), truth, eval_c)
            auprc = float(binary_auprc(torch.from_numpy(np.concatenate([bin16[c] for c in eval_c])), y_u).item())
            all_c = sorted([(float(sc), c, int(ct)) for c, (_, _, scs, cts) in cand.items() for sc, ct in zip(scs, cts)], key=lambda x: -x[0])
            top_l = {}
            for _, c, ct in all_c[:n_truth]:
                top_l.setdefault(c, []).append(ct)
            med_bp, _, _ = median_nearest_dist_bp({c: np.asarray(v, np.int64) for c, v in top_l.items()}, u_sums, eval_c)
            print(f"{tag:16s} | {mode:6s} | {lib/1e6:7.2f} | {n_tre:6d} | {def_f1:6.4f} | {sens:6.4f} | {ppv:6.4f} | {w200_f1:6.4f} | {auprc:6.4f} | {med_bp:5.1f}", flush=True)

if __name__ == "__main__":
    main()
