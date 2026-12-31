#!/usr/bin/env python3
"""Audit coordinate compatibility, strand orientation, peak observability, and
signal concordance across all pairs in data/dbnascent_cap_manifest.tsv.

Works with either `pybigtools` or `figwig` and requires no numpy/scipy.

Example
-------
    /oak/stanford/groups/akundaje/ayhe/procap-atlas/.venv/bin/python \
        scripts/data/check_manifest_concordance.py \
        -i data/dbnascent_cap_manifest.tsv \
        -o data/dbnascent_cap_concordance.tsv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
from collections import defaultdict
from pathlib import Path


def open_bw(path: str):
    try:
        import pybigtools

        return ("pybigtools", pybigtools.open(path))
    except ImportError:
        import figwig

        return ("figwig", figwig.open(path))


def bw_chroms(handle) -> dict[str, int]:
    backend, bw = handle
    if backend == "pybigtools":
        return dict(bw.chroms())
    return dict(bw.chroms)


def bw_records(handle, chrom: str, start: int, end: int):
    backend, bw = handle
    if backend == "pybigtools":
        return bw.records(chrom, start, end)
    # figwig fallback: iterate runs/intervals
    return bw.intervals(chrom, start, end)


def load_peaks_by_chrom(bed_path: str, shared_chroms: dict[str, int], max_peaks: int = 400):
    """Load peak centers from up to 3 largest-peak-count chroms, subsampled to max_peaks."""
    opener = gzip.open if bed_path.endswith(".gz") else open
    by_chrom_all: dict[str, list[int]] = defaultdict(list)
    total = 0
    with opener(bed_path, "rt") as f:
        for line in f:
            if not line or line.startswith(("#", "track", "browser")):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            chrom = parts[0]
            if chrom not in shared_chroms:
                continue
            s, e = int(parts[1]), int(parts[2])
            by_chrom_all[chrom].append((s + e) // 2)
            total += 1

    if not by_chrom_all:
        return {}, 0

    top_chroms = sorted(by_chrom_all.keys(), key=lambda c: -len(by_chrom_all[c]))[:3]
    pool = [(c, mid) for c in top_chroms for mid in sorted(by_chrom_all[c])]
    if len(pool) > max_peaks:
        step = len(pool) / max_peaks
        pool = [pool[int(i * step)] for i in range(max_peaks)]

    by_chrom: dict[str, list[int]] = defaultdict(list)
    for chrom, mid in pool:
        by_chrom[chrom].append(mid)
    return by_chrom, total


def sum_windows_on_chrom(handle, chrom: str, chrom_len: int, centers: list[int], half_win: int):
    """Compute abs_sum per window via indexed range queries (low RAM, fast)."""
    abs_sums = []
    n_pos = 0
    n_neg = 0
    for center in centers:
        ws = max(0, center - half_win)
        we = min(chrom_len, center + half_win)
        tot = 0.0
        for s, e, v in bw_records(handle, chrom, ws, we):
            if v == 0.0 or math.isnan(v):
                continue
            if v > 0:
                n_pos += 1
            else:
                n_neg += 1
            ov = min(e, we) - max(s, ws)
            if ov > 0:
                tot += abs(v) * ov
        abs_sums.append(tot)
    return abs_sums, n_pos, n_neg


def pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")
    mx = sum(xs) / n
    my = sum(ys) / n
    num = 0.0
    dx2 = 0.0
    dy2 = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
    den = math.sqrt(dx2 * dy2)
    return num / den if den > 0 else float("nan")


def rank_list(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    n = len(xs)
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 3:
        return float("nan")
    return pearson(rank_list(xs), rank_list(ys))


def score_target_cache(target_pl: str, target_mn: str, peaks_bed: str, half_win: int, max_peaks: int):
    """Precompute target peak sums & chrom map once per unique target dataset."""
    tpl = open_bw(target_pl)
    tmn = open_bw(target_mn)
    t_chroms = bw_chroms(tpl)
    t_mn_chroms = bw_chroms(tmn)
    shared = {c: l for c, l in t_chroms.items() if c in t_mn_chroms}

    by_chrom, total_peaks = load_peaks_by_chrom(peaks_bed, shared, max_peaks=max_peaks)

    # Pick up to 3 chromosomes (preferring moderate-sized ones with plenty of peaks)
    chrom_order = sorted(by_chrom.keys(), key=lambda c: -len(by_chrom[c]))[:3]
    sel_by_chrom = {c: by_chrom[c] for c in chrom_order}

    tgt_pl_vals: dict[str, list[float]] = {}
    tgt_mn_vals: dict[str, list[float]] = {}
    mn_pos = mn_neg = 0
    for c, centers in sel_by_chrom.items():
        clen = shared[c]
        pl_s, _, _ = sum_windows_on_chrom(tpl, c, clen, centers, half_win)
        mn_s, p_cnt, n_cnt = sum_windows_on_chrom(tmn, c, clen, centers, half_win)
        tgt_pl_vals[c] = pl_s
        tgt_mn_vals[c] = mn_s
        mn_pos += p_cnt
        mn_neg += n_cnt

    mn_sign = "neg" if mn_neg > mn_pos else ("pos" if mn_pos > 0 else "empty")
    return {
        "chroms": shared,
        "total_peaks": total_peaks,
        "sel_by_chrom": sel_by_chrom,
        "tgt_pl": tgt_pl_vals,
        "tgt_mn": tgt_mn_vals,
        "tgt_mn_sign": mn_sign,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-i", "--manifest", type=Path, default=Path("data/dbnascent_cap_manifest.tsv"))
    p.add_argument("-o", "--output", type=Path, default=Path("data/dbnascent_cap_concordance.tsv"))
    p.add_argument("--half-win", type=int, default=250, help="Half-window around peak center in bp (default: 250).")
    p.add_argument("--max-peaks", type=int, default=400, help="Max peaks sampled per target (default: 400).")
    args = p.parse_args()

    rows = list(csv.DictReader(args.manifest.open(), delimiter="\t"))
    tgt_cache: dict[tuple[str, str, str], dict] = {}
    out_rows = []

    for idx, r in enumerate(rows, 1):
        tkey = (r["target_pl_bw"], r["target_mn_bw"], r["target_peaks_bed"])
        if tkey not in tgt_cache:
            tgt_cache[tkey] = score_target_cache(*tkey, half_win=args.half_win, max_peaks=args.max_peaks)
        tc = tgt_cache[tkey]

        ipl = open_bw(r["input_pl_bw"])
        imn = open_bw(r["input_mn_bw"])
        in_chroms = bw_chroms(ipl)
        tgt_chroms = tc["chroms"]

        shared_chroms = set(in_chroms) & set(tgt_chroms)
        len_mismatches = sum(1 for c in shared_chroms if in_chroms[c] != tgt_chroms[c])

        # Check selected target chromosomes present in input
        eval_chroms = [c for c in tc["sel_by_chrom"] if c in in_chroms]

        in_tot_log = []
        tg_tot_log = []
        in_asym = []
        tg_asym = []
        bg_tot = []
        pk_tot = []
        n_ge1 = 0
        n_ge5 = 0
        imn_pos = imn_neg = 0

        for c in eval_chroms:
            centers = tc["sel_by_chrom"][c]
            clen = min(in_chroms[c], tgt_chroms[c])
            bg_centers = [min(clen - args.half_win - 1, pos + 5000) for pos in centers]

            ipl_s, _, _ = sum_windows_on_chrom(ipl, c, clen, centers, args.half_win)
            imn_s, p_cnt, n_cnt = sum_windows_on_chrom(imn, c, clen, centers, args.half_win)
            imn_pos += p_cnt
            imn_neg += n_cnt

            bpl_s, _, _ = sum_windows_on_chrom(ipl, c, clen, bg_centers, args.half_win)
            bmn_s, _, _ = sum_windows_on_chrom(imn, c, clen, bg_centers, args.half_win)

            tpl_s = tc["tgt_pl"][c]
            tmn_s = tc["tgt_mn"][c]

            for ip, im, tp, tm, bp, bm in zip(ipl_s, imn_s, tpl_s, tmn_s, bpl_s, bmn_s):
                itot = ip + im
                ttot = tp + tm
                if itot >= 1.0:
                    n_ge1 += 1
                if itot >= 5.0:
                    n_ge5 += 1
                pk_tot.append(itot)
                bg_tot.append(bp + bm)
                in_tot_log.append(math.log1p(itot))
                tg_tot_log.append(math.log1p(ttot))
                # Strand asymmetry (only where both have some signal)
                if itot >= 2.0 and ttot >= 2.0:
                    in_asym.append(math.log((ip + 1.0) / (im + 1.0)))
                    tg_asym.append(math.log((tp + 1.0) / (tm + 1.0)))

        n_eval = len(pk_tot)
        frac_ge1 = n_ge1 / n_eval if n_eval else 0.0
        frac_ge5 = n_ge5 / n_eval if n_eval else 0.0
        mean_pk = sum(pk_tot) / n_eval if n_eval else 0.0
        mean_bg = sum(bg_tot) / n_eval if n_eval else 0.0
        enrich = mean_pk / mean_bg if mean_bg > 0 else float("nan")
        r_log = pearson(in_tot_log, tg_tot_log)
        rho = spearman(in_tot_log, tg_tot_log)
        strand_r = pearson(in_asym, tg_asym)
        in_mn_sign = "neg" if imn_neg > imn_pos else ("pos" if imn_pos > 0 else "empty")

        # Flag potential issues
        flags = []
        if not shared_chroms:
            flags.append("NO_SHARED_CHROMS")
        elif len_mismatches > 0:
            flags.append(f"LEN_MISMATCH({len_mismatches})")
        if n_eval == 0:
            flags.append("NO_EVAL_PEAKS")
        else:
            if not math.isnan(strand_r) and strand_r < 0.0:
                flags.append("STRAND_INVERTED")
            if frac_ge1 < 0.50:
                flags.append("LOW_PEAK_OBS")
            if not math.isnan(r_log) and r_log < 0.35:
                flags.append("LOW_CORR")
            if not math.isnan(enrich) and enrich < 1.5:
                flags.append("LOW_ENRICH")

        out_rows.append(
            {
                "clade": r["clade"],
                "organism": r["organism"],
                "biosample": r["biosample"],
                "suggested_split": r["suggested_split"],
                "protocol": r["protocol"],
                "usable_reads": r["usable_reads"],
                "condition_id": r["condition_id"],
                "primary_target_id": r["primary_target_id"],
                "shared_chroms": len(shared_chroms),
                "in_chroms": len(in_chroms),
                "tgt_chroms": len(tgt_chroms),
                "len_mismatches": len_mismatches,
                "n_eval_peaks": n_eval,
                "frac_ge1": f"{frac_ge1:.3f}",
                "frac_ge5": f"{frac_ge5:.3f}",
                "peak_vs_bg": f"{enrich:.2f}" if not math.isnan(enrich) else "nan",
                "pearson_log1p": f"{r_log:.3f}" if not math.isnan(r_log) else "nan",
                "spearman_rho": f"{rho:.3f}" if not math.isnan(rho) else "nan",
                "strand_r": f"{strand_r:.3f}" if not math.isnan(strand_r) else "nan",
                "in_mn_sign": in_mn_sign,
                "tgt_mn_sign": tc["tgt_mn_sign"],
                "flags": ",".join(flags) if flags else "OK",
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(out_rows)

    print(f"Audited {len(out_rows)} pairs -> {args.output}\n")

    # Summary by (organism, biosample)
    by_bio = defaultdict(list)
    for r in out_rows:
        by_bio[(r["clade"], r["organism"], r["biosample"], r["suggested_split"])].append(r)

    hdr = (
        f"{'Organism':16s} {'Biosample':15s} {'Split':16s} {'N':>3s} {'OK':>3s} "
        f"{'ShChr':>5s} {'Obs>=1':>6s} {'Obs>=5':>6s} {'Pk/Bg':>6s} {'r_log':>6s} {'rho':>6s} {'Str_r':>6s} {'Flags'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for (clade, org, bio, sp), lst in sorted(by_bio.items()):
        ok_n = sum(1 for x in lst if x["flags"] == "OK")
        sh = min(x["shared_chroms"] for x in lst)
        def med(col):
            vals = sorted(float(x[col]) for x in lst if x[col] != "nan")
            return vals[len(vals) // 2] if vals else float("nan")
        flgs = sorted({fl for x in lst if x["flags"] != "OK" for fl in x["flags"].split(",")})
        print(
            f"{org:16s} {bio:15s} {sp:16s} {len(lst):3d} {ok_n:3d} "
            f"{sh:5d} {med('frac_ge1'):6.2f} {med('frac_ge5'):6.2f} {med('peak_vs_bg'):6.2f} "
            f"{med('pearson_log1p'):6.3f} {med('spearman_rho'):6.3f} {med('strand_r'):6.3f} {','.join(flgs) or 'OK'}"
        )

    flagged = [r for r in out_rows if r["flags"] != "OK"]
    print(f"\nFlagged rows: {len(flagged)} / {len(out_rows)}")
    for r in flagged[:40]:
        print(
            f"  [{r['flags']}] {r['organism']} | {r['biosample']} | {r['protocol']} | "
            f"{int(r['usable_reads'])/1e6:.1f}M | {r['condition_id']} vs {r['primary_target_id']} | "
            f"sh={r['shared_chroms']}/{r['in_chroms']}/{r['tgt_chroms']} obs1={r['frac_ge1']} r={r['pearson_log1p']} str={r['strand_r']}"
        )


if __name__ == "__main__":
    main()
