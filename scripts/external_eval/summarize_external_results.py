#!/usr/bin/env python3
"""Merge per-job external suite TSVs and render a concise Markdown summary report."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read_tsvs(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                key = tuple(r.items())
                if key not in seen:
                    seen.add(key)
                    rows.append(r)
    return rows


def _write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def _fmt(v: str, empty: str = "—") -> str:
    if not v or v.lower() == "nan":
        return empty
    return v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out_dir", type=Path, default=Path("data/external_eval_results"))
    p.add_argument("--report", type=Path, default=Path("data/external_eval_results/external_eval_summary.md"))
    args = p.parse_args()

    out_dir = args.out_dir
    paired = _read_tsvs([
        out_dir / "external_eval_paired_paired.tsv",
        out_dir / "external_eval_paired_tail.tsv",
        out_dir / "external_eval_paired.tsv",
    ])
    disc = _read_tsvs([
        out_dir / "external_eval_discovery_chro.tsv",
        out_dir / "external_eval_discovery_tol.tsv",
        out_dir / "external_eval_discovery.tsv",
    ])
    pairs = _read_tsvs([
        out_dir / "external_eval_pairs_paired.tsv",
        out_dir / "external_eval_pairs_tail.tsv",
        out_dir / "external_eval_pairs_chro.tsv",
        out_dir / "external_eval_pairs.tsv",
    ])

    if paired:
        _write_tsv(out_dir / "external_eval_paired.tsv", paired)
    if disc:
        _write_tsv(out_dir / "external_eval_discovery.tsv", disc)
    if pairs:
        _write_tsv(out_dir / "external_eval_pairs.tsv", pairs)

    lines: list[str] = ["# TROGDORv2 External Benchmarking & Discovery Suite Summary\n"]

    if paired:
        lines.append("## 1. External Paired 5'-Cap Benchmarks (`paired_cap`)\n")
        lines.append(
            "| Eval ID | Organism | Biosample | Protocol -> Cap | Overlap | Head | W200 F1 (dREG) | W25 F1 (dREG) | AUPRC (dREG) | MedBp (dREG) | Str AUPRC | Str MedBp | Pred/True NFR |"
        )
        lines.append("|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in paired:
            def _vs(a, b):
                return f"{_fmt(a)} ({_fmt(b)})" if b and b.lower() != "nan" else _fmt(a)

            lines.append(
                f"| `{r['eval_id']}` | {r['organism']} | {r['biosample']} | {r['protocol']} → {r['target_assay']} | "
                f"{r['overlap_status']} | `{r['head']}` | "
                f"{_vs(r['w200_f1'], r.get('dreg_w200_f1', ''))} | "
                f"{_vs(r['w25_f1'], r.get('dreg_w25_f1', ''))} | "
                f"{_vs(r['bin_auprc'], r.get('dreg_auprc', ''))} | "
                f"{_vs(r['summit_med_bp'], r.get('dreg_summit_med_bp', ''))} | "
                f"{_fmt(r['str_auprc'])} | {_fmt(r['str_med_bp'])} | "
                f"{_fmt(r['pred_nfr_bp'])} / {_fmt(r['truth_nfr_bp'])} |"
            )
        lines.append("")

    if pairs:
        lines.append("## 2. Cross-Protocol, Cross-Lab & Perturbation Concordance (`protocol_pair`)\n")
        lines.append("| Pair ID | Comparison | TRE A | TRE B | 16bp Bin r | TRE Jaccard | +/- TSS Jac | Summit Δ (bp) | Paired% A/B | NFR A/B (bp) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in pairs:
            lines.append(
                f"| `{r['pair_id']}` | {r['comparison']} | {int(r['n_tre_a']):,} | {int(r['n_tre_b']):,} | "
                f"{_fmt(r['bin_r'])} | {_fmt(r['tre_jaccard'])} | {_fmt(r['tss_pl_jac'])}/{_fmt(r['tss_mn_jac'])} | "
                f"{_fmt(r['summit_agree_bp'])} | {r['pct_paired_a']}%/{r['pct_paired_b']}% | "
                f"{_fmt(r['nfr_a_bp'])}/{_fmt(r['nfr_b_bp'])} |"
            )
        lines.append("")

    if disc:
        for trk, title in [
            ("discovery_chro", "## 3. Solid-Tissue ChRO-seq & Unseen Species Discovery (`discovery_chro`)"),
            ("discovery_treeoflife", "## 4. Chivu et al. 2026 (`GSE223913`) 11-Species Tree-of-Life Discovery (`discovery_treeoflife`)"),
        ]:
            sub = [r for r in disc if r["track"] == trk and r.get("is_pref_head") == "1"]
            if not sub:
                sub = [r for r in disc if r["track"] == trk]
            if not sub:
                continue
            lines.append(f"{title}\n")
            lines.append(
                "| Eval ID | Taxonomy | Organism | Protocol | Pref Head | Span (Mb) | TREs (per Mb) | Paired% | Med NFR | Head r / Jac | GTF TSS R200 | GTF MedBp | Prom / Body / Dist |"
            )
            lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in sub:
                pbd = (
                    f"{r['pct_promoter']}% / {r['pct_genebody']}% / {r['pct_distal']}%"
                    if r.get("pct_promoter") and r["pct_promoter"] != "nan"
                    else "—"
                )
                lines.append(
                    f"| `{r['eval_id']}` | {r.get('taxonomy', '')} | {r['organism']} | {r['protocol']} | `{r['head']}` | "
                    f"{r['span_mb']} | {int(r['n_tre']):,} ({r['tre_per_mb']}) | {r['pct_paired']}% | "
                    f"{_fmt(r['med_nfr_bp'])} | {_fmt(r['head_bin_r'])} / {_fmt(r['head_tre_jac'])} | "
                    f"{_fmt(r['gtf_tss_r200'])} | {_fmt(r['gtf_tss_med_bp'])} | {pbd} |"
                )
            lines.append("")

    report_text = "\n".join(lines)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report_text)
    print(report_text)
    print(f"\nSaved merged summary -> {args.report}")


if __name__ == "__main__":
    main()
