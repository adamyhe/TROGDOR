#!/usr/bin/env python3
"""Download and inventory public GEO nascent-RNA bigWig tarballs for external evaluation.

Idempotent: skips archives already downloaded/extracted under ``--out_dir``
(default: ``data/external_geo``). Automatically pairs plus/minus strand bigWigs
and writes ``geo_inventory.tsv`` with chromosome counts, genome span, and O(1)
library-size estimates.
"""

from __future__ import annotations

import argparse
import csv
import re
import tarfile
import urllib.request
from pathlib import Path

from chiaroscuro.bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig
from chiaroscuro.pilot_dataset import bw_sum_data

DEFAULT_ARCHIVES: dict[str, list[str]] = {
    "GSE117832": [
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE117nnn/GSE117832/suppl/GSE117832_RAW.tar",
    ],
    "GSE223913": [
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223913/suppl/GSE223913_bigwig.tar.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223913/suppl/GSE223913_mESCs_NELF-B_bigwig.tar.gz",
        "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE223nnn/GSE223913/suppl/GSE223913_mESCs_NELF-E_bigwig.tar.gz",
    ],
}

_PLUS_PAT = re.compile(r"([._-])(plus|pl|pos|fwd|forward)([._-]|$)", re.IGNORECASE)
_MINUS_PAT = re.compile(r"([._-])(minus|mn|neg|rev|reverse)([._-]|$)", re.IGNORECASE)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path("data/external_geo"),
        help="Destination directory for downloaded & extracted GEO bigWigs (default: data/external_geo).",
    )
    p.add_argument(
        "--gse",
        nargs="+",
        default=list(DEFAULT_ARCHIVES.keys()),
        help="GEO series accessions to fetch (default: GSE117832 GSE223913).",
    )
    p.add_argument(
        "--extra_urls",
        nargs="*",
        default=[],
        help="Optional extra archive specs as GSE=https://... to download & index.",
    )
    p.add_argument(
        "--inventory_only",
        action="store_true",
        help="Skip downloads and only rebuild geo_inventory.tsv from already extracted bigWigs.",
    )
    return p.parse_args()


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [fetch]  {url} -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "TROGDOR-external-eval/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as fh:
        while True:
            buf = resp.read(1 << 20)
            if not buf:
                break
            fh.write(buf)
    tmp.replace(dest)
    print(f"  [saved]  {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)


def _extract_bigwigs(archive_path: Path, extract_dir: Path) -> int:
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / f".extracted_{archive_path.name}"
    if marker.exists():
        print(f"  [unpacked] {archive_path.name} -> {extract_dir}", flush=True)
        return 0
    n_bw = 0
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            name_low = member.name.lower()
            if not (name_low.endswith(".bw") or name_low.endswith(".bigwig")):
                continue
            # Flatten nested directory names safely while keeping subfolder hint if needed
            parts = [p for p in Path(member.name).parts if p not in (".", "..", "/")]
            rel = Path(*parts[-2:]) if len(parts) >= 2 else Path(parts[-1])
            target = extract_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        out.write(buf)
            n_bw += 1
    marker.write_text(f"extracted {n_bw} bigwigs from {archive_path.name}\n")
    print(f"  [extracted] {n_bw} bigWigs from {archive_path.name}", flush=True)
    return n_bw


def _strand_and_stem(path: Path) -> tuple[str | None, str]:
    name = path.name
    stem = re.sub(r"\.(bigwig|bw)$", "", name, flags=re.IGNORECASE)
    if _PLUS_PAT.search(stem):
        norm = _PLUS_PAT.sub(r"\1STRAND\3", stem)
        return "+", norm
    if _MINUS_PAT.search(stem):
        norm = _MINUS_PAT.sub(r"\1STRAND\3", stem)
        return "-", norm
    return None, stem


def build_inventory(out_dir: Path) -> Path:
    rows = []
    for gse_dir in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        gse = gse_dir.name
        grouped: dict[tuple[Path, str], dict[str, Path]] = {}
        for bw_p in sorted(gse_dir.rglob("*.bw")) + sorted(gse_dir.rglob("*.bigWig")) + sorted(gse_dir.rglob("*.bigwig")):
            strand, key = _strand_and_stem(bw_p)
            if strand is None:
                continue
            grouped.setdefault((bw_p.parent, key), {})[strand] = bw_p

        for (parent, key), pair in sorted(grouped.items()):
            if "+" not in pair or "-" not in pair:
                continue
            pl_p, mn_p = pair["+"], pair["-"]
            try:
                pl_bw = open_bigwig(str(pl_p))
                mn_bw = open_bigwig(str(mn_p))
                pl_c = bw_chrom_sizes(pl_bw)
                mn_c = bw_chrom_sizes(mn_bw)
                shared = {c: min(pl_c[c], mn_c[c]) for c in pl_c if c in mn_c}
                n_chroms = len(shared)
                span_bp = sum(shared.values())
                top_chroms = ",".join(sorted(shared.keys(), key=lambda c: -shared[c])[:5])
                lib_size = (bw_sum_data(pl_p) or 0.0) + (bw_sum_data(mn_p) or 0.0)
            except Exception as exc:
                print(f"  [warn] failed to inspect {pl_p.name}: {exc}", flush=True)
                continue

            sample_id = key.replace("STRAND", "").strip("._-")
            rows.append(
                {
                    "gse": gse,
                    "subdir": str(parent.relative_to(gse_dir)),
                    "sample_id": sample_id,
                    "n_chroms": n_chroms,
                    "genome_span_bp": span_bp,
                    "top_chroms": top_chroms,
                    "est_reads": f"{lib_size:.1f}",
                    "pl_bw": str(pl_p.resolve()),
                    "mn_bw": str(mn_p.resolve()),
                }
            )

    inv_path = out_dir / "geo_inventory.tsv"
    if rows:
        with inv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
            w.writeheader()
            w.writerows(rows)
    print(f"Wrote {len(rows)} paired GEO bigWig tracks -> {inv_path}", flush=True)
    return inv_path


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    archives: dict[str, list[str]] = {g: list(DEFAULT_ARCHIVES.get(g, [])) for g in args.gse}
    for spec in args.extra_urls:
        gse, url = spec.split("=", 1)
        archives.setdefault(gse, []).append(url)

    if not args.inventory_only:
        for gse, urls in archives.items():
            if not urls:
                print(f"[warn] No default URLs registered for {gse}; pass --extra_urls {gse}=<url>", flush=True)
                continue
            print(f"=== Fetching {gse} ({len(urls)} archive(s)) ===", flush=True)
            gse_dir = args.out_dir / gse
            tar_dir = gse_dir / "_archives"
            for url in urls:
                fname = url.split("/")[-1]
                arc = tar_dir / fname
                _download_file(url, arc)
                sub = gse_dir / re.sub(r"\.(tar\.gz|tgz|tar)$", "", fname)
                _extract_bigwigs(arc, sub)

    build_inventory(args.out_dir)


if __name__ == "__main__":
    main()
