# Handoff for `dbnascent-reprocess`: Non-Mispriming Single-Base Jackpots & rDNA Pileups in GRO-seq

**Context:** While benchmarking `TROGDORv2` on unseen human GRO-seq libraries from `/oak/stanford/groups/akundaje/ayhe/dbnascent-reprocess/results/pooled/`, we observed severe `p >= 0.5` undercalling on `Xiao2019pervasive__hepg2_sictl` and moderate undercalling on `Elkon2015myc__u2os_myc_uninduced_5h` — whereas other GRO-seq studies (`Bouvyliivrand2017analysis__nha_untreated`, `Linnakuosmanen2020nrf2__cd14_ctrl_6h`, `Bouvyliivrand2017analysis__hepg2_untreated`, and `kackle`-corrected `Meng2014convergent__mouse_gc_b`) behaved normally.

A genome-wide 1 kb hotspot scan and `chr21` TSS metaprofile audit identified **two distinct pathologies that passed `kackle` as `clean`**.

---

## 1. High-Priority Finding: `Xiao2019pervasive` (HepG2 GRO-seq) — Extreme Single-Base Jackpots

- **Runs / pooled track:** `Xiao2019pervasive__hepg2_sictl` (pooled from `SRR7868785`, `SRR7868786`, `SRR7868799`, `SRR7868800`, `SRR7868817`, `SRR7868818`; note `results/campaign_qc.tsv` shows the same anomalous `up_ratio = 20–65` pattern across nearly the whole `Xiao2019pervasive` study `SRR7868785–SRR7868800`).
- **Status in `campaign_mispriming.tsv`:** Marked `clean` (`no` adapter mispriming).
- **Status in `campaign_qc.tsv`:** Anomalous `up_ratio = 20.4–64.5` (normal GRO-seq is `1.2–3.0`), `score = 282–927`, `trust = medium` (`method = tss`) on batches 1–2.
- **Severity:** **15.2% of all 39.56M genome-wide reads sit in just 15 1-kb windows, and 31.0% sit in the top 100 1-kb windows** (vs. `1.4%` / `2.9%` in clean `Bouvyliivrand2017analysis__nha_untreated`).
- **Exact top hotspots (`hg38`, `Xiao2019pervasive__hepg2_sictl`):**

| Rank | Region (`hg38`) | 1 kb Reads | `+` / `-` | `max 1 bp` | Annotation |
|---:|---|---:|---:|---:|---|
| #1 | `chrX:19,887,000-19,888,000` | 1,640,827 | 1,640,776 / 51 | **738,155** | `SH3KBP1` (antisense) — **4.1% of whole genome** |
| #2 | `chr10:102,106,000-102,107,000` | 485,451 | 485,370 / 81 | **237,009** | `LDB1` (antisense) |
| #3 | `chr16:80,906,000-80,907,000` | 463,774 | 0 / 463,774 | **428,872** | `ENSG00000286221` (92% at 1 bp) |
| #4 | `chr1:44,058,000-44,059,000` | 453,541 | 0 / 453,541 | **380,897** | `ENSG00000230615` (antisense) |
| #5 | `chr7:156,155,000-156,156,000` | 361,329 | 361,314 / 15 | **113,231** | intergenic |
| #6 | `chr6:28,784,000-28,785,000` | 331,157 | 331,144 / 13 | **213,439** | `NOP56P1` (pseudogene, antisense) |
| #7 | `chr5:155,328,000-155,329,000` | 322,132 | 322,129 / 3 | **124,881** | intergenic |
| #9 | `chrY:11,954,000-11,955,000` | 297,708 | 297,701 / 7 | **194,890** | intergenic |
| #10 | `chr6:122,211,000-122,212,000` | 286,985 | 286,985 / 0 | **269,014** | `RNU1-18P` (snRNA) |
| #11 | `chr9:20,615,000-20,616,000` | 253,265 | 253,239 / 26 | **189,439** | `MLLT3` (antisense) |
| #12 | `chr12:20,757,000-20,758,000` | 247,411 | 247,398 / 13 | **231,054** | intergenic |

- **Impact:** Inflates total library depth by ~2× (`robust/raw = 0.52`), reducing normalized `log1p(rp10M)` signal at real HepG2 `chr21` TSSs (`0.0081`) by **2.6×** relative to clean `Bouvyliivrand2017analysis__hepg2_untreated` (`0.0214`) and **6×** relative to clean `NHA_GRO` (`0.0478`).

---

## 2. Moderate Finding: `Elkon2015myc` (U2OS GRO-seq) — Unmasked 45S rDNA + Low TSS Enrichment

- **Runs / pooled track:** `Elkon2015myc__u2os_myc_uninduced_5h` (`SRR1916552`, `SRR1916554`; 91.83M reads, `kackle = clean`).
- **Top hotspots (`6.7%` of genome in top 100 1-kb windows, `4.0%` in top 15):**
  - **45S rDNA cluster on `chr21p11`** (`chr21:8,990,000-8,999,000`, `>2.0M` reads, `max1bp = 51,179`), inflating `chr21` to **4.79%** of the entire genome (normal `~0.9–1.1%`).
  - **`chrM`**: `2.35%` of total reads.
  - **`chr16:3,157,000-3,158,000`** (`164k` reads, `max1bp = 91,402`) and **`chr16:89,482,000-89,489,000`** (`ANKRD11`, `>365k` reads).
- **Secondary factor:** Low promoter enrichment (`campaign_qc` `down_ratio = 4.1–4.5` vs `7.2–15.8` in clean GRO-seq), diluting TSS signal genome-wide (`chr21` mean `[0,+200 bp] = 0.0179`).

---

## 3. Recommended Actions for `dbnascent-reprocess`

1. **Inspect raw BAM/FASTQ reads at `Xiao2019pervasive` hotspots** (start with `chrX:19,887,000-19,888,000`, `chr16:80,906,000-80,907,000`, `chr1:44,058,000-44,059,000` in `SRR7868785`/`SRR7868786`):
   - Check read sequence & genomic flank immediately downstream/upstream of the 3'/5' cut site.
   - Determine whether this is **(a)** non-UMI SE PCR over-amplification (identical start/end/length reads), **(b)** mispriming against a non-standard adapter/RT-primer sequence not currently in `kackle`'s oligo list (e.g., poly-A/T/G or custom CircLigase/TruSeq oligo), or **(c)** short/low-complexity/snRNA multimapping artifacts.
2. **Add a sequence-agnostic jackpot QC sweep across all `results/pooled/` and per-run tracks:**
   - Compute per-library:
     - `top100_1kb_frac` (fraction of genome reads in top 100 1-kb bins; clean libraries are `< 5%`, `Xiao2019` is `31.0%`),
     - `max1bp_frac` (single highest base / total reads; `Xiao2019` is `1.9%` at ONE base!),
     - `robust_to_raw_ratio` (1-kb winsorized depth capped at `20 × p99` divided by raw header sum; clean libraries are `0.90–1.00`, `Xiao2019` is `0.52`),
     - `chrM_frac` and `chr21p_rDNA_frac` (`chr21:8.9–9.1 Mb` on `hg38`).
   - Flag any `kackle=clean` runs/conditions with `top100_1kb_frac > 10%` or `robust_to_raw_ratio < 0.75` (especially across GRO-seq and NET-seq, which lack UMIs and are most susceptible).
3. **Evaluate mitigation options:**
   - If `Xiao2019pervasive` is an unrecognized adapter/primer mispriming motif → add the motif to `kackle` and re-clean.
   - If it is non-UMI PCR collapse or unmasked 45S rDNA (`chr21p` / `chrM`) → consider flagging in `campaign_qc.tsv` (and/or adding optional rDNA decoy alignment / extreme-spike capping for downstream consumers).
   - *(Note: On the `TROGDORv2` side, `estimate_library_size(..., robust=True)` has already been updated to winsorize 1-kb jackpots above `20 × p99` and exclude `chrM` so downstream inference is protected against uncleaned external bigWigs too.)*
