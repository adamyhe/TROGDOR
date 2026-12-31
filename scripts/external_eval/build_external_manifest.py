#!/usr/bin/env python3
"""Build and audit ``data/external_eval_manifest.tsv`` for the TROGDORv2 external benchmark & discovery suite.

Enforces zero leakage against ``data/dbnascent_cap_manifest.tsv`` training conditions,
verifies that all input/target/GTF paths exist on disk, and checks chromosome
compatibility across every ``paired_cap`` entry.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

from chiaroscuro.bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig

# Reuse chrom alias matcher from sibling runner
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_external_suite import match_chrom_names  # noqa: E402

REPO = Path("/oak/stanford/groups/akundaje/ayhe/TROGDOR")
OAK = Path("/oak/stanford/groups/akundaje/ayhe")
DBN = OAK / "dbnascent-reprocess"
DBN_POOL = DBN / "results/pooled"
DBN_REF = DBN / "references"
PROCAP = OAK / "procap-atlas/data/processed"
NASTI = OAK / "nasti-critters/data/procap"
CSRNA = OAK / "csRNANet/data/csrna"
GEO = REPO / "data/external_geo"

FIELDNAMES = [
    "track",
    "eval_id",
    "clade",
    "taxonomy",
    "overlap_status",
    "organism",
    "genome_build",
    "biosample",
    "protocol",
    "study",
    "input_pl_bw",
    "input_mn_bw",
    "target_assay",
    "target_id",
    "target_pl_bw",
    "target_mn_bw",
    "target_peaks_bed",
    "gtf_path",
    "pair_id_a",
    "pair_id_b",
    "notes",
]


def _dbn_pair(stem: str) -> tuple[str, str]:
    return (
        str(DBN_POOL / f"{stem}.plus.point.bw"),
        str(DBN_POOL / f"{stem}.minus.point.bw"),
    )


def _gtf(ref_dir: str) -> str:
    p = DBN_REF / ref_dir / "gtf.gtf.gz"
    return str(p) if p.exists() else ""


def _csrna(prefix: str) -> tuple[str, str, str]:
    return (
        str(CSRNA / f"{prefix}_pl.bw"),
        str(CSRNA / f"{prefix}_mn.bw"),
        str(CSRNA / f"{prefix}_peaks.bed.gz"),
    )


def _nasti(prefix: str) -> tuple[str, str, str]:
    return (
        str(NASTI / f"{prefix}_pl.bw"),
        str(NASTI / f"{prefix}_mn.bw"),
        str(NASTI / f"{prefix}_peaks.bed.gz"),
    )


def _procap(prefix: str) -> tuple[str, str, str]:
    return (
        str(PROCAP / "bigwigs" / f"{prefix}_pl.bigWig"),
        str(PROCAP / "bigwigs" / f"{prefix}_mn.bigWig"),
        str(PROCAP / "peaks" / f"{prefix}.bed.gz"),
    )


def _row(**kw) -> dict[str, str]:
    r = {k: "" for k in FIELDNAMES}
    r.update({k: str(v) for k, v in kw.items() if v is not None})
    return r


def main() -> None:
    # 1. Load TROGDORv2 training manifest to enforce zero training-condition leakage
    train_manifest = list(csv.DictReader((REPO / "data/dbnascent_cap_manifest.tsv").open(), delimiter="\t"))
    train_pl_paths = {r["input_pl_bw"] for r in train_manifest if r["suggested_split"] == "train"}
    # Also track all dbnascent_cap_manifest conditions (train/val/test/nonmammal) for audit
    all_seen_pl = {r["input_pl_bw"]: r["suggested_split"] for r in train_manifest}

    rows: list[dict[str, str]] = []

    # =========================================================================
    # TRACK 1: paired_cap — Unseen Nascent-RNA <-> 5'-Cap Ground-Truth Benchmarks
    # =========================================================================
    paired_specs = [
        # --- Strictly unseen human cell lines & primary cells (NEVER in train/val/test!) ---
        dict(
            eval_id="hs_a375_proseq_csrna",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="A375_melanoma",
            protocol="PRO-seq",
            study="Santoriello2020rna",
            in_pair=_dbn_pair("Santoriello2020rna__a375_dmso_24h"),
            target_assay="csRNA-seq",
            target_id="H.sapiens-A375_Illumina",
            tgt=_csrna("H.sapiens-A375_Illumina"),
            gtf=_gtf("homo_sapiens"),
            notes="Strictly unseen human melanoma line; PRO-seq vs csRNA-seq",
        ),
        dict(
            eval_id="hs_hepg2_groseq_csrna",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="HepG2_hepatoma_Xiao",
            protocol="GRO-seq",
            study="Xiao2019pervasive",
            in_pair=_dbn_pair("Xiao2019pervasive__hepg2_sictl"),
            target_assay="csRNA-seq",
            target_id="H.sapiens-HepG2-untreated",
            tgt=_csrna("H.sapiens-HepG2-untreated"),
            gtf=_gtf("homo_sapiens"),
            notes="Unseen human HepG2 (Xiao2019pervasive; 31% PCR jackpot stress test) vs csRNA-seq",
        ),
        dict(
            eval_id="hs_hepg2_bouvy_groseq_csrna",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="HepG2_hepatoma_Bouvy",
            protocol="GRO-seq",
            study="Bouvyliivrand2017analysis",
            in_pair=_dbn_pair("Bouvyliivrand2017analysis__hepg2_untreated"),
            target_assay="csRNA-seq",
            target_id="H.sapiens-HepG2-untreated",
            tgt=_csrna("H.sapiens-HepG2-untreated"),
            gtf=_gtf("homo_sapiens"),
            notes="Strictly unseen clean human HepG2 GRO-seq (Bouvyliivrand2017) vs csRNA-seq",
        ),
        dict(
            eval_id="hs_u2os_groseq_csrna",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="U2OS_osteosarcoma",
            protocol="GRO-seq",
            study="Elkon2015myc",
            in_pair=_dbn_pair("Elkon2015myc__u2os_myc_uninduced_5h"),
            target_assay="csRNA-seq",
            target_id="H.sapiens-U2OS-GFP-control-siRNA",
            tgt=_csrna("H.sapiens-U2OS-GFP-control-siRNA"),
            gtf=_gtf("homo_sapiens"),
            notes="Strictly unseen human U2OS; GRO-seq vs csRNA-seq",
        ),
        dict(
            eval_id="hs_nha_astrocyte_groseq_procap",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="NHA_astrocyte",
            protocol="GRO-seq",
            study="Bouvyliivrand2017analysis",
            in_pair=_dbn_pair("Bouvyliivrand2017analysis__nha_untreated"),
            target_assay="PRO-cap",
            target_id="ENCSR516KII_astrocyte",
            tgt=_procap("ENCSR516KII_astrocyte"),
            gtf=_gtf("homo_sapiens"),
            notes="Strictly unseen primary human astrocytes; GRO-seq vs ENCODE PRO-cap",
        ),
        dict(
            eval_id="hs_cd14_macrophage_groseq_csrna",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="CD14_macrophage",
            protocol="GRO-seq",
            study="Linnakuosmanen2020nrf2",
            in_pair=_dbn_pair("Linnakuosmanen2020nrf2__cd14_ctrl_6h"),
            target_assay="csRNA-seq",
            target_id="H.sapiens-macrophages-DNMT3A-WT",
            tgt=_csrna("H.sapiens-macrophages-DNMT3A-WT"),
            gtf=_gtf("homo_sapiens"),
            notes="Strictly unseen primary human macrophages; GRO-seq vs csRNA-seq",
        ),
        # --- Chu et al. 2018 (Nat Genet) Jurkat ChRO-seq & PRO-seq (hg38 reprocessed) vs T-cell PRO-cap proxy ---
        dict(
            eval_id="hs_jurkat_chroseq_tcell_procap",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample_proxy_cap",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="Jurkat_T_cell",
            protocol="ChRO-seq",
            study="Chu2018chromatin",
            in_pair=_dbn_pair("Chu2018chromatin__jurkat_chroseq"),
            target_assay="PRO-cap(proxy)",
            target_id="ENCSR489FZB_T-cell",
            tgt=_procap("ENCSR489FZB_T-cell"),
            gtf=_gtf("homo_sapiens"),
            notes="Chu et al. 2018 Jurkat ChRO-seq (hg38) vs ENCODE T-cell PRO-cap proxy",
        ),
        dict(
            eval_id="hs_jurkat_proseq_tcell_procap",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample_proxy_cap",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="Jurkat_T_cell",
            protocol="PRO-seq",
            study="Chu2018chromatin",
            in_pair=_dbn_pair("Chu2018chromatin__jurkat_proseq"),
            target_assay="PRO-cap(proxy)",
            target_id="ENCSR489FZB_T-cell",
            tgt=_procap("ENCSR489FZB_T-cell"),
            gtf=_gtf("homo_sapiens"),
            notes="Chu et al. 2018 Jurkat PRO-seq (hg38) vs ENCODE T-cell PRO-cap proxy",
        ),
        dict(
            eval_id="hs_jurkat_danko2015_proseq_tcell_procap",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample_proxy_cap",
            organism="H. sapiens",
            genome_build="hg38",
            biosample="Jurkat_T_cell",
            protocol="PRO-seq",
            study="Danko2015identification",
            in_pair=_dbn_pair("Danko2015identification__jurkat_untreated"),
            target_assay="PRO-cap(proxy)",
            target_id="ENCSR489FZB_T-cell",
            tgt=_procap("ENCSR489FZB_T-cell"),
            gtf=_gtf("homo_sapiens"),
            notes="Danko et al. 2015 Jurkat PRO-seq (hg38) vs ENCODE T-cell PRO-cap proxy",
        ),
        # --- Strictly unseen mouse primary biosample: Germinal Center B cells ---
        dict(
            eval_id="mm_gcb_groseq_procap",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="unseen_biosample",
            organism="M. musculus",
            genome_build="mm10",
            biosample="germinal_center_B_cell",
            protocol="GRO-seq",
            study="Meng2014convergent",
            in_pair=_dbn_pair("Meng2014convergent__mouse_gc_b"),
            target_assay="PRO-cap",
            target_id="M.musculus-GCB_PROcap",
            tgt=_nasti("M.musculus-GCB_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Strictly unseen ex vivo mouse germinal center B cells (502M reads) vs GCB PRO-cap",
        ),
        # --- Chivu et al. 2026 (NSMB, GSE223913) mESC NELF-B / NELF-E acute degron +/- 42C HS ---
        dict(
            eval_id="mm_mesc_nelfb_0m_wt",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_study_baseline",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFB_WT_0m",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_0min_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_0min_minus.bw"),
            ),
            target_assay="PRO-cap",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Chivu et al. 2026 GSE223913 mESC NELF-B-FKBP WT baseline (0 min dTAG); cell line seen in train",
        ),
        dict(
            eval_id="mm_mesc_nelfb_60m_dtag",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_perturbation_pause_loss",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFB_60m_dTAG13",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_60min.dTAG_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_60min.dTAG_minus.bw"),
            ),
            target_assay="PRO-cap(WT_ref)",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Pause-loss stress test: acute 60 min NELF-B depletion (dTAG-13) vs WT mESC PRO-cap",
        ),
        dict(
            eval_id="mm_mesc_nelfb_0m_hs30m",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_perturbation_hs",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFB_WT_30m_HS",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_0min.dTAG_30min.HS_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_0min.dTAG_30min.HS_minus.bw"),
            ),
            target_assay="PRO-cap(WT_ref)",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Chivu et al. 2026 GSE223913 mESC NELF-B WT + 30 min 42C heat shock",
        ),
        dict(
            eval_id="mm_mesc_nelfb_30m_dtag_hs30m",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_perturbation_pause_loss_hs",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFB_30m_dTAG_30m_HS",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_30min.dTAG_30min.HS_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-B_bigwig/NELF.B_30min.dTAG_30min.HS_minus.bw"),
            ),
            target_assay="PRO-cap(WT_ref)",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Chivu et al. 2026 GSE223913 mESC NELF-B 30m dTAG + 30m 42C heat shock",
        ),
        dict(
            eval_id="mm_mesc_nelfe_0m_wt",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_study_baseline",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFE_WT_0m",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_0min.dTAG_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_0min.dTAG_minus.bw"),
            ),
            target_assay="PRO-cap",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Chivu et al. 2026 GSE223913 mESC NELF-E-FKBP WT baseline (0 min dTAG)",
        ),
        dict(
            eval_id="mm_mesc_nelfe_30m_dtag",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_perturbation_pause_loss",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFE_30m_dTAG13",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_30min.dTAG_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_30min.dTAG_minus.bw"),
            ),
            target_assay="PRO-cap(WT_ref)",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Pause-loss stress test: acute 30 min NELF-E depletion (dTAG-13) vs WT mESC PRO-cap",
        ),
        dict(
            eval_id="mm_mesc_nelfe_0m_hs30m",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_perturbation_hs",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFE_WT_30m_HS",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_0min.dTAG_30min.HS_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_0min.dTAG_30min.HS_minus.bw"),
            ),
            target_assay="PRO-cap(WT_ref)",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Chivu et al. 2026 GSE223913 mESC NELF-E WT + 30 min 42C heat shock",
        ),
        dict(
            eval_id="mm_mesc_nelfe_30m_dtag_hs30m",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="external_perturbation_pause_loss_hs",
            organism="M. musculus",
            genome_build="mm10",
            biosample="mESC_NELFE_30m_dTAG_30m_HS",
            protocol="PRO-seq",
            study="Chivu2026_GSE223913",
            in_pair=(
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_30min.dTAG_30min.HS_plus.bw"),
                str(GEO / "GSE223913/GSE223913_mESCs_NELF-E_bigwig/NELF.E_30min.dTAG_30min.HS_minus.bw"),
            ),
            target_assay="PRO-cap(WT_ref)",
            target_id="M.musculus-ESC_PROcap",
            tgt=_nasti("M.musculus-ESC_PROcap"),
            gtf=_gtf("mus_musculus"),
            notes="Chivu et al. 2026 GSE223913 mESC NELF-E 30m dTAG + 30m 42C heat shock",
        ),
        # --- Cross-kingdom ZERO-SHOT species & assays (NEVER in training!) ---
        dict(
            eval_id="zm_shoot_proseq_csrna",
            clade="plant",
            taxonomy="Plantae/Monocot",
            overlap_status="unseen_species",
            organism="Z. mays",
            genome_build="Zm-B73-v5",
            biosample="maize_shoot_9d",
            protocol="PRO-seq",
            study="Lozano2018rna",
            in_pair=_dbn_pair("Lozano2018rna__maize_shoot"),
            target_assay="csRNA-seq",
            target_id="Z.mays-shoot7d",
            tgt=_csrna("Z.mays-shoot7d"),
            gtf=_gtf("zea_mays"),
            notes="Strictly unseen 2.1 Gb monocot crop (Z. mays) PRO-seq vs 7d shoot csRNA-seq",
        ),
        dict(
            eval_id="zm_seedling_groseq_csrna",
            clade="plant",
            taxonomy="Plantae/Monocot",
            overlap_status="unseen_species",
            organism="Z. mays",
            genome_build="Zm-B73-v5",
            biosample="maize_seedling_8d",
            protocol="GRO-seq",
            study="Erhard2015nascent",
            in_pair=_dbn_pair("Erhard2015nascent__seedling_wt"),
            target_assay="csRNA-seq",
            target_id="Z.mays-shoot7d",
            tgt=_csrna("Z.mays-shoot7d"),
            gtf=_gtf("zea_mays"),
            notes="Strictly unseen 2.1 Gb monocot crop (Z. mays) GRO-seq vs 7d shoot csRNA-seq",
        ),
        dict(
            eval_id="at_seedling6d_groseq_csrna",
            clade="plant",
            taxonomy="Plantae/Eudicot",
            overlap_status="unseen_kingdom_zero_shot",
            organism="A. thaliana",
            genome_build="TAIR10",
            biosample="seedling_6d",
            protocol="GRO-seq",
            study="Hetzel2016nascent",
            in_pair=_dbn_pair("Hetzel2016nascent__col0_seedling_6d"),
            target_assay="csRNA-seq",
            target_id="A.thaliana-6dseedling",
            tgt=_csrna("A.thaliana-6dseedling"),
            gtf=_gtf("arabidopsis_thaliana"),
            notes="Unseen study + exact 6-day age match against modern csRNA-seq (zero-shot plant)",
        ),
        dict(
            eval_id="at_seedling12d_groseq_csrna",
            clade="plant",
            taxonomy="Plantae/Eudicot",
            overlap_status="unseen_kingdom_zero_shot",
            organism="A. thaliana",
            genome_build="TAIR10",
            biosample="seedling_12d",
            protocol="GRO-seq",
            study="Zhu2018rna",
            in_pair=_dbn_pair("Zhu2018rna__seedling_gro"),
            target_assay="csRNA-seq",
            target_id="A.thaliana-6dseedling",
            tgt=_csrna("A.thaliana-6dseedling"),
            gtf=_gtf("arabidopsis_thaliana"),
            notes="Deep 194M A. thaliana GRO-seq evaluated on modern csRNA-seq (zero-shot plant)",
        ),
        dict(
            eval_id="sc_wt_proseq_procap",
            clade="yeast",
            taxonomy="Fungi/Ascomycota",
            overlap_status="unseen_kingdom_zero_shot",
            organism="S. cerevisiae",
            genome_build="sacCer3",
            biosample="W303_WT",
            protocol="PRO-seq",
            study="Booth2016divergence",
            in_pair=_dbn_pair("Booth2016divergence__scer_wt"),
            target_assay="PRO-cap",
            target_id="S.cerevisiae_PROcap",
            tgt=_nasti("S.cerevisiae_PROcap"),
            gtf=_gtf("sacCer3"),
            notes="Unseen S. cerevisiae PRO-seq vs PRO-cap (zero-shot yeast)",
        ),
        dict(
            eval_id="sc_wt_proseq_csrna",
            clade="yeast",
            taxonomy="Fungi/Ascomycota",
            overlap_status="unseen_kingdom_zero_shot",
            organism="S. cerevisiae",
            genome_build="sacCer3",
            biosample="W303_WT",
            protocol="PRO-seq",
            study="Booth2016divergence",
            in_pair=_dbn_pair("Booth2016divergence__scer_wt"),
            target_assay="csRNA-seq",
            target_id="S.cerevisiae",
            tgt=_csrna("S.cerevisiae"),
            gtf=_gtf("sacCer3"),
            notes="Unseen S. cerevisiae PRO-seq vs csRNA-seq (cross-cap assay validation)",
        ),
        dict(
            eval_id="ce_youngadult_proseq_grocap",
            clade="invertebrate",
            taxonomy="Nematoda",
            overlap_status="unseen_biosample_proxy_cap",
            organism="C. elegans",
            genome_build="ce11",
            biosample="young_adult_N2",
            protocol="PRO-seq",
            study="Barucci2020small",
            in_pair=_dbn_pair("Barucci2020small__worm_n2_ya"),
            target_assay="GRO-cap(L3_proxy)",
            target_id="C.elegans-L3_GROcap",
            tgt=_nasti("C.elegans-L3_GROcap"),
            gtf=_gtf("ce11"),
            notes="Unseen C. elegans young adult PRO-seq vs L3 GRO-cap proxy",
        ),
        dict(
            eval_id="dm_s2_nelf_rnai_procap",
            clade="invertebrate",
            taxonomy="Arthropoda/Insecta",
            overlap_status="external_perturbation_pause_loss",
            organism="D. melanogaster",
            genome_build="dm6",
            biosample="S2_NELF_BE_RNAi",
            protocol="GRO-seq",
            study="Core2012defining",
            in_pair=_dbn_pair("Core2012defining__s2_nelf_rnai"),
            target_assay="PRO-cap(WT_ref)",
            target_id="D.melanogaster-S2_PROcap",
            tgt=_nasti("D.melanogaster-S2_PROcap"),
            gtf=_gtf("dm6"),
            notes="Invertebrate pause-loss stress test: D. mel S2 NELF-B/E RNAi vs WT S2 PRO-cap",
        ),
    ]

    for sp in paired_specs:
        in_pl, in_mn = sp["in_pair"]
        tgt_pl, tgt_mn, tgt_bed = sp["tgt"]
        assert in_pl not in train_pl_paths, f"LEAKAGE DETECTED: {sp['eval_id']} ({in_pl}) is in TROGDORv2 training!"
        rows.append(
            _row(
                track="paired_cap",
                eval_id=sp["eval_id"],
                clade=sp["clade"],
                taxonomy=sp["taxonomy"],
                overlap_status=sp["overlap_status"],
                organism=sp["organism"],
                genome_build=sp["genome_build"],
                biosample=sp["biosample"],
                protocol=sp["protocol"],
                study=sp["study"],
                input_pl_bw=in_pl,
                input_mn_bw=in_mn,
                target_assay=sp["target_assay"],
                target_id=sp["target_id"],
                target_pl_bw=tgt_pl,
                target_mn_bw=tgt_mn,
                target_peaks_bed=tgt_bed,
                gtf_path=sp["gtf"],
                notes=sp["notes"],
            )
        )

    # =========================================================================
    # TRACK 2: discovery_chro — ChRO-seq (Chu 2018 + Solid Tissue/Tumor) & Unseen Species
    # =========================================================================
    chro_specs = [
        # --- Chu et al. 2018 (Nat Genet) GSE117832 raw hg19 Jurkat 4-way protocol suite ---
        dict(
            eval_id="geo_jurkat_proseq_hg19",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg19",
            biosample="Jurkat_PROseq",
            protocol="PRO-seq",
            study="Chu2018_GSE117832",
            in_pair=(
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309955_5587_5598_24204_HGC2FBGXX_J_NUC_TTAGGC_R1_plus.bw"),
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309955_5587_5598_24204_HGC2FBGXX_J_NUC_TTAGGC_R1_minus.bw"),
            ),
            gtf="",
            notes="Chu et al. 2018 GSM3309955 Jurkat nuclei PRO-seq (hg19)",
        ),
        dict(
            eval_id="geo_jurkat_chroseq_hg19",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg19",
            biosample="Jurkat_ChROseq",
            protocol="ChRO-seq",
            study="Chu2018_GSE117832",
            in_pair=(
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309956_5587_5598_24205_HGC2FBGXX_J_CHR_TGACCA_R1_plus.bw"),
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309956_5587_5598_24205_HGC2FBGXX_J_CHR_TGACCA_R1_minus.bw"),
            ),
            gtf="",
            notes="Chu et al. 2018 GSM3309956 Jurkat chromatin ChRO-seq (hg19)",
        ),
        dict(
            eval_id="geo_jurkat_lechro_nornase_hg19",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg19",
            biosample="Jurkat_leChRO_NoRNase",
            protocol="leChRO-seq",
            study="Chu2018_GSE117832",
            in_pair=(
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309957_Jurkat_ChRO_NoRNase_plus.bw"),
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309957_Jurkat_ChRO_NoRNase_minus.bw"),
            ),
            gtf="",
            notes="Chu et al. 2018 GSM3309957 Jurkat leChRO-seq NoRNase (hg19)",
        ),
        dict(
            eval_id="geo_jurkat_lechro_rnase_hg19",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_biosample",
            organism="H. sapiens",
            genome_build="hg19",
            biosample="Jurkat_leChRO_RNase",
            protocol="leChRO-seq",
            study="Chu2018_GSE117832",
            in_pair=(
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309958_Jurkat_ChRO_RNase_plus.bw"),
                str(GEO / "GSE117832/GSE117832_RAW/GSM3309958_Jurkat_ChRO_RNase_minus.bw"),
            ),
            gtf="",
            notes="Chu et al. 2018 GSM3309958 Jurkat leChRO-seq RNase-degraded (hg19)",
        ),
        # --- Solid-tissue & tumor ChRO-seq in strictly unseen mammalian species (with GTFs!) ---
        dict(
            eval_id="cf_dog_spleen_normal_chro",
            clade="mammal",
            taxonomy="Mammalia/Carnivora",
            overlap_status="unseen_species",
            organism="C. lupus familiaris",
            genome_build="CanFam3.1",
            biosample="spleen_normal",
            protocol="ChRO-seq",
            study="Mukai2020chromatin",
            in_pair=_dbn_pair("Mukai2020chromatin__dog_spleen_normal"),
            gtf=_gtf("canis_lupus_familiaris"),
            notes="Solid normal dog spleen tissue ChRO-seq (110M reads)",
        ),
        dict(
            eval_id="cf_dog_spleen_hsa_tumor_chro",
            clade="mammal",
            taxonomy="Mammalia/Carnivora",
            overlap_status="unseen_species",
            organism="C. lupus familiaris",
            genome_build="CanFam3.1",
            biosample="spleen_hemangiosarcoma_tumor",
            protocol="ChRO-seq",
            study="Mukai2020chromatin",
            in_pair=_dbn_pair("Mukai2020chromatin__dog_spleen_hsa"),
            gtf=_gtf("canis_lupus_familiaris"),
            notes="Solid primary tumor ChRO-seq (dog splenic hemangiosarcoma, 357M reads)",
        ),
        dict(
            eval_id="cf_dog_gonad_d39_chro",
            clade="mammal",
            taxonomy="Mammalia/Carnivora",
            overlap_status="unseen_species",
            organism="C. lupus familiaris",
            genome_build="CanFam3.1",
            biosample="embryonic_gonad_d39",
            protocol="ChRO-seq",
            study="Meyerswallen2017xx",
            in_pair=_dbn_pair("Meyerswallen2017xx__gonad_d39_xx_ctrl_wt"),
            gtf=_gtf("canis_lupus_familiaris"),
            notes="Solid dog embryonic gonad tissue ChRO-seq",
        ),
        dict(
            eval_id="ec_horse_liver_chro",
            clade="mammal",
            taxonomy="Mammalia/Perissodactyla",
            overlap_status="unseen_species",
            organism="E. caballus",
            genome_build="EquCab3.0",
            biosample="liver_tissue",
            protocol="ChRO-seq",
            study="Chivu2020unpublished",
            in_pair=_dbn_pair("Chivu2020unpublished__horse_liver"),
            gtf=_gtf("equus_caballus"),
            notes="Solid horse liver tissue ChRO-seq",
        ),
        # --- Additional unseen mammalian & non-mammal species with GTFs ---
        dict(
            eval_id="pt_chimp_cd4t_proseq",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_species",
            organism="P. troglodytes",
            genome_build="panTro6",
            biosample="CD4_T_cell",
            protocol="PRO-seq",
            study="Danko2018dynamic",
            in_pair=_dbn_pair("Danko2018dynamic__chimp_cd4t_vehicle_30m"),
            gtf=_gtf("pan_troglodytes"),
            notes="Chimpanzee primary CD4+ T cell PRO-seq",
        ),
        dict(
            eval_id="mml_rhesus_cd4t_proseq",
            clade="mammal",
            taxonomy="Mammalia/Primates",
            overlap_status="unseen_species",
            organism="M. mulatta",
            genome_build="rheMac10",
            biosample="CD4_T_cell",
            protocol="PRO-seq",
            study="Danko2018dynamic",
            in_pair=_dbn_pair("Danko2018dynamic__rhesus_cd4t_vehicle_30m"),
            gtf=_gtf("macaca_mulatta"),
            notes="Rhesus macaque primary CD4+ T cell PRO-seq",
        ),
        dict(
            eval_id="rn_rat_cardiomyocyte_proseq",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="unseen_species",
            organism="R. norvegicus",
            genome_build="rn6",
            biosample="ventricular_cardiomyocyte",
            protocol="PRO-seq",
            study="Li2020signalosome",
            in_pair=_dbn_pair("Li2020signalosome__ratcm_srfwt_veh"),
            gtf=_gtf("rattus_norvegicus"),
            notes="Rat adult ventricular cardiomyocytes PRO-seq",
        ),
        dict(
            eval_id="ss_pig_myocardium_groseq",
            clade="mammal",
            taxonomy="Mammalia/Artiodactyla",
            overlap_status="unseen_species",
            organism="S. scrofa",
            genome_build="Sscrofa11.1",
            biosample="myocardium_healthy",
            protocol="GRO-seq",
            study="Kaikkonen2017genome",
            in_pair=_dbn_pair("Kaikkonen2017genome__pig_myocardium_healthy"),
            gtf=_gtf("sus_scrofa"),
            notes="Pig solid myocardium tissue GRO-seq",
        ),
        dict(
            eval_id="mv_bat_fibroblast_proseq",
            clade="mammal",
            taxonomy="Mammalia/Chiroptera",
            overlap_status="unseen_species",
            organism="M. velifer",
            genome_build="MyoVel",
            biosample="embryonic_fibroblast",
            protocol="PRO-seq",
            study="Cosby2021recurrent",
            in_pair=_dbn_pair("Cosby2021recurrent__mvel_fib_wt"),
            gtf=_gtf("myotis_velifer"),
            notes="Cave myotis bat embryonic fibroblast PRO-seq",
        ),
        dict(
            eval_id="mm_forebrain_wt_proseq",
            clade="mammal",
            taxonomy="Mammalia/Rodentia",
            overlap_status="unseen_biosample",
            organism="M. musculus",
            genome_build="mm10",
            biosample="adult_forebrain_tissue",
            protocol="PRO-seq",
            study="Boxer2020mecp2",
            in_pair=_dbn_pair("Boxer2020mecp2__forebrain_wt_mecp2ko_cohort"),
            gtf=_gtf("mus_musculus"),
            notes="Deep solid mouse adult forebrain PRO-seq (605M reads)",
        ),
        dict(
            eval_id="me_cassava_shoot_proseq",
            clade="plant",
            taxonomy="Plantae/Eudicot",
            overlap_status="unseen_species",
            organism="M. esculenta",
            genome_build="Mesculenta_v6",
            biosample="cassava_shoot_6wk",
            protocol="PRO-seq",
            study="Lozano2018rna",
            in_pair=_dbn_pair("Lozano2018rna__cassava_shoot"),
            gtf=_gtf("manihot_esculenta"),
            notes="Unseen eudicot crop (cassava) PRO-seq with GTF validation",
        ),
        dict(
            eval_id="tt_tetrahymena_mic_groseq",
            clade="nonmammal",
            taxonomy="Alveolata/Ciliophora",
            overlap_status="unseen_species",
            organism="T. thermophila",
            genome_build="JCVI-TTA1-2.2",
            biosample="mating_2h_micronuclei",
            protocol="GRO-seq",
            study="Schoeberl2012biased",
            in_pair=_dbn_pair("Schoeberl2012biased__wt_mating_2h_mic"),
            gtf=_gtf("tetrahymena_thermophila"),
            notes="Unseen ciliate protist (T. thermophila) GRO-seq with GTF validation",
        ),
    ]

    for sp in chro_specs:
        in_pl, in_mn = sp["in_pair"]
        assert in_pl not in train_pl_paths, f"LEAKAGE DETECTED: {sp['eval_id']}"
        rows.append(
            _row(
                track="discovery_chro",
                eval_id=sp["eval_id"],
                clade=sp["clade"],
                taxonomy=sp["taxonomy"],
                overlap_status=sp["overlap_status"],
                organism=sp["organism"],
                genome_build=sp["genome_build"],
                biosample=sp["biosample"],
                protocol=sp["protocol"],
                study=sp["study"],
                input_pl_bw=in_pl,
                input_mn_bw=in_mn,
                gtf_path=sp["gtf"],
                notes=sp["notes"],
            )
        )

    # =========================================================================
    # TRACK 3: discovery_treeoflife — Chivu et al. 2026 (NSMB, GSE223913) 11-Species Tree-of-Life!
    # =========================================================================
    tol_dir = GEO / "GSE223913/GSE223913_bigwig/3primeBW"
    tol_specs = [
        ("tol_lamprey_pmarinus", "vertebrate", "Vertebrata/Agnatha", "P. marinus", "Pmarinus_7.0", "whole_embryo", "LAM_3p_merge_bam", "Jawless vertebrate (sea lamprey) PRO-seq 3'"),
        ("tol_urchin_spurpuratus", "invertebrate", "Deuterostomia/Echinodermata", "S. purpuratus", "Spur_5.0", "embryo", "URCH_3p_merge_bam", "Deuterostome invertebrate (purple sea urchin) PRO-seq 3'"),
        ("tol_butterfly_diulia", "invertebrate", "Arthropoda/Insecta", "D. iulia", "Diu_v1", "wing_imaginal_disc", "DIU_3p_merge_bam", "Lepidopteran insect (Julia butterfly) PRO-seq 3'"),
        ("tol_daphnia_dpulex", "invertebrate", "Arthropoda/Crustacea", "D. pulex", "Dpul_v1", "whole_organism", "DAPH_3p_merge_bam", "Crustacean (water flea) PRO-seq 3'"),
        ("tol_anemone_nvectensis", "invertebrate", "Cnidaria/Anthozoa", "N. vectensis", "Nemve1", "whole_polyp", "NEM_3p_merge_bam", "Basal metazoan (starlet sea anemone) PRO-seq 3'"),
        ("tol_capsaspora_cowczarzaki", "nonmammal", "Holozoa/Filasterea", "C. owczarzaki", "C_owczarzaki_V2", "whole_culture", "CAP_3p_merge_bam", "Unicellular holozoan (filasterean) PRO-seq 3'"),
        ("tol_sphaeroforma_sarctica", "nonmammal", "Holozoa/Ichthyosporea", "S. arctica", "Sarc_v1", "whole_culture", "SARCT_3p_merge_bam", "Unicellular holozoan (ichthyosporean) PRO-seq 3'"),
        ("tol_creolimax_cfragrantissima", "nonmammal", "Holozoa/Ichthyosporea", "C. fragrantissima", "Cfrag_v1", "whole_culture", "CRE_3p_merge_bam", "Unicellular holozoan (ichthyosporean) PRO-seq 3'"),
        ("tol_dicty_ddiscoideum", "nonmammal", "Amoebozoa", "D. discoideum", "dicty_2.7", "vegetative_cells", "DIC_3p_merge_bam", "Social amoeba (slime mold) PRO-seq 3'"),
        ("tol_halo_hmediterranei", "nonmammal", "Archaea/Euryarchaeota", "H. mediterranei", "ASM30676v2", "culture", "HALO_3p_merge_manual", "Archaeal outgroup control (no eukaryotic Pol II pausing/divergent TSSs)"),
        ("tol_ecoli_k12", "nonmammal", "Bacteria/Proteobacteria", "E. coli", "MG1655_U00096.2", "culture", "ECOLI_3p_merge_bam", "Bacterial outgroup control (prokaryotic RNAP)"),
    ]
    for eid, clade, tax, org, build, bio, stem, note in tol_specs:
        rows.append(
            _row(
                track="discovery_treeoflife",
                eval_id=eid,
                clade=clade,
                taxonomy=tax,
                overlap_status="unseen_species",
                organism=org,
                genome_build=build,
                biosample=bio,
                protocol="PRO-seq",
                study="Chivu2026_GSE223913",
                input_pl_bw=str(tol_dir / f"{stem}_plus.bw"),
                input_mn_bw=str(tol_dir / f"{stem}_minus.bw"),
                notes=note,
            )
        )

    # =========================================================================
    # TRACK 4: protocol_pair — Cross-Protocol, Cross-Lab & Perturbation Concordance
    # =========================================================================
    pair_specs = [
        # Chu et al. 2018 (hg19 GEO) 4-way protocol suite
        ("pair_jurkat_hg19_pro_vs_chro", "mammal", "H. sapiens", "Jurkat PRO-seq vs ChRO-seq (hg19)", "geo_jurkat_proseq_hg19", "geo_jurkat_chroseq_hg19"),
        ("pair_jurkat_hg19_pro_vs_lechro_nornase", "mammal", "H. sapiens", "Jurkat PRO-seq vs leChRO-seq NoRNase (hg19)", "geo_jurkat_proseq_hg19", "geo_jurkat_lechro_nornase_hg19"),
        ("pair_jurkat_hg19_pro_vs_lechro_rnase", "mammal", "H. sapiens", "Jurkat PRO-seq vs leChRO-seq RNase (hg19)", "geo_jurkat_proseq_hg19", "geo_jurkat_lechro_rnase_hg19"),
        ("pair_jurkat_hg19_lechro_nornase_vs_rnase", "mammal", "H. sapiens", "Jurkat leChRO-seq NoRNase vs RNase (hg19)", "geo_jurkat_lechro_nornase_hg19", "geo_jurkat_lechro_rnase_hg19"),
        # Chu et al. 2018 (hg38 reprocessed) + cross-lab Jurkat
        ("pair_jurkat_hg38_pro_vs_chro", "mammal", "H. sapiens", "Jurkat PRO-seq vs ChRO-seq (hg38 reprocessed)", "hs_jurkat_proseq_tcell_procap", "hs_jurkat_chroseq_tcell_procap"),
        ("pair_jurkat_hg38_chu_vs_danko2015", "mammal", "H. sapiens", "Jurkat PRO-seq Chu2018 vs Danko2015 (cross-lab)", "hs_jurkat_proseq_tcell_procap", "hs_jurkat_danko2015_proseq_tcell_procap"),
        # Chivu et al. 2026 mESC NELF-B / NELF-E pause-abolition & heat shock
        ("pair_mesc_nelfb_wt_vs_60m_dtag", "mammal", "M. musculus", "mESC NELF-B WT vs 60m dTAG-13 (pause loss)", "mm_mesc_nelfb_0m_wt", "mm_mesc_nelfb_60m_dtag"),
        ("pair_mesc_nelfb_wt_vs_hs", "mammal", "M. musculus", "mESC NELF-B WT vs 30m 42C heat shock", "mm_mesc_nelfb_0m_wt", "mm_mesc_nelfb_0m_hs30m"),
        ("pair_mesc_nelfb_hs_vs_dtag_hs", "mammal", "M. musculus", "mESC NELF-B WT+HS vs 30m dTAG+HS", "mm_mesc_nelfb_0m_hs30m", "mm_mesc_nelfb_30m_dtag_hs30m"),
        ("pair_mesc_nelfe_wt_vs_30m_dtag", "mammal", "M. musculus", "mESC NELF-E WT vs 30m dTAG-13 (pause loss)", "mm_mesc_nelfe_0m_wt", "mm_mesc_nelfe_30m_dtag"),
        ("pair_mesc_nelfb_wt_vs_nelfe_wt", "mammal", "M. musculus", "mESC NELF-B WT vs NELF-E WT (clone reproducibility)", "mm_mesc_nelfb_0m_wt", "mm_mesc_nelfe_0m_wt"),
        # Cross-protocol / tumor / developmental pairs in unseen species
        ("pair_maize_proseq_vs_groseq", "plant", "Z. mays", "Maize shoot PRO-seq vs seedling GRO-seq", "zm_shoot_proseq_csrna", "zm_seedling_groseq_csrna"),
        ("pair_athal_6d_vs_12d_groseq", "plant", "A. thaliana", "A. thaliana 6d vs 12d seedling GRO-seq", "at_seedling6d_groseq_csrna", "at_seedling12d_groseq_csrna"),
        ("pair_dog_spleen_normal_vs_hsa_tumor", "mammal", "C. lupus familiaris", "Dog normal spleen vs hemangiosarcoma tumor ChRO-seq", "cf_dog_spleen_normal_chro", "cf_dog_spleen_hsa_tumor_chro"),
    ]
    valid_ids = {r["eval_id"] for r in rows}
    for pid, clade, org, comp, id_a, id_b in pair_specs:
        assert id_a in valid_ids and id_b in valid_ids, f"Invalid pair reference: {pid} -> {id_a}, {id_b}"
        rows.append(
            _row(
                track="protocol_pair",
                eval_id=pid,
                clade=clade,
                organism=org,
                biosample=comp,
                pair_id_a=id_a,
                pair_id_b=id_b,
            )
        )

    # =========================================================================
    # AUDIT & VERIFICATION (files exist + chrom overlap > 0 for paired_cap)
    # =========================================================================
    errors = []
    for r in rows:
        if r["track"] == "protocol_pair":
            continue
        for col in ("input_pl_bw", "input_mn_bw"):
            if not Path(r[col]).exists():
                errors.append(f"{r['eval_id']}: missing {col}={r[col]}")
        if r["track"] == "paired_cap":
            for col in ("target_pl_bw", "target_mn_bw", "target_peaks_bed"):
                if not Path(r[col]).exists():
                    errors.append(f"{r['eval_id']}: missing {col}={r[col]}")
            if Path(r["input_pl_bw"]).exists() and Path(r["target_pl_bw"]).exists():
                c_in = bw_chrom_sizes(open_bigwig(r["input_pl_bw"]))
                c_tg = bw_chrom_sizes(open_bigwig(r["target_pl_bw"]))
                cm = match_chrom_names(c_in, c_tg, min_len=4096)
                if not cm:
                    errors.append(f"{r['eval_id']}: 0 matched chroms between input and target!")
        if r["gtf_path"] and not Path(r["gtf_path"]).exists():
            errors.append(f"{r['eval_id']}: missing gtf={r['gtf_path']}")

    if errors:
        print("ERRORS FOUND:")
        for e in errors:
            print("  -", e)
        sys.exit(1)

    out_path = REPO / "data/external_eval_manifest.tsv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        w.writeheader()
        w.writerows(rows)

    counts = Counter(r["track"] for r in rows)
    ov_counts = Counter(r["overlap_status"] for r in rows if r["track"] != "protocol_pair")
    print(f"Wrote {len(rows)} rows -> {out_path}")
    print("  By track:", dict(counts))
    print("  By overlap_status:", dict(ov_counts))
    # Double check overlap with dbnascent_cap_manifest.tsv (should only allow nonmammal Zhu2018rna::seedling_gro evaluated on NEW csRNA-seq target)
    for r in rows:
        sp = all_seen_pl.get(r["input_pl_bw"])
        if sp is not None:
            print(f"  [audit note] {r['eval_id']} input was in dbnascent_cap_manifest split={sp!r} (target here={r['target_id']})")


if __name__ == "__main__":
    main()
