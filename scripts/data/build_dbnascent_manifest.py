#!/usr/bin/env python3
"""Build a verified pairing manifest linking reprocessed DBNascent pooled tracks
to biosample-matched 5'-cap targets in procap-atlas (human hg38) and
nasti-critters (non-human eukaryotes).

Pure Python stdlib (no pandas/torch required) so it can run on any login node.

Example
-------
    python3 scripts/data/build_dbnascent_manifest.py \
        -o data/dbnascent_cap_manifest.tsv \
        --min-depth 5000000
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_DBNASCENT = Path("/oak/stanford/groups/akundaje/ayhe/dbnascent-reprocess")
DEFAULT_PROCAP_ATLAS = Path("/oak/stanford/groups/akundaje/ayhe/procap-atlas")
DEFAULT_NASTI_CRITTERS = Path("/oak/stanford/groups/akundaje/ayhe/nasti-critters")

# Conditions excluded after concordance audit (scripts/data/check_manifest_concordance.py):
# - Salony2016akt::hct116_dmso_72h: only 1.8% of HCT116 PRO-cap peaks observed (r=-0.012)
#   despite 137.2M reads; all other HCT116 pools are 99% observed / r~0.61.
# - Nguyen2020dichotomous::bmdm_ctrl_pbs_4h: very low concordance (r=0.139) and enrichment.
EXCLUDED_CONDITIONS = {
    "Salony2016akt::hct116_dmso_72h",
    "Nguyen2020dichotomous::bmdm_ctrl_pbs_4h",
}

CLADE_BY_ORGANISM = {
    "H. sapiens": "mammal",
    "M. musculus": "mammal",
    "C. griseus": "mammal",
    "D. melanogaster": "invertebrate",
    "C. elegans": "invertebrate",
    "S. cerevisiae": "yeast",
    "S. pombe": "yeast",
    "A. thaliana": "plant",
}

BUILD_BY_ORGANISM = {
    "H. sapiens": "hg38",
    "M. musculus": "mm10",
    "C. griseus": "CriGri-PICRH-1.0",
    "D. melanogaster": "dm6",
    "C. elegans": "ce11",
    "S. cerevisiae": "sacCer3",
    "S. pombe": "ASM294v2",
    "A. thaliana": "TAIR10",
}

# Suggested pilot split assignments by (organism, canonical_biosample).
# Designed for whole-biosample + cross-species + assay holdouts.
SUGGESTED_SPLIT = {
    # Human train
    ("H. sapiens", "K562"): "train",
    ("H. sapiens", "HEK293"): "train",
    ("H. sapiens", "HCT116"): "train",
    ("H. sapiens", "HUVEC"): "train",
    ("H. sapiens", "NALM6"): "train",
    ("H. sapiens", "REH"): "train",
    ("H. sapiens", "CD4_T_cell"): "train",
    ("H. sapiens", "H9_hESC"): "train",
    # Human held-out val / test
    ("H. sapiens", "A549"): "val",
    ("H. sapiens", "MCF10A"): "test",
    ("H. sapiens", "B_cell_LCL"): "test_proxy",
    # Mouse train / val / test
    ("M. musculus", "mESC"): "train",
    ("M. musculus", "BMDM"): "train",
    ("M. musculus", "MEF"): "train",
    ("M. musculus", "splenic_B_cell"): "val",
    ("M. musculus", "liver"): "test",
    # Hamster: held-out mammal species for cross-species transfer
    ("C. griseus", "CHO_K1"): "test_species",
    ("C. griseus", "BMDM"): "test_species",
    ("C. griseus", "brain"): "test_species",
    ("C. griseus", "kidney"): "test_species",
    ("C. griseus", "liver"): "test_species",
    ("C. griseus", "lung"): "test_species",
    # Non-mammalian eukaryotes (zero-shot / multi-clade ablation)
    ("D. melanogaster", "S2"): "nonmammal",
    ("D. melanogaster", "embryo"): "nonmammal",
    ("C. elegans", "embryo"): "nonmammal",
    ("C. elegans", "L1_starved"): "nonmammal",
    ("C. elegans", "L3"): "nonmammal",
    ("S. cerevisiae", "whole_yeast"): "nonmammal",
    ("S. pombe", "whole_yeast"): "nonmammal",
    ("A. thaliana", "seedling"): "nonmammal",
}

# Patterns indicating a non-control perturbation, genetic deletion/mutation,
# infection, stimulation, or drug treatment in condition_label / condition_key.
PERTURB_REGEX = re.compile(
    r"(?:"
    r"\b(?:ko|dko|tko|kd|knockout|knockdown|mutant|mut|null|del|deletion|deleted|hypomorph|hypomorphic|ts\s*mutant|dis2ts|dis2-11)\b"
    r"|(?:-/-|\+/-|fl/\+|Δ|fl/fl.*cre\b|cd23-?cre|creert2|trim-?away|crispri|crispra)"
    r"|\b[a-z0-9]+(?:ko|dko|tko|het)\b"
    r"|\b(?:cdk\d+|mcs6|lsk1)as\b"
    r"|\b(?:si|sh)(?!ctrl|nt|neg|luc|gfp|lacz|scr|control|scramble)[a-z0-9]{2,}\b"
    r"|\b(?:dox|doxycycline|tamoxifen|4-?oht|iaa|auxin|dtag|5-?ph-?iaa|3-?mb-?pp1|1-?nm-?pp1)\b"
    r"|\b(?:flavopiridol|fp\b|drb|triptolide|celastrol|nutlin|lbh589|ifn[abg]?|tnf[a]?|il-?[0-9]+|lps|kla|vegf|oxpapc|pma|ionomycin|thapsigargin|5-?aza|romidepsin|wnt3a|cortistatin|idelalisib|jq1|beti|e2\b|estradiol|dht|dex\b|dexamethasone|tgfb|egf|serum\s+starv|starvation|deprivation|noglucose|hypoxia|heat\s*shock|hs42|hs\d+|42\s*c\b|39\s*c\b|37\s*c\s*non-permissive|non-permissive|uv\b|ir\b|radiation|flu\b|influenza|iav\b|virus|viral|infect(?:ed|ion)|co-?culture|stroma|differentiated|obesity|hfd\b|dio\b|diet-induced|sarkosyl|induced\b|overexpress|oe\b)"
    r"|(?:\bd\d+\b|day\s*[1-9]\b)"
    r")",
    re.IGNORECASE,
)

# Explicit phrases that look like negative/control baselines even if words nearby
# might otherwise look suspicious (stripped before testing PERTURB_REGEX).
CONTROL_CLEAN_SUBS = [
    re.compile(r"\bno\s+heat\s*shock\b", re.IGNORECASE),
    re.compile(r"\bnon-?heat-?shocked\b", re.IGNORECASE),
    re.compile(r"\buninfected\b", re.IGNORECASE),
    re.compile(r"\bunstimulated\b", re.IGNORECASE),
    re.compile(r"\buninduced\b", re.IGNORECASE),
    re.compile(r"\bno\s+vegf-?a\b", re.IGNORECASE),
    re.compile(r"\bno\s+cre\b", re.IGNORECASE),
    re.compile(r"\bno\s+degron\b", re.IGNORECASE),
    re.compile(r"\bno\s+ca\b", re.IGNORECASE),
    re.compile(r"\bparental\s+tir1\b", re.IGNORECASE),
    re.compile(r"\bundifferentiated\b", re.IGNORECASE),
    re.compile(r"\bwithout\s+auxin\b", re.IGNORECASE),
    re.compile(r"\bwith/without\b", re.IGNORECASE),
    re.compile(r"\bcontrol\s+rnai\b", re.IGNORECASE),
    re.compile(r"\bl4440\b", re.IGNORECASE),
    re.compile(r"\blacz\s*(?:kd|rnai|knockdown)\b", re.IGNORECASE),
    re.compile(r"\bsictrl\b", re.IGNORECASE),
    re.compile(r"\bshctrl\b", re.IGNORECASE),
    re.compile(r"\bsint\b", re.IGNORECASE),
    re.compile(r"\bshnt\b", re.IGNORECASE),
    re.compile(r"\bshgfp\b", re.IGNORECASE),
    re.compile(r"\bsigfp\b", re.IGNORECASE),
    re.compile(r"\bshluc\b", re.IGNORECASE),
    re.compile(r"\bsiluc\b", re.IGNORECASE),
    re.compile(r"\bempty\s+vector\b", re.IGNORECASE),
    re.compile(r"\b0\s*(?:min|h|hr|hrs)\b", re.IGNORECASE),
    re.compile(r"\bday\s*0\b", re.IGNORECASE),
    re.compile(r"\bd0\b", re.IGNORECASE),
    re.compile(r"\bnormoxia\b", re.IGNORECASE),
    re.compile(r"\bpermissive\b", re.IGNORECASE),
]

CONTROL_POSITIVE_REGEX = re.compile(
    r"\b(?:wt|wild[\s-]*type|untreated|ctrl|control|vehicle|dmso|etoh|ethanol|h2o|water|pbs|mock|basal|nhs|non-?heat-?shocked|no\s+heat\s*shock|uninfected|unstimulated|uninduced|normoxia|resting|naive|ex\s*vivo|log[\s-]*phase|parental|none|alone|undifferentiated|yw|n2\b|col-?0)\b",
    re.IGNORECASE,
)


def is_clean_control(condition_key: str, condition_label: str) -> bool:
    """Return True if a curated DBNascent condition represents an untreated/WT/vehicle baseline."""
    text = f"{condition_key} | {condition_label}"
    # Remove parenthetical spike-in / sequencing notes that shouldn't trigger perturbation checks
    cleaned = re.sub(r"\([^)]*spike-?in[^)]*\)", "", text, flags=re.IGNORECASE)
    for pat in CONTROL_CLEAN_SUBS:
        cleaned = pat.sub(" ", cleaned)
    if PERTURB_REGEX.search(cleaned):
        return False
    return bool(CONTROL_POSITIVE_REGEX.search(text))


def load_procap_atlas(procap_root: Path) -> tuple[dict[str, dict], dict[str, int]]:
    """Index processed capped PRO-cap experiments in procap-atlas."""
    bw_dir = procap_root / "data" / "processed" / "bigwigs"
    pk_dir = procap_root / "data" / "processed" / "peaks"
    rep_path = procap_root / "data_manifests" / "experiment_report_2026_2_4_3h_11m.tsv"
    nreads_path = procap_root / "configs" / "n_reads.txt"

    n_reads: dict[str, int] = {}
    if nreads_path.exists():
        with nreads_path.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                try:
                    n_reads[r["experiment"]] = int(r["total_reads"])
                except (KeyError, ValueError):
                    pass

    # Map ENCSR -> file paths
    bw_by_acc: dict[str, dict[str, Path]] = defaultdict(dict)
    for p in bw_dir.iterdir():
        if p.name.endswith("_pl.bigWig"):
            bw_by_acc[p.name.split("_")[0]]["pl"] = p
        elif p.name.endswith("_mn.bigWig"):
            bw_by_acc[p.name.split("_")[0]]["mn"] = p

    pk_by_acc: dict[str, Path] = {}
    for p in pk_dir.iterdir():
        if p.name.endswith(".bed.gz") and not p.name.endswith("_filtered.bed.gz"):
            pk_by_acc[p.name.split("_")[0]] = p

    expts: dict[str, dict] = {}
    with rep_path.open() as f:
        next(f)  # skip ENCODE cart timestamp header
        for r in csv.DictReader(f, delimiter="\t"):
            acc = r["Accession"]
            method = (r.get("Library construction method") or "").lower()
            if "uncapped" in method:
                continue  # exclude uncapped-only and mixed capped+uncapped CoPRO
            if acc not in bw_by_acc or "pl" not in bw_by_acc[acc] or "mn" not in bw_by_acc[acc]:
                continue
            treat = (r.get("Biosample treatment") or "").strip()
            summ = r.get("Biosample summary") or ""
            is_mod = any(
                k in summ.lower()
                for k in ["genetically modified", "crispr", "knockout", "knockdown", "sirna", "shrna", "transduced"]
            )
            expts[acc] = {
                "accession": acc,
                "biosample": r["Biosample term name"],
                "summary": summ,
                "treatment": treat,
                "is_modified": is_mod,
                "lab": r.get("Lab", ""),
                "pl_bw": bw_by_acc[acc]["pl"],
                "mn_bw": bw_by_acc[acc]["mn"],
                "peaks_bed": pk_by_acc.get(acc),
                "total_reads": n_reads.get(acc),
            }
    return expts, n_reads


def load_nasti_critters(nasti_root: Path) -> dict[str, dict]:
    """Index processed cap datasets in nasti-critters."""
    ds_path = nasti_root / "config" / "datasets.tsv"
    cap_dir = nasti_root / "data" / "procap"
    datasets: dict[str, dict] = {}
    with ds_path.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            dn = r["dataset_name"]
            pl_bw = cap_dir / f"{dn}_pl.bw"
            mn_bw = cap_dir / f"{dn}_mn.bw"
            pk_bed = cap_dir / f"{dn}_peaks.bed.gz"
            if not (pl_bw.exists() and mn_bw.exists()):
                continue
            datasets[dn] = {
                "dataset_name": dn,
                "organism": r["organism"],
                "tissue_condition": r["tissue_condition"],
                "assembly": r["genome_build_name"],
                "data_type": r["data_type"],
                "pl_bw": pl_bw,
                "mn_bw": mn_bw,
                "peaks_bed": pk_bed if pk_bed.exists() else None,
            }
    return datasets


def select_human_targets(pa_expts: dict[str, dict]) -> dict[str, tuple[str, list[dict]]]:
    """Build canonical human biosample -> (match_quality, list_of_procap_expts)."""
    by_term: dict[str, list[dict]] = defaultdict(list)
    for e in pa_expts.values():
        if not e["treatment"]:
            by_term[e["biosample"]].append(e)

    def pick(term: str, allow_modified: bool = False) -> list[dict]:
        lst = [e for e in by_term.get(term, []) if allow_modified or not e["is_modified"]]
        # Sort highest read depth first
        lst.sort(key=lambda e: -(e["total_reads"] or 0))
        return lst

    return {
        "K562": ("exact_control", pick("K562")),
        "HEK293": ("exact_control", pick("HEK293") + pick("HEK293T", allow_modified=True)),
        "HCT116": ("baseline_aid_control", pick("HCT116", allow_modified=True)),
        "HUVEC": ("exact_control", pick("endothelial cell of umbilical vein")),
        "NALM6": ("exact_control", pick("NALM6")),
        "REH": ("exact_control", pick("REH cell")),
        "CD4_T_cell": ("exact_control", pick("helper T cell")),
        "A549": ("exact_control", pick("A549")),
        "MCF10A": ("exact_control", pick("MCF 10A")),
        "H9_hESC": ("exact_control", pick("H9")),
        "B_cell_LCL": ("proxy_control", pick("B cell")),
    }


def match_condition(
    organism: str,
    cell_types: set[str],
    condition_key: str,
    condition_label: str,
    human_targets: dict[str, tuple[str, list[dict]]],
    nc_datasets: dict[str, dict],
) -> tuple[str, str, str, list[dict]] | None:
    """Return (canonical_biosample, target_source, match_type, target_list) or None."""
    ct_join = " ; ".join(sorted(cell_types)).lower()
    lbl_low = condition_label.lower()
    key_low = condition_key.lower()
    ctrl = is_clean_control(condition_key, condition_label)

    # ---- HUMAN (procap-atlas) ----
    if organism == "H. sapiens":
        if not ctrl:
            return None
        bio = None
        if "k562" in ct_join:
            bio = "K562"
        elif "hek293" in ct_join:
            bio = "HEK293"
        elif "hct116" in ct_join:
            bio = "HCT116"
        elif "huvec" in ct_join:
            bio = "HUVEC"
        elif "nalm6" in ct_join:
            bio = "NALM6"
        elif re.search(r"\breh\b", ct_join):
            bio = "REH"
        elif "cd4+ t cell" in ct_join:
            bio = "CD4_T_cell"
        elif "a549" in ct_join:
            bio = "A549"
        elif "mcf10a" in ct_join:
            bio = "MCF10A"
        elif "esc" in ct_join and (
            "h9" in lbl_low or "line 9" in lbl_low or "h9" in key_low
        ):
            bio = "H9_hESC"
        elif any(k in ct_join for k in ["b cell", "lymphoblast", "gm12878"]):
            bio = "B_cell_LCL"
        if bio and bio in human_targets and human_targets[bio][1]:
            mtype, tgts = human_targets[bio]
            return (bio, "procap-atlas", mtype, tgts)
        return None

    def nc_pick(*names: str) -> list[dict]:
        return [nc_datasets[n] for n in names if n in nc_datasets]

    # ---- MOUSE (nasti-critters) ----
    if organism == "M. musculus":
        # Special matched perturbation: WT MEF 60 min heat shock -> MEF-HS_CoPRO
        if (
            "mef" in ct_join
            and "no heat shock" not in lbl_low
            and ("heat shock" in lbl_low or "_hs60" in key_low or "hs_60" in key_low)
        ):
            if ("wt" in lbl_low or "wild" in lbl_low) and not re.search(r"ko|mut|-/-|hsf", lbl_low):
                if "60" in lbl_low or "60m" in key_low:
                    return ("MEF", "nasti-critters", "matched_perturbation", nc_pick("M.musculus-MEF-HS_CoPRO"))
            return None
        if not ctrl:
            return None
        if "esc" in ct_join:
            return ("mESC", "nasti-critters", "exact_control", nc_pick("M.musculus-ESC_PROcap"))
        if "bone marrow derived macrophage" in ct_join:
            return (
                "BMDM",
                "nasti-critters",
                "exact_control",
                nc_pick("M.musculus-BMDM_5GRO-ctl", "M.musculus-BMDM_PROcap", "M.musculus-BMDM_GROcap"),
            )
        if "mef" in ct_join:
            return ("MEF", "nasti-critters", "exact_control", nc_pick("M.musculus-MEF_CoPRO"))
        if "splenic b cell" in ct_join:
            return ("splenic_B_cell", "nasti-critters", "proxy_control", nc_pick("M.musculus-priB_PROcap"))
        if "liver" in ct_join:
            # Exclude embryonic E14.5 liver from adult liver ChRO-cap
            if "e14" in lbl_low or "e14" in key_low:
                return None
            return (
                "liver",
                "nasti-critters",
                "exact_control",
                nc_pick(
                    "M.musculus-liver-young-male_ChROcap",
                    "M.musculus-liver-young-female_ChROcap",
                    "M.musculus-liver-old-male_ChROcap",
                    "M.musculus-liver-old-female_ChROcap",
                ),
            )
        return None

    # ---- CHINESE HAMSTER (nasti-critters: 1-to-1 Shamie2020 match) ----
    if organism == "C. griseus":
        if "bmdm_kla" in key_low or "kla" in lbl_low:
            return ("BMDM", "nasti-critters", "matched_perturbation", nc_pick("C.griseus-BMDM-KLA1h_GROcap"))
        if not ctrl:
            return None
        if "cho" in ct_join:
            return ("CHO_K1", "nasti-critters", "exact_control", nc_pick("C.griseus-CHO_GROcap"))
        if "macrophage" in ct_join:
            return ("BMDM", "nasti-critters", "exact_control", nc_pick("C.griseus-BMDM_GROcap"))
        if "brain" in ct_join:
            return ("brain", "nasti-critters", "exact_control", nc_pick("C.griseus-brain_GROcap"))
        if "kidney" in ct_join:
            return ("kidney", "nasti-critters", "exact_control", nc_pick("C.griseus-kidney_GROcap"))
        if "liver" in ct_join:
            return ("liver", "nasti-critters", "exact_control", nc_pick("C.griseus-liver_GROcap"))
        if "lung" in ct_join:
            return ("lung", "nasti-critters", "exact_control", nc_pick("C.griseus-lung_GROcap"))
        return None

    # ---- DROSOPHILA (nasti-critters) ----
    if organism == "D. melanogaster":
        if not ctrl:
            return None
        if "s2" in ct_join:
            return ("S2", "nasti-critters", "exact_control", nc_pick("D.melanogaster-S2_PROcap", "D.melanogaster-S2_5GROcap"))
        if "embryo" in ct_join:
            if any(k in lbl_low for k in ["6-8", "6 to 8"]):
                return ("embryo", "nasti-critters", "exact_control", nc_pick("D.melanogaster-embryo-6to8h_PROcap"))
            return ("embryo", "nasti-critters", "exact_control", nc_pick("D.melanogaster-embryo-3to4h_PROcap"))
        return None

    # ---- C. ELEGANS (nasti-critters) ----
    if organism == "C. elegans":
        if "sdc2" in key_low or "sdc-2" in lbl_low:
            return ("embryo", "nasti-critters", "matched_perturbation", nc_pick("C.elegans-embryo-sdc2_GROcap"))
        if "starved" in lbl_low and "l1" in lbl_low and "n2" in lbl_low:
            return ("L1_starved", "nasti-critters", "exact_control", nc_pick("C.elegans-L1starved_GROcap"))
        if not ctrl:
            return None
        if "embryo" in lbl_low:
            return ("embryo", "nasti-critters", "exact_control", nc_pick("C.elegans-embryo_GROcap"))
        if "l3" in lbl_low:
            return ("L3", "nasti-critters", "exact_control", nc_pick("C.elegans-L3_GROcap"))
        return None

    # ---- S. CEREVISIAE (nasti-critters) ----
    if organism == "S. cerevisiae":
        if not ctrl or "37 c" in lbl_low or "37c" in key_low:
            return None
        return (
            "whole_yeast",
            "nasti-critters",
            "exact_control",
            nc_pick("S.cerevisiae_PROcap", "S.cerevisiae-Ino80ctl_PROcap", "S.cerevisiae-Spt5EtOH_PROcap"),
        )

    # ---- S. POMBE (nasti-critters) ----
    if organism == "S. pombe":
        if not ctrl:
            return None
        return ("whole_yeast", "nasti-critters", "exact_control", nc_pick("S.pombe_PROcap"))

    # ---- A. THALIANA (nasti-critters) ----
    if organism == "A. thaliana":
        if not ctrl:
            return None
        if "seedling" in ct_join:
            return ("seedling", "nasti-critters", "exact_control", nc_pick("A.thaliana-seedling_5GRO"))
        return None

    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dbnascent", type=Path, default=DEFAULT_DBNASCENT)
    p.add_argument("--procap-atlas", type=Path, default=DEFAULT_PROCAP_ATLAS)
    p.add_argument("--nasti-critters", type=Path, default=DEFAULT_NASTI_CRITTERS)
    p.add_argument(
        "--min-depth",
        type=int,
        default=5_000_000,
        help="Minimum pooled usable read depth to include a condition (default: 5,000,000).",
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Optional output TSV path for the full paired manifest.",
    )
    args = p.parse_args()

    pa_expts, _ = load_procap_atlas(args.procap_atlas)
    human_targets = select_human_targets(pa_expts)
    nc_datasets = load_nasti_critters(args.nasti_critters)

    refs = json.loads((args.dbnascent / "references" / "references.json").read_text())
    qc_map = {
        r["sample"]: r
        for r in csv.DictReader((args.dbnascent / "results" / "campaign_qc.tsv").open(), delimiter="\t")
    }
    cur_map = {
        r["sample_id"]: r
        for r in csv.DictReader(
            (args.dbnascent / "dbnascent_manifest" / "curation" / "conditions_curated.tsv").open(),
            delimiter="\t",
        )
    }
    pooled_dir = args.dbnascent / "results" / "pooled"

    # Aggregate QC-OK, non-excluded runs by condition_id
    conds: dict[str, dict] = defaultdict(
        lambda: {
            "runs": 0,
            "depth": 0,
            "protocols": set(),
            "organisms": set(),
            "cell_types": set(),
            "study": "",
            "key": "",
            "label": "",
            "trusts": Counter(),
        }
    )
    with (args.dbnascent / "dbnascent_manifest" / "samplesheet.csv").open() as f:
        for r in csv.DictReader(f):
            sid = r["sample_id"]
            cur = cur_map.get(sid)
            qc = qc_map.get(sid)
            if not cur or not qc:
                continue
            if cur.get("pool_exclude", "").strip():
                continue
            if qc.get("flag") != "OK" or qc.get("trust") not in ("high", "medium"):
                continue
            cid = cur["condition_id"]
            c = conds[cid]
            c["runs"] += 1
            c["depth"] += int(qc.get("depth_usable") or 0)
            c["protocols"].add(r["protocol"])
            c["organisms"].add(r["organism"])
            c["cell_types"].add(r["dbnascent_cell_type"])
            c["study"] = cur["study"]
            c["key"] = cur["condition_key"]
            c["label"] = cur["condition_label"]
            c["trusts"][qc["trust"]] += 1

    manifest_rows = []
    skipped_low_depth = 0
    skipped_excluded = 0
    missing_files = 0

    for cid, c in sorted(conds.items()):
        if cid in EXCLUDED_CONDITIONS:
            skipped_excluded += 1
            continue
        if len(c["organisms"]) != 1:
            continue
        org = next(iter(c["organisms"]))
        matched = match_condition(org, c["cell_types"], c["key"], c["label"], human_targets, nc_datasets)
        if matched is None:
            continue
        if c["depth"] < args.min_depth:
            skipped_low_depth += 1
            continue

        bio, tgt_src, mtype, tgts = matched
        if not tgts:
            continue

        stem = cid.replace("::", "__")
        in_pl = pooled_dir / f"{stem}.plus.point.bw"
        in_mn = pooled_dir / f"{stem}.minus.point.bw"
        if not (in_pl.exists() and in_mn.exists()):
            missing_files += 1
            continue

        primary = tgts[0]
        tgt_ids = [t.get("accession") or t.get("dataset_name") for t in tgts]
        split = (
            "eval_perturbation"
            if mtype == "matched_perturbation"
            else SUGGESTED_SPLIT.get((org, bio), "unassigned")
        )
        chrom_sizes = refs.get(org, {}).get("chrom_sizes", "")

        manifest_rows.append(
            {
                "clade": CLADE_BY_ORGANISM.get(org, "other"),
                "organism": org,
                "genome_build": BUILD_BY_ORGANISM.get(org, ""),
                "biosample": bio,
                "suggested_split": split,
                "match_type": mtype,
                "study": c["study"],
                "condition_id": cid,
                "protocol": ",".join(sorted(c["protocols"])),
                "n_runs": c["runs"],
                "usable_reads": c["depth"],
                "trust_high_frac": f"{c['trusts']['high'] / c['runs']:.2f}",
                "condition_label": c["label"],
                "input_pl_bw": str(in_pl),
                "input_mn_bw": str(in_mn),
                "target_source": tgt_src,
                "primary_target_id": tgt_ids[0],
                "all_target_ids": ",".join(tgt_ids),
                "primary_target_reads": primary.get("total_reads") or "",
                "target_pl_bw": str(primary["pl_bw"]),
                "target_mn_bw": str(primary["mn_bw"]),
                "target_peaks_bed": str(primary["peaks_bed"]) if primary.get("peaks_bed") else "",
                "chrom_sizes": chrom_sizes,
            }
        )

    manifest_rows.sort(
        key=lambda r: (
            {"mammal": 0, "invertebrate": 1, "yeast": 2, "plant": 3}.get(r["clade"], 9),
            r["organism"],
            r["biosample"],
            -r["usable_reads"],
        )
    )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(manifest_rows[0].keys()) if manifest_rows else []
        with args.output.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
            w.writeheader()
            w.writerows(manifest_rows)
        print(f"Wrote {len(manifest_rows)} paired conditions to {args.output}")

    # Print summary table
    print(
        f"\nMatched pooled conditions (>= {args.min_depth/1e6:.1f}M usable reads): "
        f"{len(manifest_rows)} (skipped low-depth: {skipped_low_depth}, "
        f"excluded bad-concordance: {skipped_excluded}, missing bw: {missing_files})\n"
    )
    grouped: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in manifest_rows:
        grouped[(r["clade"], r["organism"], r["biosample"], r["suggested_split"])].append(r)

    header = (
        f"{'Clade':12s} {'Organism':16s} {'Biosample':16s} {'Split':17s} "
        f"{'Conds':>5s} {'Studies':>7s} {'MaxM':>6s} {'TotM':>7s} {'Protocols':22s} {'Targets'}"
    )
    print(header)
    print("-" * len(header))
    for (clade, org, bio, split), rows in sorted(
        grouped.items(),
        key=lambda x: (
            {"mammal": 0, "invertebrate": 1, "yeast": 2, "plant": 3}.get(x[0][0], 9),
            x[0][1],
            x[0][3],
            x[0][2],
        ),
    ):
        studies = len({r["study"] for r in rows})
        max_m = max(r["usable_reads"] for r in rows) / 1e6
        tot_m = sum(r["usable_reads"] for r in rows) / 1e6
        prots = ",".join(sorted({p for r in rows for p in r["protocol"].split(",")}))
        tgts = rows[0]["all_target_ids"]
        if len(tgts) > 42:
            tgts = tgts[:39] + "..."
        print(
            f"{clade:12s} {org:16s} {bio:16s} {split:17s} "
            f"{len(rows):5d} {studies:7d} {max_m:6.1f} {tot_m:7.1f} {prots:22s} {tgts}"
        )

    # Split rollup for mammals
    print("\n=== MAMMALIAN SPLIT ROLLUP ===")
    split_rows = defaultdict(list)
    for r in manifest_rows:
        if r["clade"] == "mammal":
            split_rows[r["suggested_split"]].append(r)
    for sp in ["train", "val", "test", "test_proxy", "test_species", "eval_perturbation"]:
        rows = split_rows.get(sp, [])
        bios = sorted({f"{r['organism'].split('.')[0]}.{r['biosample']}" for r in rows})
        prots = Counter(p for r in rows for p in r["protocol"].split(","))
        print(
            f"  {sp:18s}: {len(rows):3d} conds | {len(bios):2d} biosamples | "
            f"{sum(r['usable_reads'] for r in rows)/1e6:7.1f}M total reads | {dict(prots)}"
        )


if __name__ == "__main__":
    main()
