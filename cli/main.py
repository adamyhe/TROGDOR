#!/usr/bin/env python
# TROGDOR command-line tool
# Author: Adam He <adamyhe@gmail.com>

"""
Transcription Run-On Grants Detection Of Regulatory elements (TROGDOR) is a
deep learning method for identifying transcription initiation regions from
nascent RNA sequencing methods such as GRO-seq, PRO-seq, or ChRO-seq. It was
inspired by the dREG/dREG-HD family of SVM-based TIR detectors and uses many
ideas from those methods. TROGDOR has been implemented as a deep neural network
using a PyTorch backend and is significantly better documented and easier to
install than these prior methods. This command-line tool provides a convenient
wrapper for the core TROGDOR model. It takes in bigWig files of nascent RNA
sequencing data and outputs imputed TIRs.
"""

import argparse

from cli.commands import cmd_fdr, cmd_peaks, cmd_pipeline, cmd_score, cmd_v2

_help = """
The following commands are available:
    v2 / burninate_v2         Run fast TROGDORv2 inference (TREs + PINTS-style +/- TSS & divergent BEDs)
    pipeline / burninate      Run the full TROGDOR v1 pipeline from raw data to peak calls
    score / thatch            Score positions using a pre-trained TROGDOR v1 model
    peaks / consummate_vs     Call peaks from scored positions
    fdr / fire_dragon         Calculate empirical FDR (requires ground truth peaks)
"""


def cli():
    # Create argument parser

    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(
        help="The following commands are available:", required=True, dest="cmd"
    )

    # =============================================================================

    # pipeline (alias: burninate)
    parser_pipeline = subparsers.add_parser(
        "pipeline",
        aliases=["burninate"],
        help="Run the full TROGDOR pipeline from raw data to peak calls",
    )
    parser_pipeline.add_argument(
        "-M",
        "--model",
        required=False,
        default=None,
        type=str,
        help=(
            "Path to a TROGDOR model state dict (.torch). If omitted, the default "
            "pretrained weights are downloaded from HuggingFace Hub and cached locally."
        ),
    )
    parser_pipeline.add_argument(
        "-p",
        "--pl_bigwig",
        required=True,
        type=str,
        help="bigWig file of nascent RNA sequencing data 3'-end coverage (plus strand)",
    )
    parser_pipeline.add_argument(
        "-m",
        "--mn_bigwig",
        required=True,
        type=str,
        help="bigWig file of nascent RNA sequencing data 3'-end coverage (minus strand)",
    )
    parser_pipeline.add_argument(
        "-o",
        "--output",
        required=True,
        type=str,
        help="Output BED file path for peak calls (e.g. sample.peaks.bed.gz).",
    )
    parser_pipeline.add_argument(
        "-d", "--device", default="cuda", type=str, help="Backend device for pytorch"
    )
    parser_pipeline.add_argument(
        "--chunk_size",
        type=int,
        default=262144,
        help="Length of each input chunk fed to the model (default: 262144 = 2^18)",
    )
    parser_pipeline.add_argument(
        "--overlap",
        type=int,
        default=32768,
        help="Input positions whose output bins are trimmed from each chunk edge (default: 32768 = 2^15)",
    )
    parser_pipeline.add_argument(
        "--output_stride",
        type=int,
        default=16,
        help="Output resolution in bp (default: 16). Must be a power of 2.",
    )
    parser_pipeline.add_argument(
        "--chroms",
        nargs="*",
        default=None,
        help="Chromosomes to score (default: all chromosomes in the bigWig)",
    )
    parser_pipeline.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Number of chunks per forward pass (default: 8). Reduce if OOM.",
    )
    parser_pipeline.add_argument(
        "-s",
        "--min_score",
        type=float,
        default=0.95,
        help="Minimum probability to store/report a bin (default: 0.95)",
    )
    parser_pipeline.add_argument(
        "-b",
        "--save_bigwig",
        default=None,
        type=str,
        help="If provided, save the intermediate probability bigWig to this path instead of a temp file.",
    )
    parser_pipeline.add_argument(
        "--peak_mode",
        choices=["simple", "refined"],
        default="simple",
        dest="mode",
        help="Peak caller to use after scoring (default: simple).",
    )
    parser_pipeline.add_argument(
        "--max_gap",
        type=int,
        default=0,
        help="Refined peak caller only: merge passing blocks separated by at most this many bp.",
    )
    parser_pipeline.add_argument(
        "--min_width",
        type=int,
        default=0,
        help="Refined peak caller only: discard called peaks narrower than this many bp.",
    )
    parser_pipeline.add_argument(
        "--min_support_signal",
        type=float,
        default=0.0,
        help="Refined peak caller only: require this minimum raw plus/minus signal within each peak (default: 0, disabled).",
    )
    parser_pipeline.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp32"],
        default="auto",
        help="Inference precision (default: auto = bf16 on CUDA where supported, "
        "else fp32). bf16 is ~1.8x faster than fp32 on Ampere+ GPUs, but its scores "
        "vary slightly between GPU generations; use fp32 for results that are "
        "reproducible across GPUs.",
    )
    parser_pipeline.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes for chunk preprocessing (default: 4). "
        "Set to 1–4 on Linux/CUDA for additional throughput.",
    )
    parser_pipeline.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Whether to print progress statements",
    )
    parser_pipeline.set_defaults(func=cmd_pipeline)

    # =============================================================================

    # score (alias: thatch)
    parser_score = subparsers.add_parser(
        "score",
        aliases=["thatch"],
        help="Score positions using a pre-trained TROGDOR model",
    )
    parser_score.add_argument(
        "-M",
        "--model",
        required=False,
        default=None,
        type=str,
        help=(
            "Path to a TROGDOR model state dict (.torch). If omitted, the default "
            "pretrained weights are downloaded from HuggingFace Hub and cached locally."
        ),
    )
    parser_score.add_argument(
        "-p",
        "--pl_bigwig",
        required=True,
        type=str,
        help="bigWig file of nascent RNA sequencing data (plus strand)",
    )
    parser_score.add_argument(
        "-m",
        "--mn_bigwig",
        required=True,
        type=str,
        help="bigWig file of nascent RNA sequencing data (minus strand)",
    )
    parser_score.add_argument(
        "-o",
        "--output",
        required=True,
        type=str,
        help="Output bigWig file path (e.g. sample.prob.bw).",
    )
    parser_score.add_argument(
        "-d", "--device", default="cuda", type=str, help="Backend device for pytorch"
    )
    parser_score.add_argument(
        "--chunk_size",
        type=int,
        default=262144,
        help="Length of each input chunk fed to the model (default: 262144 = 2^18)",
    )
    parser_score.add_argument(
        "--overlap",
        type=int,
        default=32768,
        help="Input positions whose output bins are trimmed from each chunk edge (default: 32768 = 2^15)",
    )
    parser_score.add_argument(
        "--output_stride",
        type=int,
        default=16,
        help="Output resolution in bp (default: 16). Must be a power of 2.",
    )
    parser_score.add_argument(
        "--chroms",
        nargs="*",
        default=None,
        help="Chromosomes to score (default: all chromosomes in the bigWig)",
    )
    parser_score.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Number of chunks per forward pass (default: 8)",
    )
    parser_score.add_argument(
        "-s",
        "--min_score",
        type=float,
        default=0.95,
        help="Storage threshold; bins with raw prob below this are omitted from the output bigWig (default: 0.95)"
        " Should be explicitly set to 0 for use with FDR calculation tool (in which case this command will be"
        " slow and use more RAM.",
    )
    parser_score.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp32"],
        default="auto",
        help="Inference precision (default: auto = bf16 on CUDA where supported, "
        "else fp32). bf16 is ~1.8x faster than fp32 on Ampere+ GPUs, but its scores "
        "vary slightly between GPU generations; use fp32 for results that are "
        "reproducible across GPUs.",
    )
    parser_score.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of DataLoader worker processes for chunk preprocessing (default: 4). "
        "Set to 1–4 on Linux/CUDA for additional throughput.",
    )
    parser_score.add_argument(
        "-v", "--verbose", action="store_true", help="Print progress messages"
    )
    parser_score.set_defaults(func=cmd_score)

    # =============================================================================

    # call peak (alias: consummate_vs)
    parser_peaks = subparsers.add_parser(
        "peaks",
        aliases=["consummate_vs"],
        help="Call peaks from the predicted probability scores of a TROGDOR model",
    )
    parser_peaks.add_argument(
        "-i", "--input", required=True, type=str, help="bigWig file of TROGDOR scores"
    )
    parser_peaks.add_argument(
        "-o", "--output", required=True, type=str, help="Output bed file of peak calls"
    )
    parser_peaks.add_argument(
        "-s",
        "--min_score",
        type=float,
        default=0.95,
        help="Minimum probability to report a bin as a peak (default: 0.95)",
    )
    parser_peaks.add_argument(
        "--mode",
        choices=["simple", "refined"],
        default="simple",
        help="Peak-calling mode. 'simple' preserves historical threshold-and-merge behaviour; 'refined' adds max_gap/min_width and summit columns.",
    )
    parser_peaks.add_argument(
        "--max_gap",
        type=int,
        default=0,
        help="Refined mode only: merge passing blocks separated by at most this many bp.",
    )
    parser_peaks.add_argument(
        "--min_width",
        type=int,
        default=0,
        help="Refined mode only: discard called peaks narrower than this many bp.",
    )
    parser_peaks.add_argument(
        "--min_support_signal",
        type=float,
        default=0.0,
        help="Refined mode only: require this minimum raw plus/minus signal within each peak (default: 0, disabled).",
    )
    parser_peaks.add_argument(
        "--support_plus_bigwig",
        default=None,
        help="Plus-strand raw signal bigWig used with --min_support_signal.",
    )
    parser_peaks.add_argument(
        "--support_minus_bigwig",
        default=None,
        help="Minus-strand raw signal bigWig used with --min_support_signal.",
    )
    parser_peaks.add_argument(
        "-v", "--verbose", action="store_true", help="Print progress messages"
    )
    parser_peaks.set_defaults(func=cmd_peaks)

    # =============================================================================

    # fdr (alias: fire_dragon)
    parser_fdr = subparsers.add_parser(
        "fdr",
        aliases=["fire_dragon"],
        help="Estimate empirical FDR from a probability bigWig and a candidate peak BED",
    )
    parser_fdr.add_argument(
        "-b", "--bigwig", required=True, help="Probability bigWig file"
    )
    parser_fdr.add_argument(
        "-t", "--peaks", required=True, help="Candidate peak BED file (optionally .gz)"
    )
    parser_fdr.add_argument(
        "--stat",
        choices=["max", "mean"],
        default="max",
        help="Summary statistic per peak (default: max)",
    )
    parser_fdr.add_argument(
        "--n_shuffle",
        type=int,
        default=1,
        help="Number of independent genome shuffles to average over (default: 1)",
    )
    parser_fdr.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for shuffling (default: 0)",
    )
    parser_fdr.add_argument(
        "--fdr_target",
        type=float,
        default=None,
        help="FDR target for reporting the score threshold; omit to skip (default: 0.05)",
    )
    parser_fdr.add_argument(
        "--n_thresholds",
        type=int,
        default=200,
        help="Number of evenly-spaced thresholds to evaluate (default: 200)",
    )
    parser_fdr.add_argument(
        "--output",
        default=None,
        help="Write TSV table of threshold/FDR/N_real/N_null to this path",
    )
    parser_fdr.add_argument(
        "--figure",
        default=None,
        help="Save FDR-vs-threshold plot to this path (e.g. fdr_curve.png)",
    )
    parser_fdr.add_argument(
        "--chroms",
        nargs="+",
        default=None,
        help="Chromosome whitelist (default: all in bigWig)",
    )
    parser_fdr.add_argument(
        "--mark_score",
        type=float,
        default=None,
        help="Annotate the FDR and recall at this score threshold on the figure",
    )
    parser_fdr.add_argument(
        "-v", "--verbose", action="store_true", help="Print per-chromosome progress"
    )
    parser_fdr.set_defaults(func=cmd_fdr)

    # =============================================================================

    # v2 (alias: burninate_v2)
    parser_v2 = subparsers.add_parser(
        "v2",
        aliases=["burninate_v2"],
        help="Run fast TROGDORv2 inference (unstranded TREs + PINTS-style +/- TSS & divergent BEDs)",
    )
    parser_v2.add_argument(
        "-M",
        "--model",
        required=True,
        type=str,
        help="Path to a TROGDORv2 checkpoint (.torch with sibling config.json, or a bundled v2 .torch file).",
    )
    parser_v2.add_argument(
        "--config",
        default=None,
        type=str,
        help="Optional explicit path to config.json (auto-detected beside --model or embedded in bundled .torch).",
    )
    parser_v2.add_argument(
        "-p",
        "--pl_bigwig",
        required=True,
        type=str,
        help="Plus-strand nascent RNA 3'-end coverage bigWig.",
    )
    parser_v2.add_argument(
        "-m",
        "--mn_bigwig",
        required=True,
        type=str,
        help="Minus-strand nascent RNA 3'-end coverage bigWig.",
    )
    parser_v2.add_argument(
        "-o",
        "--output",
        required=True,
        type=str,
        help="Output path prefix (writes <prefix>.tre.bed, <prefix>.tss_unidirectional.bed, <prefix>.tss_divergent.bed).",
    )
    parser_v2.add_argument(
        "--clade",
        default="mammal",
        type=str,
        help="Clade head for multi-clade models: 'mammal' (default; aliases: human, mouse) or 'invertebrate' (aliases: fly, worm, yeast, plant, nonmammal).",
    )
    parser_v2.add_argument(
        "-d", "--device", default="cuda", type=str, help="PyTorch device (default: cuda)."
    )
    parser_v2.add_argument(
        "--dtype",
        choices=["auto", "bf16", "fp32"],
        default="auto",
        help="Inference precision (default: auto = bf16 on supported CUDA GPUs, else fp32).",
    )
    parser_v2.add_argument(
        "--chunk_size",
        type=int,
        default=262144,
        help="Sliding-window chunk length in bp (default: 262144).",
    )
    parser_v2.add_argument(
        "--crop_size",
        type=int,
        default=196608,
        help="Interior scored crop length in bp per chunk (default: 196608 -> 32768 bp seam-free margin each side).",
    )
    parser_v2.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Chunks per GPU forward pass (default: 8). Reduce if OOM.",
    )
    parser_v2.add_argument(
        "--chroms",
        nargs="*",
        default=None,
        help="Optional chromosome whitelist (default: all shared chromosomes).",
    )
    parser_v2.add_argument(
        "--min_chrom_len",
        type=int,
        default=0,
        help="Skip contigs shorter than this length in bp (e.g. 100000).",
    )
    parser_v2.add_argument(
        "--library_size",
        type=float,
        default=None,
        help="Optional total read depth override (default: fast O(1) sum from bigWig headers).",
    )
    parser_v2.add_argument(
        "-s",
        "--threshold",
        type=float,
        default=0.5,
        help="Calibrated probability threshold for TRE & +/- TSS peak calling (default: 0.5).",
    )
    parser_v2.add_argument(
        "--min_dist_bp",
        type=int,
        default=160,
        help="Minimum center-to-center NMS separation in bp (default: 160).",
    )
    parser_v2.add_argument(
        "--smooth_bp",
        type=int,
        default=32,
        help="Boxcar smoothing width in bp before peak detection (default: 32).",
    )
    parser_v2.add_argument(
        "--boundary_frac",
        type=float,
        default=0.5,
        help="Peak boundary height fraction relative to local maximum (default: 0.5).",
    )
    parser_v2.add_argument(
        "--max_half_width_bp",
        type=int,
        default=None,
        help="Optional cap on peak half-width expansion in bp.",
    )
    parser_v2.add_argument(
        "--valley_merge_frac",
        type=float,
        default=1.0,
        help="Merge adjacent peaks within 2*min_dist_bp if valley stays above this fraction (default: 1.0, disabled).",
    )
    parser_v2.add_argument(
        "--max_divergent_dist_bp",
        type=int,
        default=300,
        help="Maximum summit-to-summit NFR distance in bp for PINTS divergent pairs (default: 300).",
    )
    parser_v2.add_argument(
        "--no_pints",
        action="store_true",
        help="Skip emitting PINTS-style +/- unidirectional and divergent-pair BEDs.",
    )
    parser_v2.add_argument(
        "--save_bigwig",
        action="store_true",
        help="Also write <prefix>.tre.prob.bw probability bigWig.",
    )
    parser_v2.add_argument(
        "--save_stranded_bigwigs",
        action="store_true",
        help="Also write <prefix>.plus.prob.bw and <prefix>.minus.prob.bw stranded probability bigWigs.",
    )
    parser_v2.add_argument(
        "--bw_min_score",
        type=float,
        default=0.05,
        help="Minimum probability written to optional bigWig outputs (default: 0.05).",
    )
    parser_v2.add_argument(
        "--gzip",
        action="store_true",
        help="Compress output BED files with bgzip (or gzip if bgzip unavailable).",
    )
    parser_v2.add_argument(
        "--compile",
        dest="compile_model",
        action="store_const",
        const=True,
        default="auto",
        help="Explicitly enable static torch.compile() on CUDA (enabled by default on Volta+ GPUs with persistent cache + fused Triton CheriBlock1D).",
    )
    parser_v2.add_argument(
        "--no_compile",
        dest="compile_model",
        action="store_const",
        const=False,
        help="Disable torch.compile() and run eager mode (still uses fused Triton CheriBlock1D on Volta+ CUDA).",
    )
    parser_v2.add_argument(
        "--compile_cache_dir",
        default=None,
        type=str,
        help="Persistent directory for PyTorch Inductor/Triton compile cache (default: $TORCHINDUCTOR_CACHE_DIR or ~/.cache/trogdor/torchinductor).",
    )
    parser_v2.add_argument(
        "--no_skip_empty",
        action="store_true",
        help="Disable lossless all-zero desert chunk skipping.",
    )
    parser_v2.add_argument(
        "--no_prefetch",
        action="store_true",
        help="Disable background chromosome bigWig prefetching.",
    )
    parser_v2.add_argument(
        "-v", "--verbose", action="store_true", help="Print progress and summary stats."
    )
    parser_v2.set_defaults(func=cmd_v2)

    # =============================================================================

    _ALIASES = {"burninate", "thatch", "consummate_vs", "fire_dragon", "burninate_v2"}
    subparsers._choices_actions = [
        a for a in subparsers._choices_actions if a.dest not in _ALIASES
    ]
    subparsers.metavar = "{pipeline,score,peaks,fdr,v2}"

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    cli()
