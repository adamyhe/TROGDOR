# TROGDOR

[![PyPI](https://img.shields.io/pypi/v/trogdor)](https://pypi.org/project/trogdor/) [![Tests](https://github.com/adamyhe/TROGDOR/actions/workflows/tests.yml/badge.svg)](https://github.com/adamyhe/TROGDOR/actions/workflows/tests.yml) [![Weights](https://img.shields.io/badge/%F0%9F%A4%97-Weights-yellow)](https://huggingface.co/adamyhe/TROGDOR) [![PyPI Downloads](https://static.pepy.tech/personalized-badge/trogdor?period=total&units=INTERNATIONAL_SYSTEM&left_color=BLACK&right_color=GREEN&left_text=downloads)](https://pepy.tech/projects/trogdor)

Transcription Run-On Grants Detection Of Regulatory elements (TROGDOR).

https://www.youtube.com/watch?v=90X5NJleYJQ

TROGDOR identifies transcription initiation regions (TIRs) from stranded nascent RNA sequencing data (GRO-seq, PRO-seq, ChRO-seq, mNET-seq, etc.). It uses a 1D U-Net model and a tiled image segmentation approach to achieve SOTA performance at predicting TIRs while maintaining computational efficiency.

## Installation

We recommend installing inside an isolated Python environment. With **uv** (fastest):

```bash
uv tool install trogdor
```

Or with pip inside a conda/venv environment:

```bash
pip install trogdor
```

Or install the latest development version directly from GitHub:

```bash
pip install git+https://github.com/adamyhe/TROGDOR.git
# or with uv:
uv tool install git+https://github.com/adamyhe/TROGDOR.git
```

## Usage

### TROGDOR v2 (`trogdor v2`)

`trogdor v2` runs the pan-eukaryotic `TROGDORv2` architecture (`CheriBlock1D` + dilated refinement + clade-specific heads + joint unstranded & stranded `+/-` TSS heads) at **4 bp resolution**, emitting both unstranded TRE peaks and PINTS-style strand-resolved `+/-` TSS and divergent-pair BEDs:

```bash
trogdor v2 \
    -M path/to/TROGDORv2_unified.torch \
    -p plus.bw -m minus.bw \
    -o results/mysample \
    --clade mammal --gzip -v
```

This writes:

| File | Format / Description |
| --- | --- |
| `mysample.tre.bed[.gz]` | Unstranded TRE calls (`chrom, start, end, name, score, ., summit_bp`) |
| `mysample.tss_unidirectional.bed[.gz]` | PINTS-style strand-resolved `+/-` TSS calls (`chrom, start, end, name, score, strand, summit_bp`) |
| `mysample.tss_divergent.bed[.gz]` | Divergent TSS pairs (`chrom, start, end, name, score, ., minus_summit, plus_summit, nfr_bp`) |

Optional `--save_bigwig` and `--save_stranded_bigwigs` also stream 4 bp probability bigWigs (`mysample.tre.prob.bw`, `mysample.{plus,minus}.prob.bw`).

- **Clade heads (`--clade`)**: Use `mammal` (default; aliases: `human`, `mouse`, `rat`) for mammalian data, or `invertebrate` (aliases: `fly`, `worm`, `yeast`, `plant`, `nonmammal`) for non-mammalian eukaryotes.
- **Fast inference defaults**: `chunk_size=262144 / crop_size=196608` (`32,768 bp` seam-free full receptive-field margin, `batch_size=8`), lossless empty-desert chunk skipping, background bigWig prefetching, fused Triton `CheriBlock1D` megakernel + static `torch.compile` with persistent cache (`~/.cache/trogdor/torchinductor`). Runs a full human genome (`hg38`) in ~2.2 min on an L40S (~1 min on H100) using `~0.67 GB` VRAM. Pass `--no_compile` to disable Inductor compilation.
- **Hardware compatibility**: `--dtype auto` enables native `bf16` on Ampere+ (`sm_80+`) and `fp32` on Volta/Turing/Pascal/CPU/MPS; Triton kernels automatically fall back to pure PyTorch on `< sm_70` (Pascal, under PyTorch ≤ 2.6) and CPU/MPS.
- **Research & benchmark details**: See [`docs/v2_research_log.md`](docs/v2_research_log.md).

### Quick start (TROGDOR v1)

Run the full pipeline with a single command:

```bash
trogdor pipeline -p plus.bw -m minus.bw -o mysample.peaks.bed.gz
```

This writes one output file:

| File                    | Description                            |
| ----------------------- | -------------------------------------- |
| `mysample.peaks.bed.gz` | Called TIR peak regions (bgzipped BED) |

The intermediate probability bigWig is written to a temporary file and deleted automatically.

**Inputs**: plus- and minus-strand bigWig files from a nascent RNA sequencing experiment. TROGDOR was trained on PRO/GRO-seq data, and has been vetted on data from GRO/PRO/ChRO/mNET-seq experiments. These files should represent coverage tracks of the 3' ends of reads/fragments (that is, the most recent nucleotide added by the polymerase), ideally in raw counts. The minus strand data can be stored as either positive or negative.

**GPU**: scoring uses a 1D U-Net model implemented in plain PyTorch and thus can be greatly accelerated by running on a CUDA-capable GPU (particularly Ampere or newer architectures that support bf16). Apple Silicon MPS (`-d mps`) should also work but has not been tested. Pass `-d cpu` to run on CPU (much slower). If CUDA is unavailable, the tool automatically falls back to MPS (if detected) or CPU. Inference uses a streaming pipeline: bigWig IO for the next chromosome runs in a background thread while the GPU processes the current one, and chunks are fed to the GPU via a DataLoader with `pin_memory` for async CPU→GPU transfer.

**Pretrained model**: downloaded automatically from [HuggingFace Hub](https://huggingface.co/adamyhe/TROGDOR) on first run and cached locally. To use a custom model, pass `-M /path/to/model.torch`.

### Key options

| Flag                 | Default | Description                                                             |
| -------------------- | ------- | ----------------------------------------------------------------------- |
| `-d / --device`      | `cuda`  | PyTorch device (`cuda`, `cpu`, `cuda:1`, …)                             |
| `-s / --min_score`   | `0.95`  | Minimum score threshold; bins below this are not reported               |
| `-b / --save_bigwig` | off     | Save the intermediate probability bigWig to this path (`pipeline` only) |
| `--chroms`           | all     | Score only specific chromosomes (e.g. `--chroms chr1 chr2`)             |
| `--num_workers`      | `0`     | DataLoader workers for chunk preprocessing (set to 1–4 on Linux/CUDA)   |
| `--dtype`            | `auto`  | Inference precision: `auto` (bf16 on CUDA where supported), `bf16`, `fp32` |
| `-v / --verbose`     | off     | Print progress messages                                                 |

bf16 is ~1.8x faster than fp32 on Ampere and newer GPUs, but its scores vary slightly between GPU generations (on one test chromosome, ~2.5–3% of bins near the 0.95 threshold changed side). Use `--dtype fp32` when results must be reproducible across GPUs, and generate any score tracks you plan to compare on the same class of GPU.

### Running steps separately

The pipeline can also be run as two separate steps — useful if you want to call peaks at multiple thresholds without re-scoring:

```bash
# Step 1: score (GPU recommended)
trogdor score -p plus.bw -m minus.bw -o mysample.prob0.9.bw -s 0.9

# Step 2: call peaks at different thresholds (CPU, fast)
trogdor peaks -i mysample.prob0.9.bw -o mysample.peaks0.9.bed.gz -s 0.9
trogdor peaks -i mysample.prob0.9.bw -o mysample.peaks0.95.bed.gz -s 0.95
trogdor peaks -i mysample.prob0.9.bw -o mysample.peaks0.99.bed.gz -s 0.99
```

The default `peaks` command preserves the original threshold-and-merge caller.
An experimental refined caller is available for benchmarking post-processing
choices without changing the model or default behavior:

```bash
trogdor peaks -i mysample.prob.bw -o mysample.refined.bed \
  --mode refined --min_score 0.95 --max_gap 32 --min_width 32
```

Refined output includes BED columns for the merged peak and the max-score
summit bin: `chrom`, `start`, `end`, `score`, `summit_start`, `summit_end`,
`summit_score`. `--min_support_signal` can optionally require raw plus/minus
coverage support when `--support_plus_bigwig` and `--support_minus_bigwig` are
provided.

### Empirical FDR estimation and `min_score` calibration

The `fdr` subcommand estimates the score threshold corresponding to a target empirical FDR from a probability bigWig and a ground truth peak set (e.g. ENCODE PLS/ELS or PRO-cap peaks for your cell type of interest). This can be useful for deciding what `min_score` threshold you should use (although the default `0.95` has worked well for me).

```bash
# Step 1: generate a dense score bigWig (report ALL values)
trogdor score -p plus.bw -m minus.bw -o mysample.prob.bw --min_score 0
# Step 2: calculate empirical FDR against a candidate set of "ground truth" peaks
trogdor fdr -b mysample.prob.bw -t candidate_peaks.bed.gz --fdr_target 0.05
```

**Strategy**: each candidate peak is summarised by its max (or mean) bigWig score. A null distribution is built by shuffling peak positions uniformly within chromosome bounds (preserving widths). FDR at threshold *t* is estimated as min(1, N\_null(*t*) / N\_real(*t*)), averaged over `--n_shuffle` independent shuffles. The score threshold at the target FDR is printed to stdout.

| Flag            | Default | Description                                              |
| --------------- | ------- | -------------------------------------------------------- |
| `-b / --bigwig` | —       | Probability bigWig (required)                            |
| `-t / --peaks`  | —       | Candidate peak BED (required)                            |
| `--stat`        | `max`   | Summary statistic per peak (`max` or `mean`)             |
| `--n_shuffle`   | `1`     | Independent genome shuffles to average the null over     |
| `--fdr_target`  | `0.05`  | Target FDR for reporting the score threshold             |
| `--output`      | off     | Write TSV table of threshold/FDR/N\_real/N\_null to path |
| `--figure`      | off     | Save FDR-vs-threshold plot to path                       |
| `--chroms`      | all     | Restrict to specific chromosomes                         |

## Development

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for installing from source, running
the tests, and retraining the model. Development uses
[uv](https://docs.astral.sh/uv/).
