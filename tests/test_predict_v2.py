"""Unit tests for production TROGDORv2 inference (`chiaroscuro.predict_v2`) and CLI (`trogdor v2`)."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from chiaroscuro.bigwig import chrom_sizes as bw_chrom_sizes, open_bigwig, write_intervals
from chiaroscuro.model_v2 import TROGDORv2
from chiaroscuro.predict_v2 import (
    bundle_checkpoint_v2,
    load_trogdor_v2,
    resolve_clade_head,
    run_pipeline_v2,
    score_chromosome_array_v2,
)


def _make_tiny_unified_model() -> tuple[TROGDORv2, dict]:
    cfg = {
        "task": "multitask",
        "input_mode": "basic",
        "output_stride": 4,
        "stem_channels": 16,
        "base_channels": 16,
        "inner_channels": [24],
        "dilations": [1, 2],
        "block_type": "cheri",
        "kernel_size": 7,
        "cheri_expansion": 2,
        "residual_scale": 0.15,
        "head_refine_dilations": [1, 2],
        "split_task_heads": True,
        "tile_bp": 512,
        "predict_summit": True,
        "stranded_heads": False,
        "joint_stranded_heads": True,
        "clade_heads": ["mammal", "invertebrate"],
    }
    model = TROGDORv2(
        in_channels=2,
        output_stride=4,
        stem_channels=16,
        base_channels=16,
        inner_channels=(24,),
        dilations=(1, 2),
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=2,
        residual_scale=0.15,
        head_refine_dilations=(1, 2),
        split_task_heads=True,
        tile_bp=512,
        predict_summit=True,
        joint_stranded_heads=True,
        clade_heads=("mammal", "invertebrate"),
        dropout=0.0,
    ).eval()
    return model, cfg


def test_skip_empty_is_mathematically_lossless():
    torch.manual_seed(0)
    model, _ = _make_tiny_unified_model()
    # 16,384 bp chromosome with signal ONLY in [2000, 2200) -> 3+ chunks are pure zeros
    x_raw = np.zeros((2, 16384), dtype=np.float32)
    x_raw[0, 2050:2150] = 12.0
    x_raw[1, 1980:2040] = 9.0

    p_skip = score_chromosome_array_v2(
        model,
        x_raw,
        "chr1",
        library_size=1e7,
        chunk_size=4096,
        crop_size=2048,
        batch_size=2,
        device="cpu",
        dtype="fp32",
        clade_head="mammal",
        return_stranded=True,
        skip_empty=True,
    )
    p_full = score_chromosome_array_v2(
        model,
        x_raw,
        "chr1",
        library_size=1e7,
        chunk_size=4096,
        crop_size=2048,
        batch_size=2,
        device="cpu",
        dtype="fp32",
        clade_head="mammal",
        return_stranded=True,
        skip_empty=False,
    )
    assert p_skip.n_chunks_total == 8
    assert p_skip.n_chunks_skipped >= 5
    assert p_full.n_chunks_skipped == 0
    np.testing.assert_allclose(p_skip.binary_probs, p_full.binary_probs, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(p_skip.summit_probs, p_full.summit_probs, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(p_skip.stranded_binary_probs, p_full.stranded_binary_probs, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(p_skip.stranded_summit_probs, p_full.stranded_summit_probs, atol=1e-5, rtol=1e-5)


def test_resolve_clade_head_aliases():
    model, _ = _make_tiny_unified_model()
    assert resolve_clade_head(model, "mammal") == "mammal"
    assert resolve_clade_head(model, "human") == "mammal"
    assert resolve_clade_head(model, "mouse") == "mammal"
    assert resolve_clade_head(model, "auto") == "mammal"
    assert resolve_clade_head(model, "invertebrate") == "invertebrate"
    assert resolve_clade_head(model, "fly") == "invertebrate"
    assert resolve_clade_head(model, "worm") == "invertebrate"
    assert resolve_clade_head(model, "yeast") == "invertebrate"
    assert resolve_clade_head(model, "plant") == "invertebrate"
    with pytest.raises(ValueError):
        resolve_clade_head(model, "martian")


def test_bundle_and_load_checkpoint_v2(tmp_path: Path):
    torch.manual_seed(1)
    model, cfg = _make_tiny_unified_model()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    raw_ckpt = raw_dir / "best.torch"
    (raw_dir / "config.json").write_text(json.dumps(cfg))
    torch.save(model.state_dict(), raw_ckpt)

    bundled = bundle_checkpoint_v2(raw_ckpt, tmp_path / "standalone" / "TROGDORv2.torch")
    # Load bundled file with NO sibling config.json
    m_raw, _, _ = load_trogdor_v2(raw_ckpt, device="cpu")
    m_bun, cfg_bun, _ = load_trogdor_v2(bundled, device="cpu")
    assert cfg_bun["clade_heads"] == ["mammal", "invertebrate"]

    x = torch.randn(1, 2, 2048)
    with torch.no_grad():
        o1 = m_raw(x, head="mammal")["binary_logits"]
        o2 = m_bun(x, head="mammal")["binary_logits"]
    torch.testing.assert_close(o1, o2)


def test_run_pipeline_v2_and_cli_end_to_end(tmp_path: Path, monkeypatch):
    torch.manual_seed(2)
    model, cfg = _make_tiny_unified_model()
    # Raise output biases slightly so threshold=0.01 produces real TRE & +/- peaks on synthetic data
    with torch.no_grad():
        for h in model.clade_head_modules.values():
            h.binary_head.bias.fill_(0.0)
            h.stranded_binary_head.bias.fill_(0.0)

    ckpt = tmp_path / "ckpt" / "best.torch"
    ckpt.parent.mkdir()
    (ckpt.parent / "config.json").write_text(json.dumps(cfg))
    torch.save(model.state_dict(), ckpt)

    chrom_sizes = {"chr1": 8192, "chr2": 8192}
    pl_bw = tmp_path / "in.pl.bw"
    mn_bw = tmp_path / "in.mn.bw"
    write_intervals(
        str(pl_bw),
        chrom_sizes,
        {"chr1": ([2040], [2100], [15.0]), "chr2": ([4040], [4100], [12.0])},
    )
    write_intervals(
        str(mn_bw),
        chrom_sizes,
        {"chr1": ([1960], [2020], [-14.0]), "chr2": ([3960], [4020], [-10.0])},
    )

    # 1. Direct Python API
    out_prefix = tmp_path / "out_py" / "sample"
    summary = run_pipeline_v2(
        ckpt,
        pl_bw,
        mn_bw,
        out_prefix,
        clade="human",
        chunk_size=4096,
        crop_size=2048,
        batch_size=2,
        device="cpu",
        dtype="fp32",
        threshold=0.01,
        save_bigwig=True,
        save_stranded_bigwigs=True,
        bw_min_score=0.01,
        gzip_beds=True,
        verbose=False,
    )
    assert summary["clade_head"] == "mammal"
    assert summary["n_chroms"] == 2
    assert summary["n_tre"] > 0
    assert summary["n_tss_plus"] + summary["n_tss_minus"] > 0
    for key in (
        "tre_bed",
        "tss_unidirectional_bed",
        "tss_divergent_bed",
        "tre_prob_bw",
        "plus_prob_bw",
        "minus_prob_bw",
    ):
        p = Path(summary["outputs"][key])
        assert p.exists(), f"Missing output {key}: {p}"
    # Verify gzipped BED is readable and formatted cleanly
    with gzip.open(summary["outputs"]["tre_bed"], "rt") as fh:
        first_line = fh.readline().strip().split("\t")
    assert len(first_line) == 7
    assert first_line[0] in ("chr1", "chr2")
    # Verify bigWig opens cleanly
    assert bw_chrom_sizes(open_bigwig(summary["outputs"]["tre_prob_bw"])) == chrom_sizes

    # 2. CLI entry point (`trogdor v2 ...`)
    from cli.main import cli

    cli_prefix = tmp_path / "out_cli" / "run.tre.bed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "trogdor",
            "v2",
            "-M",
            str(ckpt),
            "-p",
            str(pl_bw),
            "-m",
            str(mn_bw),
            "-o",
            str(cli_prefix),
            "--clade",
            "fly",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--chunk_size",
            "4096",
            "--crop_size",
            "2048",
            "--batch_size",
            "2",
            "-s",
            "0.01",
        ],
    )
    cli()
    assert (tmp_path / "out_cli" / "run.tre.bed").exists()
    assert (tmp_path / "out_cli" / "run.tss_unidirectional.bed").exists()
    assert (tmp_path / "out_cli" / "run.tss_divergent.bed").exists()


def test_flagship_unified_checkpoint_loads_if_present():
    ckpt = Path("models/pilot_unified_e3_mc/best.torch")
    if not ckpt.exists():
        pytest.skip("Flagship checkpoint not present")
    model, cfg, _ = load_trogdor_v2(ckpt, device="cpu")
    assert model.clade_heads == ("mammal", "invertebrate")
    assert model.joint_stranded_heads is True
    assert model.output_stride == 4
    assert cfg["block_type"] == "cheri"


def test_compile_defaults_and_inductor_cache_config(tmp_path: Path, monkeypatch):
    import os
    from chiaroscuro.predict_v2 import _configure_inductor_cache, _should_compile

    # CPU/MPS never compile under 'auto'
    assert _should_compile("auto", torch.device("cpu")) is False
    assert _should_compile(False, torch.device("cuda")) is False

    # Persistent Inductor cache configures env var + directory cleanly
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_FX_GRAPH_CACHE", raising=False)
    cdir = tmp_path / "inductor_cache"
    res = _configure_inductor_cache(cdir)
    assert res == cdir and cdir.is_dir()
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(cdir)
    assert os.environ["TORCHINDUCTOR_FX_GRAPH_CACHE"] == "1"

    # Ephemeral /tmp/torchinductor* from cluster modules should be overridden by persistent cache
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/tmp/torchinductor_testuser")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg_cache"))
    res2 = _configure_inductor_cache(None)
    assert res2 == tmp_path / "xdg_cache" / "trogdor" / "torchinductor"
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(res2)
