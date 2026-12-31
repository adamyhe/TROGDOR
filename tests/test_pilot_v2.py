"""Unit tests for the v2 pilot architecture (TROGDORv2), multi-task losses,
depth normalization, observability masking, and MultiSampleCapDataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from chiaroscuro.bigwig import write_intervals
from chiaroscuro.model_v2 import MultiTaskCapLoss, TROGDORv2, center_crop_1d
from chiaroscuro.pilot_dataset import (
    MultiSampleCapDataset,
    SampleEntry,
    binomial_downsample,
    build_observability_mask,
    build_summit_heatmap,
    bw_sum_data,
    load_manifest_entries,
    log1p_depth_normalize,
    make_input_features,
)


class TestTROGDORv2:
    def test_shapes_and_param_budget(self):
        model = TROGDORv2(output_stride=4, tile_bp=1024)
        # Parameter budget should be ~1.5-3.0M (much smaller than v0.1's 18M)
        assert 1_000_000 < model.num_parameters < 3_500_000
        # Receptive field should exceed 25 kb for elongation context
        assert model.receptive_field_bp > 25_000

        x = torch.randn(2, 2, 4096)
        out = model(x)
        assert out["binary_logits"].shape == (2, 1, 1024)
        assert out["profile_logits"].shape == (2, 2, 1024)
        assert out["tile_log_counts"].shape == (2, 2, 4)

    def test_binary_only_and_profile_only_modes(self):
        m_bin = TROGDORv2(output_stride=4, predict_binary=True, predict_profile=False)
        m_prof = TROGDORv2(output_stride=4, predict_binary=False, predict_profile=True)
        x = torch.randn(1, 2, 2048)
        ob = m_bin(x)
        op = m_prof(x)
        assert set(ob.keys()) == {"binary_logits"}
        assert set(op.keys()) == {"profile_logits", "tile_log_counts"}

    def test_groupnorm_batch_independence(self):
        """Unlike v0.1 BatchNorm, GroupNorm eval output is identical for B=1 vs B=4."""
        model = TROGDORv2(output_stride=4, dropout=0.0).eval()
        x = torch.randn(4, 2, 2048)
        with torch.no_grad():
            out_batch = model(x)["binary_logits"][0]
            out_single = model(x[:1])["binary_logits"][0]
        torch.testing.assert_close(out_batch, out_single, atol=1e-5, rtol=1e-5)

    def test_heads_stay_fp32_under_bf16_autocast(self):
        model = TROGDORv2(output_stride=4, dropout=0.0).eval()
        x = torch.randn(1, 2, 2048)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(x)
        for k, v in out.items():
            assert v.dtype == torch.float32, f"{k} was {v.dtype}"

    def test_multitask_loss_and_gradients(self):
        model = TROGDORv2(output_stride=4, tile_bp=512, dropout=0.0)
        criterion = MultiTaskCapLoss(tile_bins=128, pos_weight=2.0)

        x = torch.randn(2, 2, 4096)
        yb = torch.zeros(2, 1, 1024)
        yb[:, :, 400:410] = 1.0
        yp = torch.zeros(2, 2, 1024)
        yp[:, 0, 405] = 20.0
        yp[:, 1, 402] = 15.0
        ym = torch.ones(2, 1, 1024)
        tscale = torch.ones(2, 1, 1)

        out = model(x)
        loss, parts = criterion(out, yb, yp, ym, tscale, crop_bins=512)
        assert torch.isfinite(loss)
        assert all(k in parts for k in ("loss_binary", "loss_profile", "loss_count", "loss_total"))
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    def test_observability_mask_zeroes_masked_bins_in_loss(self):
        criterion = MultiTaskCapLoss(tile_bins=64, w_binary=1.0, w_profile=0.0, w_count=0.0)
        logits = torch.zeros(1, 1, 128)
        yb = torch.zeros(1, 1, 128)
        yb[0, 0, 10] = 1.0
        ym_all = torch.ones(1, 1, 128)
        ym_masked = torch.ones(1, 1, 128)
        ym_masked[0, 0, 10] = 0.0

        # Make the masked positive bin have huge wrong logit; masked loss should ignore it
        logits_bad = logits.clone()
        logits_bad[0, 0, 10] = -100.0
        l_clean, _ = criterion({"binary_logits": logits}, yb, y_mask=ym_masked)
        l_bad, _ = criterion({"binary_logits": logits_bad}, yb, y_mask=ym_masked)
        torch.testing.assert_close(l_clean, l_bad)

        # Unmasked loss should blow up
        l_unmasked, _ = criterion({"binary_logits": logits_bad}, yb, y_mask=ym_all)
        assert l_unmasked.item() > l_clean.item() + 0.5

    def test_profile_peaks_only_ignores_nonpeak_background_tiles(self):
        # 2 tiles of 64 bins: tile 0 has a peak + 20 reads; tile 1 has NO peak + 20 reads
        criterion = MultiTaskCapLoss(
            tile_bins=64, w_binary=0.0, w_profile=1.0, w_count=0.0, min_tile_counts=10.0, profile_peaks_only=True
        )
        yb = torch.zeros(1, 1, 128)
        yb[0, 0, 10:15] = 1.0  # peak in tile 0 only
        yp = torch.zeros(1, 2, 128)
        yp[0, 0, 12] = 20.0  # tile 0
        yp[0, 0, 80] = 20.0  # tile 1 (non-peak background)

        plog_a = torch.zeros(1, 2, 128)
        plog_b = plog_a.clone()
        plog_b[0, 0, 80] = 50.0  # drastic change in tile 1 only

        la, _ = criterion({"profile_logits": plog_a}, y_binary=yb, y_profile_raw=yp)
        lb, _ = criterion({"profile_logits": plog_b}, y_binary=yb, y_profile_raw=yp)
        torch.testing.assert_close(la, lb)  # tile 1 must be ignored by profile_peaks_only=True

    def test_enriched_rope_attention_summit_head_and_smoothed_shift_loss(self):
        model = TROGDORv2(
            in_channels=5,
            output_stride=4,
            stem_channels=32,
            base_channels=64,
            inner_channels=(64, 96, 128, 128),
            dilations=(1, 2, 4),
            tile_bp=512,
            predict_binary=True,
            predict_profile=True,
            predict_summit=True,
            attn_layers=2,
            attn_heads=8,
            dropout=0.0,
        )
        x = torch.randn(2, 5, 4096)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model(x)
        assert out["binary_logits"].shape == (2, 1, 1024)
        assert out["summit_logits"].shape == (2, 1, 1024)
        assert out["profile_logits"].shape == (2, 2, 1024)
        for k, v in out.items():
            assert v.dtype == torch.float32, f"{k} was {v.dtype}"

        criterion = MultiTaskCapLoss(
            tile_bins=128,
            w_binary=5.0,
            w_summit=10.0,
            w_profile=1.0,
            w_count=0.5,
            profile_smooth_sigma=2.0,
            profile_random_shift=True,
        ).train()
        yb = torch.zeros(2, 1, 1024)
        yb[:, :, 400:420] = 1.0
        ys = torch.zeros(2, 1, 1024)
        ys[:, :, 410] = 1.0
        yp = torch.zeros(2, 2, 1024)
        yp[:, 0, 410] = 25.0
        ym = torch.ones(2, 1, 1024)
        tscale = torch.ones(2, 1, 1)
        loss, parts = criterion(out, yb, yp, ym, tscale, crop_bins=512, y_summit=ys)
        assert torch.isfinite(loss)
        assert "loss_summit" in parts and "loss_profile" in parts
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    def test_enriched_features_and_summit_heatmap(self):
        x_raw = np.zeros((2, 8192), dtype=np.float32)
        x_raw[0, 4000:4020] = 10.0
        x_raw[1, 3980:4000] = -8.0
        feat_lo = make_input_features(x_raw, library_size=1e7, input_mode="enriched")
        feat_hi = make_input_features(x_raw * 10.0, library_size=1e8, input_mode="enriched")
        assert feat_lo.shape == (5, 8192)
        # Channels 0..3 are depth-scale invariant; channel 4 encodes log10(depth / 1e7)
        np.testing.assert_allclose(feat_lo[:4], feat_hi[:4], atol=1e-5)
        assert feat_lo[4, 0] == pytest.approx(0.0)
        assert feat_hi[4, 0] == pytest.approx(1.0)
        assert feat_lo[3, 4010] > 0.0  # local contrast positive at peak

        # Summit heatmap peaks at 1.0 at exact max-profile bin regardless of BED width
        yb_narrow = np.zeros((1, 256), dtype=np.float32)
        yb_narrow[0, 98:103] = 1.0
        yb_wide = np.zeros((1, 256), dtype=np.float32)
        yb_wide[0, 80:130] = 1.0
        yp = np.zeros((2, 256), dtype=np.float32)
        yp[0, 100] = 20.0
        h_narrow = build_summit_heatmap(yb_narrow, yp, output_stride=4, sigma_bp=24.0)
        h_wide = build_summit_heatmap(yb_wide, yp, output_stride=4, sigma_bp=24.0)
        assert h_narrow[0, 100] == pytest.approx(1.0)
        np.testing.assert_allclose(h_narrow, h_wide, atol=1e-6)  # width-invariant!


class TestTransformsAndMasking:
    def test_log1p_depth_normalize_properties(self):
        x = np.array([[0.0, 1.0, 10.0, 100.0], [0.0, -5.0, 0.0, 50.0]], dtype=np.float32)
        # Depth-invariant: doubling reads AND doubling library size gives identical output
        n1 = log1p_depth_normalize(x, library_size=1e7)
        n2 = log1p_depth_normalize(x * 2.0, library_size=2e7)
        np.testing.assert_allclose(n1, n2, atol=1e-6)
        assert n1[0, 0] == 0.0
        assert n1[0, 3] > n1[0, 2] > n1[0, 1] > 0.0  # monotonic, no saturation
        assert n1[1, 1] > 0.0  # negative values abs()'d

    def test_binomial_downsample_reduces_depth(self):
        rng = np.random.default_rng(0)
        x = np.zeros((2, 10000), dtype=np.float32)
        x[0, :1000] = 10.0
        x[1, :1000] = 10.0
        thinned, eff_depth = binomial_downsample(
            x, usable_reads=100_000_000.0, min_depth=5_000_000.0, max_depth=20_000_000.0, rng=rng
        )
        assert 5_000_000.0 <= eff_depth <= 20_000_000.0
        assert thinned.sum() < x.sum()
        assert thinned.sum() > 0

    def test_observability_mask(self):
        # 2 peaks: peak 1 at bin 50 (bp 200) has input reads; peak 2 at bin 500 (bp 2000) has 0 reads
        x_raw = np.zeros((2, 4096), dtype=np.float32)
        x_raw[0, 210:220] = 3.0  # reads near peak 1
        y_bin = np.zeros((1, 1024), dtype=np.float32)
        y_bin[0, 50:55] = 1.0
        y_bin[0, 500:505] = 1.0
        mask = build_observability_mask(x_raw, y_bin, output_stride=4, radius_bp=500, min_obs_reads=1.0)
        assert np.all(mask[0, 50:55] == 1.0)  # observable positive kept
        assert np.all(mask[0, 500:505] == 0.0)  # unobservable positive masked
        assert np.all(mask[0, 700:800] == 1.0)  # negative bins always kept


class TestMultiSampleCapDataset:
    def _make_synthetic_entry(self, tmp_path: Path) -> SampleEntry:
        chrom_sizes = {"chr1": 16384}
        in_pl = tmp_path / "in.pl.bw"
        in_mn = tmp_path / "in.mn.bw"
        tg_pl = tmp_path / "tg.pl.bw"
        tg_mn = tmp_path / "tg.mn.bw"
        bed = tmp_path / "peaks.bed"

        write_intervals(str(in_pl), chrom_sizes, {"chr1": ([4040], [4060], [5.0])})
        write_intervals(str(in_mn), chrom_sizes, {"chr1": ([3980], [4000], [4.0])})
        # Target minus strand intentionally stored NEGATIVE (as in procap-atlas)
        write_intervals(str(tg_pl), chrom_sizes, {"chr1": ([4000], [4004], [10.0])})
        write_intervals(str(tg_mn), chrom_sizes, {"chr1": ([3992], [3996], [-8.0])})
        bed.write_text("chr1\t3990\t4010\n")

        return SampleEntry(
            condition_id="syn::cond1",
            clade="mammal",
            organism="H. sapiens",
            biosample="K562",
            protocol="PRO-seq",
            split="train",
            usable_reads=10_000_000.0,
            input_pl_bw=str(in_pl),
            input_mn_bw=str(in_mn),
            target_id="SYN1",
            target_pl_bw=str(tg_pl),
            target_mn_bw=str(tg_mn),
            target_peaks_bed=str(bed),
            target_total_reads=10_000_000.0,
            shared_chroms=chrom_sizes,
        )

    def test_dataset_handles_negative_target_and_rc_strand_swap(self, tmp_path: Path):
        entry = self._make_synthetic_entry(tmp_path)

        # Deterministic forward read (no RC, no downsampling)
        ds_fwd = MultiSampleCapDataset(
            [entry],
            window_size=4096,
            output_stride=4,
            mode="val",
            val_windows_per_condition=4,
            pos_frac=1.0,
            hard_neg_frac=0.0,
            seed=0,
        )
        # Force exact window [2048, 6144) covering peak at 3990..4010
        ds_fwd._val_plan = [(0, "chr1", 2048)]
        item = ds_fwd[0]
        assert item["x"].shape == (2, 4096)
        assert item["y_binary"].shape == (1, 1024)
        assert item["y_profile"].shape == (2, 1024)
        assert item["y_mask"].shape == (1, 1024)
        # Minus-strand target must be nonnegative (abs() applied!)
        assert (item["y_profile"] >= 0).all()
        assert item["y_profile"][0].sum().item() == pytest.approx(40.0)
        assert item["y_profile"][1].sum().item() == pytest.approx(32.0)
        assert item["y_binary"].sum().item() > 0
        assert (item["y_mask"] == 1.0).all()  # input reads present near peak

        # Force RC flip in train mode and verify strands swap on BOTH x and y_profile
        ds_rc = MultiSampleCapDataset(
            [entry],
            window_size=4096,
            output_stride=4,
            mode="train",
            steps_per_epoch=4,
            pos_frac=1.0,
            hard_neg_frac=0.0,
            rc_prob=1.0,
            downsample_prob=0.0,
        )
        # Monkeypatch window sampling to fixed [2048, 6144)
        ds_rc._sample_window_coords = lambda idx, rng: ("chr1", 2048)
        item_rc = ds_rc[0]
        assert item_rc["y_profile"][0].sum().item() == pytest.approx(32.0)  # old minus -> new plus
        assert item_rc["y_profile"][1].sum().item() == pytest.approx(40.0)  # old plus -> new minus
        torch.testing.assert_close(item_rc["x"][0], torch.flip(item["x"][1], dims=[0]))
        torch.testing.assert_close(item_rc["y_binary"], torch.flip(item["y_binary"], dims=[1]))

    @pytest.mark.integration
    def test_real_manifest_smoke(self):
        manifest = Path("data/dbnascent_cap_manifest.tsv")
        if not manifest.exists():
            pytest.skip("Manifest not generated")
        entries = load_manifest_entries(manifest, splits=("val",), clades=("mammal",), window_size=65536)
        assert len(entries) >= 2
        ds = MultiSampleCapDataset(entries[:2], window_size=65536, output_stride=4, mode="val", val_windows_per_condition=2)
        item = ds[0]
        assert item["x"].shape == (2, 65536)
        assert item["y_profile"].shape == (2, 16384)
        assert (item["y_profile"] >= 0).all()
        assert torch.isfinite(item["x"]).all()


class TestBenchmarkHarness:
    def test_overlap_summit_caller_and_v2_scoring(self, tmp_path: Path):
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "benchmark_v2_vs_pydreg", Path("scripts/benchmark/benchmark_v2_vs_pydreg.py")
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Nested subject intervals handled safely
        qs = np.array([10, 50, 200], dtype=np.int64)
        qe = np.array([20, 60, 210], dtype=np.int64)
        ss = np.array([0, 15, 100], dtype=np.int64)
        se = np.array([100, 30, 120], dtype=np.int64)
        assert mod.count_overlaps(qs, qe, ss, se) == 2

        # Summit peak caller recovers sharp peak at exact summit bin
        scores = np.zeros(1000, dtype=np.float32)
        scores[200:220] = 0.8
        scores[210] = 0.99
        s, e, sc, summits = mod.call_summit_peaks_1d(scores, output_stride=4, min_score=0.1)
        assert len(summits) == 1
        assert abs(int(summits[0]) - (210 * 4 + 2)) <= 8
        assert sc[0] == pytest.approx(0.99)

        # Adjacent distinct peaks separated by a deep valley never overlap or steal scores/summits
        # even when max_half_width_bp > min_dist_bp
        two_pk = np.zeros(1000, dtype=np.float32)
        two_pk[200:240] = 0.95
        two_pk[220] = 0.99
        two_pk[240:260] = 0.20  # deep valley
        two_pk[260:300] = 0.50
        two_pk[285] = 0.55  # 65 bins = 260 bp away (> 250 bp min_dist, < 300 bp max_hw)
        s2, e2, sc2, sum2 = mod.call_summit_peaks_1d(
            two_pk,
            output_stride=4,
            min_score=0.05,
            min_dist_bp=250,
            max_half_width_bp=300,
            valley_merge_frac=0.75,
        )
        assert len(sum2) == 2
        assert e2[0] <= s2[1]  # strictly non-overlapping
        assert sc2[0] == pytest.approx(0.99)
        assert sc2[1] == pytest.approx(0.55)  # never steals 0.99 from neighbor
        assert abs(int(sum2[1]) - int(sum2[0])) >= 200

        # Saturated broad plateau with tiny ripple merges into 1 peak (no double-counting)
        plat = np.zeros(1000, dtype=np.float32)
        plat[200:320] = 0.96
        plat[220] = 0.99
        plat[290] = 0.98
        sp, ep, scp, sump = mod.call_summit_peaks_1d(
            plat,
            output_stride=4,
            min_score=0.05,
            min_dist_bp=250,
            max_half_width_bp=300,
            valley_merge_frac=0.75,
        )
        assert len(sump) == 1
        assert scp[0] == pytest.approx(0.99)

        # End-to-end score_chromosome_v2 on a synthetic bigWig
        chrom_sizes = {"chr1": 8192}
        pl_bw = tmp_path / "pl.bw"
        mn_bw = tmp_path / "mn.bw"
        write_intervals(str(pl_bw), chrom_sizes, {"chr1": ([2000], [2020], [5.0])})
        write_intervals(str(mn_bw), chrom_sizes, {"chr1": ([1960], [1980], [4.0])})
        from chiaroscuro.bigwig import open_bigwig

        model = TROGDORv2(output_stride=4, tile_bp=512, dropout=0.0).eval()
        b_probs, p_counts = mod.score_chromosome_v2(
            model,
            open_bigwig(str(pl_bw)),
            open_bigwig(str(mn_bw)),
            "chr1",
            8192,
            library_size=1e7,
            chunk_size=4096,
            crop_size=2048,
            batch_size=2,
            device=torch.device("cpu"),
            use_bf16=False,
        )
        assert b_probs.shape == (2048,)
        assert p_counts.shape == (2, 2048)
        assert np.all((b_probs >= 0.0) & (b_probs <= 1.0))
        assert np.all(p_counts >= 0.0)


def test_cheri_block_muon_and_translation_invariance():
    m_res = TROGDORv2(output_stride=4, block_type="res", kernel_size=5, predict_summit=True, dropout=0.0)
    m_cheri = TROGDORv2(
        output_stride=4,
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=2,
        predict_summit=True,
        dropout=0.0,
    )
    # CheriBlock1D (expansion=2) uses ~30% fewer params than dense ResBlock1D
    assert m_cheri.num_parameters < m_res.num_parameters

    # Muon param split covers every trainable parameter with no duplicates
    muon_p, adam_p = m_cheri.muon_param_groups()
    assert len(muon_p) > 0 and len(adam_p) > 0
    assert all(p.ndim == 2 for p in muon_p)
    all_ids = [id(p) for p in muon_p] + [id(p) for p in adam_p]
    expected_ids = [id(p) for p in m_cheri.parameters() if p.requires_grad]
    assert len(all_ids) == len(set(all_ids)) == len(expected_ids)
    assert set(all_ids) == set(expected_ids)

    # Small model forward + Muon/AdamW step + strict invariance to distant signal outside RF
    small = TROGDORv2(
        output_stride=4,
        stem_channels=16,
        base_channels=16,
        inner_channels=(24,),
        dilations=(1, 2),
        kernel_size=7,
        block_type="cheri",
        cheri_expansion=2,
        tile_bp=512,
        predict_summit=True,
        dropout=0.0,
    ).eval()
    # RF is < 400 bp, so modifying positions [0:512] must not change center [1536:2560]
    x1 = torch.randn(1, 2, 4096)
    x2 = x1.clone()
    x2[:, :, :512] += 50.0  # huge perturbation far outside receptive field
    with torch.no_grad():
        o1 = small(x1)["binary_logits"][:, :, 384:640]
        o2 = small(x2)["binary_logits"][:, :, 384:640]
    torch.testing.assert_close(o1, o2, atol=1e-5, rtol=1e-5)

    # Verify Muon + AdamW optimization step runs cleanly
    small.train()
    mp, ap = small.muon_param_groups()
    opt_m = torch.optim.Muon(mp, lr=0.02, weight_decay=0.03)
    opt_a = torch.optim.AdamW(ap, lr=1e-3)
    out = small(x1)
    loss = out["binary_logits"].square().mean() + out["summit_logits"].square().mean()
    loss.backward()
    opt_m.step()
    opt_a.step()


def test_cheri_refine_split_heads_and_high_res_strides():
    # 1. Pre-head dilated refinement + split task adapters
    m_ref = TROGDORv2(
        output_stride=4,
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=3,
        head_refine_dilations=(1, 2, 4),
        split_task_heads=True,
        predict_summit=True,
        dropout=0.0,
    )
    assert m_ref.out_norm is None
    assert m_ref.binary_adapter is not None and m_ref.profile_adapter is not None
    x = torch.randn(2, 2, 4096)
    out = m_ref(x)
    assert out["binary_logits"].shape == (2, 1, 1024)
    assert out["summit_logits"].shape == (2, 1, 1024)
    assert out["profile_logits"].shape == (2, 2, 1024)
    assert out["tile_log_counts"].shape == (2, 2, 4)
    loss = sum(v.square().mean() for v in out.values())
    loss.backward()
    # Every trainable parameter must receive a gradient (DDP safety!)
    for name, p in m_ref.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing gradient on {name}"

    # 2. High-resolution stride=2 and stride=1 with matched ~49 kb receptive field
    m_s2 = TROGDORv2(
        output_stride=2,
        stem_channels=32,
        base_channels=48,
        inner_channels=(64, 96, 128, 160),
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=3,
        predict_summit=True,
        dropout=0.0,
    )
    m_s1 = TROGDORv2(
        output_stride=1,
        stem_channels=32,
        base_channels=32,
        inner_channels=(48, 64, 96, 128, 160),
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=3,
        predict_summit=True,
        dropout=0.0,
    )
    assert 48_000 <= m_s2.receptive_field_bp <= 52_000
    assert 48_000 <= m_s1.receptive_field_bp <= 52_000
    o2 = m_s2(torch.randn(1, 2, 2048))
    o1 = m_s1(torch.randn(1, 2, 2048))
    assert o2["binary_logits"].shape == (1, 1, 1024)
    assert o2["profile_logits"].shape == (1, 2, 1024)
    assert o2["tile_log_counts"].shape == (1, 2, 2)
    assert o1["binary_logits"].shape == (1, 1, 2048)
    assert o1["profile_logits"].shape == (1, 2, 2048)
    assert o1["tile_log_counts"].shape == (1, 2, 2)


def test_stranded_heads_and_pints_caller():
    import importlib.util
    from chiaroscuro.pilot_dataset import build_observability_mask, build_stranded_targets

    # 1. Stranded target construction separates divergent '-' (left) and '+' (right)
    #    and keeps unidirectional '+' peak strictly on channel 0.
    n_bins = 512
    y_bin_u = np.zeros((1, n_bins), dtype=np.float32)
    y_prof = np.zeros((2, n_bins), dtype=np.float32)
    # Divergent element [100, 160): '-' at 112, '+' at 148
    y_bin_u[0, 100:160] = 1.0
    y_prof[1, 112] = 20.0
    y_prof[0, 148] = 25.0
    # Unidirectional '+' element [300, 340): '+' only at 320
    y_bin_u[0, 300:340] = 1.0
    y_prof[0, 320] = 18.0

    yb_s, ys_s = build_stranded_targets(y_bin_u, y_prof, output_stride=4, sigma_bp=24.0)
    assert yb_s.shape == (2, n_bins) and ys_s.shape == (2, n_bins)
    assert int(np.argmax(ys_s[1, 100:160])) + 100 == 112
    assert int(np.argmax(ys_s[0, 100:160])) + 100 == 148
    assert yb_s[0, 300:340].sum() > 0 and yb_s[1, 300:340].sum() == 0
    assert ys_s[1, 300:340].max() == 0.0

    # Observability mask handles 2-channel stranded y_binary cleanly
    x_raw = np.ones((2, n_bins * 4), dtype=np.float32)
    ym = build_observability_mask(x_raw, yb_s, output_stride=4)
    assert ym.shape == (1, n_bins) and (ym == 1.0).all()

    # 2. Model + MultiTaskCapLoss with stranded_heads=True
    model = TROGDORv2(
        output_stride=4,
        stem_channels=16,
        base_channels=16,
        inner_channels=(24,),
        dilations=(1, 2),
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=2,
        head_refine_dilations=(1, 2),
        split_task_heads=True,
        tile_bp=512,
        predict_summit=True,
        stranded_heads=True,
        dropout=0.0,
    )
    x = torch.randn(2, 2, 2048)
    out = model(x)
    assert out["binary_logits"].shape == (2, 2, 512)
    assert out["summit_logits"].shape == (2, 2, 512)
    crit = MultiTaskCapLoss(tile_bins=128, w_binary=5.0, w_summit=10.0, w_profile=1.0, w_count=0.5)
    loss, parts = crit(
        out,
        y_binary=torch.from_numpy(yb_s).unsqueeze(0).expand(2, -1, -1),
        y_profile_raw=torch.from_numpy(y_prof).unsqueeze(0).expand(2, -1, -1),
        y_mask=torch.from_numpy(ym).unsqueeze(0).expand(2, -1, -1),
        target_scale=torch.ones(2, 1, 1),
        crop_bins=256,
        y_summit=torch.from_numpy(ys_s).unsqueeze(0).expand(2, -1, -1),
    )
    assert torch.isfinite(loss) and "loss_binary" in parts and "loss_summit" in parts
    loss.backward()

    # 3. PINTS-style caller detects 2 unidirectional (+) + 1 (-) and pairs the divergent locus
    spec = importlib.util.spec_from_file_location(
        "benchmark_v2_vs_pydreg", Path("scripts/benchmark/benchmark_v2_vs_pydreg.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    uni, div = mod.call_pints_peaks_1d(yb_s, output_stride=4, summit_probs_2ch=ys_s, threshold=0.5)
    assert len(uni) == 3
    assert len(div) == 1
    d_st, d_en, d_sc, m_sm, p_sm, nfr = div[0]
    assert abs(m_sm - (112 * 4 + 2)) <= 8
    assert abs(p_sm - (148 * 4 + 2)) <= 8
    assert 120 <= nfr <= 165


def test_unified_clade_heads_and_joint_stranded(tmp_path: Path):
    import importlib.util
    from chiaroscuro.bigwig import open_bigwig
    from chiaroscuro.pilot_dataset import build_stranded_targets

    spec = importlib.util.spec_from_file_location(
        "benchmark_v2_vs_pydreg", Path("scripts/benchmark/benchmark_v2_vs_pydreg.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # 1. Unified multi-clade + joint stranded model
    model = TROGDORv2(
        output_stride=4,
        stem_channels=16,
        base_channels=16,
        inner_channels=(24,),
        dilations=(1, 2),
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=2,
        head_refine_dilations=(1, 2),
        split_task_heads=True,
        tile_bp=512,
        predict_summit=True,
        joint_stranded_heads=True,
        clade_heads=("mammal", "invertebrate"),
        dropout=0.0,
    )
    assert model.clade_heads == ("mammal", "invertebrate")
    assert model.joint_stranded_heads is True

    # Muon param groups cover every trainable parameter across all clade heads
    mp, ap = model.muon_param_groups()
    all_ids = [id(p) for p in mp] + [id(p) for p in ap]
    expected_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(all_ids) == len(set(all_ids)) == len(expected_ids)

    # Mixed-clade forward + full loss backward
    x = torch.randn(2, 2, 2048)
    out_mixed = model(x, clades=["mammal", "invertebrate"])
    assert out_mixed["binary_logits"].shape == (2, 1, 512)
    assert out_mixed["summit_logits"].shape == (2, 1, 512)
    assert out_mixed["stranded_binary_logits"].shape == (2, 2, 512)
    assert out_mixed["stranded_summit_logits"].shape == (2, 2, 512)
    assert out_mixed["profile_logits"].shape == (2, 2, 512)
    assert out_mixed["tile_log_counts"].shape == (2, 2, 4)

    y_bin_u = np.zeros((1, 512), dtype=np.float32)
    y_prof = np.zeros((2, 512), dtype=np.float32)
    y_bin_u[0, 200:260] = 1.0
    y_prof[1, 212] = 20.0
    y_prof[0, 248] = 25.0
    yb_s, ys_s = build_stranded_targets(y_bin_u, y_prof, output_stride=4, sigma_bp=24.0)

    crit = MultiTaskCapLoss(
        tile_bins=128,
        w_binary=5.0,
        w_summit=5.0,
        w_stranded_binary=2.5,
        w_stranded_summit=5.0,
        w_profile=1.0,
        w_count=0.5,
    )
    loss, parts = crit(
        out_mixed,
        y_binary=torch.from_numpy(y_bin_u).unsqueeze(0).expand(2, -1, -1),
        y_profile_raw=torch.from_numpy(y_prof).unsqueeze(0).expand(2, -1, -1),
        y_mask=torch.ones(2, 1, 512),
        target_scale=torch.ones(2, 1, 1),
        crop_bins=256,
        y_summit=torch.from_numpy(y_bin_u).unsqueeze(0).expand(2, -1, -1),
        y_stranded_binary=torch.from_numpy(yb_s).unsqueeze(0).expand(2, -1, -1),
        y_stranded_summit=torch.from_numpy(ys_s).unsqueeze(0).expand(2, -1, -1),
    )
    for key in ("loss_binary", "loss_summit", "loss_str_bin", "loss_str_sum", "loss_profile", "loss_count"):
        assert key in parts, f"Missing {key} in loss breakdown"
    assert torch.isfinite(loss)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name} (mixed batch)"

    # Single-clade training batch still touches absent clade head for DDP safety
    model.zero_grad()
    out_single = model(x, clades=["mammal", "mammal"])
    sum(v.square().mean() for v in out_single.values()).backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad on {name} (single-clade DDP check)"

    # Explicit head inference produces distinct outputs per clade head & resolve_clade_head works
    model.eval()
    with torch.no_grad():
        om = model(x, head="mammal")["binary_logits"]
        oi = model(x, head="invertebrate")["binary_logits"]
    assert not torch.allclose(om, oi)
    assert mod.resolve_clade_head(model, "mammal", "auto") == "mammal"
    assert mod.resolve_clade_head(model, "invertebrate", "auto") == "invertebrate"
    assert mod.resolve_clade_head(model, "fungi", "auto") == "invertebrate"
    assert mod.resolve_clade_head(model, "fungi", "mammal") == "mammal"

    # 2. Single-clade joint_stranded_heads model (no clade_heads) + forward accepts/ignores clades
    m_mam = TROGDORv2(
        output_stride=4,
        stem_channels=16,
        base_channels=16,
        inner_channels=(24,),
        dilations=(1, 2),
        block_type="cheri",
        kernel_size=7,
        cheri_expansion=2,
        head_refine_dilations=(1, 2),
        split_task_heads=True,
        tile_bp=512,
        predict_summit=True,
        joint_stranded_heads=True,
        dropout=0.0,
    )
    o_mam = m_mam(x, clades=["mammal", "mammal"])
    assert o_mam["binary_logits"].shape == (2, 1, 512)
    assert o_mam["stranded_binary_logits"].shape == (2, 2, 512)
    assert mod.resolve_clade_head(m_mam, "mammal", "auto") is None

    # 3. End-to-end score_chromosome_v2 with return_joint_stranded=True + clade_head
    chrom_sizes = {"chr1": 8192}
    pl_bw = tmp_path / "pl.bw"
    mn_bw = tmp_path / "mn.bw"
    write_intervals(str(pl_bw), chrom_sizes, {"chr1": ([2000], [2020], [5.0])})
    write_intervals(str(mn_bw), chrom_sizes, {"chr1": ([1960], [1980], [4.0])})
    b_p, p_c, s_p, sb_p, ss_p = mod.score_chromosome_v2(
        model,
        open_bigwig(str(pl_bw)),
        open_bigwig(str(mn_bw)),
        "chr1",
        8192,
        library_size=1e7,
        chunk_size=4096,
        crop_size=2048,
        batch_size=2,
        device=torch.device("cpu"),
        use_bf16=False,
        return_summit=True,
        return_joint_stranded=True,
        clade_head="mammal",
    )
    assert b_p.shape == (2048,) and s_p.shape == (2048,)
    assert sb_p.shape == (2, 2048) and ss_p.shape == (2, 2048)
    assert np.all((sb_p >= 0.0) & (sb_p <= 1.0))

    # 4. Dataset joint_stranded_heads + RC strand swap + clade key
    helper = TestMultiSampleCapDataset()
    ds_dir = tmp_path / "ds"
    ds_dir.mkdir(exist_ok=True)
    entry = helper._make_synthetic_entry(ds_dir)
    ds_j = MultiSampleCapDataset(
        [entry],
        window_size=4096,
        output_stride=4,
        mode="val",
        val_windows_per_condition=2,
        pos_frac=1.0,
        hard_neg_frac=0.0,
        joint_stranded_heads=True,
        seed=0,
    )
    ds_j._val_plan = [(0, "chr1", 2048)]
    item = ds_j[0]
    assert item["clade"] == "mammal"
    assert item["y_binary"].shape == (1, 1024)
    assert item["y_summit"].shape == (1, 1024)
    assert item["y_stranded_binary"].shape == (2, 1024)
    assert item["y_stranded_summit"].shape == (2, 1024)

    ds_j_rc = MultiSampleCapDataset(
        [entry],
        window_size=4096,
        output_stride=4,
        mode="train",
        steps_per_epoch=2,
        pos_frac=1.0,
        hard_neg_frac=0.0,
        rc_prob=1.0,
        downsample_prob=0.0,
        joint_stranded_heads=True,
    )
    ds_j_rc._sample_window_coords = lambda idx, rng: ("chr1", 2048)
    item_rc = ds_j_rc[0]
    torch.testing.assert_close(item_rc["y_stranded_binary"][0], torch.flip(item["y_stranded_binary"][1], dims=[0]))
    torch.testing.assert_close(item_rc["y_stranded_binary"][1], torch.flip(item["y_stranded_binary"][0], dims=[0]))
    torch.testing.assert_close(item_rc["y_stranded_summit"][0], torch.flip(item["y_stranded_summit"][1], dims=[0]))
    torch.testing.assert_close(item_rc["y_stranded_summit"][1], torch.flip(item["y_stranded_summit"][0], dims=[0]))

    # 5. Backward compatibility with existing saved checkpoints if present
    for ckpt in (
        Path("models/pilot_s3ref_e2_mammal/best.torch"),
        Path("models/pilot_cheri_s3_refine/best.torch"),
    ):
        if ckpt.exists():
            loaded, _cfg = mod.load_v2_checkpoint(ckpt, torch.device("cpu"))
            assert loaded.clade_heads == ()
            assert loaded.joint_stranded_heads is False


def test_estimate_library_size_spike_robust(tmp_path: Path):
    """Spike-robust library_size stays accurate on clean tracks, rejects 1-bp/chrM jackpots, and is scale-invariant."""
    from chiaroscuro.predict_v2 import estimate_library_size

    chrom_sizes = {"chr1": 2_000_000, "chrM": 16_500}
    # 1,000 realistic 10-bp active sites distributed evenly across chr1 (~10 reads each = 100,000 nuclear reads)
    pos_s = list(range(1_000, 1_999_000, 2_000))
    pos_e = [p + 10 for p in pos_s]
    pos_v = [10.0] * len(pos_s)
    # Plus 500 minus-strand sites (~50,000 reads, stored negative)
    neg_s = list(range(1_500, 1_999_500, 4_000))
    neg_e = [p + 10 for p in neg_s]
    neg_v = [-10.0] * len(neg_s)

    clean_pl = tmp_path / "clean_pl.bw"
    clean_mn = tmp_path / "clean_mn.bw"
    write_intervals(str(clean_pl), chrom_sizes, {"chr1": (pos_s, pos_e, pos_v)})
    write_intervals(str(clean_mn), chrom_sizes, {"chr1": (neg_s, neg_e, neg_v)})

    expected = 100.0 * (len(pos_s) + len(neg_s))
    raw_clean = estimate_library_size(clean_pl, clean_mn, robust=False)
    rob_clean = estimate_library_size(clean_pl, clean_mn, robust=True)
    assert abs(raw_clean - expected) < 1.0
    assert abs(rob_clean - raw_clean) / raw_clean < 0.02

    # Inject a massive single-bp PCR jackpot (400,000 reads) on chr1 + 200,000 reads on chrM
    spiked_pl = tmp_path / "spiked_pl.bw"
    spiked_mn = tmp_path / "spiked_mn.bw"
    write_intervals(
        str(spiked_pl),
        chrom_sizes,
        {
            "chr1": (pos_s + [500_500], pos_e + [500_501], pos_v + [400_000.0]),
            "chrM": ([1_000], [1_200], [1_000.0]),
        },
    )
    write_intervals(str(spiked_mn), chrom_sizes, {"chr1": (neg_s, neg_e, neg_v)})

    raw_spiked = estimate_library_size(spiked_pl, spiked_mn, robust=False)
    rob_spiked = estimate_library_size(spiked_pl, spiked_mn, robust=True)
    assert raw_spiked > 4.5 * raw_clean  # raw header sum blown up ~5x
    assert abs(rob_spiked - raw_clean) / raw_clean < 0.05  # robust stays within 5% of true nuclear depth

    # Scale invariance: multiplying counts by 7.5x scales robust estimate by exact 7.5x
    scaled_pl = tmp_path / "scaled_pl.bw"
    scaled_mn = tmp_path / "scaled_mn.bw"
    write_intervals(
        str(scaled_pl),
        chrom_sizes,
        {
            "chr1": (pos_s + [500_500], pos_e + [500_501], [v * 7.5 for v in pos_v] + [400_000.0 * 7.5]),
            "chrM": ([1_000], [1_200], [1_000.0 * 7.5]),
        },
    )
    write_intervals(str(scaled_mn), chrom_sizes, {"chr1": (neg_s, neg_e, [v * 7.5 for v in neg_v])})
    rob_scaled = estimate_library_size(scaled_pl, scaled_mn, robust=True)
    assert abs(rob_scaled / rob_spiked - 7.5) < 1e-4






