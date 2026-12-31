#!/usr/bin/env python3
"""Pilot training script for TROGDORv2 on DBNascent -> 5'-cap pairs.

Supports single-GPU/CPU execution and multi-GPU DDP via ``torchrun``, with
step- and epoch-level Weights & Biases tracking.

Head-to-head task ablations on identical splits:
  --task binary     Calibrated binary initiation head only
  --task profile    Stranded 5'-cap profile + tile-count heads only
  --task multitask  Joint calibrated binary + stranded 5'-cap heads (default)

Examples
--------
Single GPU:
    .venv/bin/python scripts/train/train_pilot.py \
        --manifest data/dbnascent_cap_manifest.tsv \
        --task multitask --output_dir models/pilot_multitask

Multi-GPU DDP (e.g. 4 GPUs on one node via torchrun):
    .venv/bin/python -m torch.distributed.run --standalone --nproc_per_node=4 \
        scripts/train/train_pilot.py \
        --manifest data/dbnascent_cap_manifest.tsv \
        --task multitask --output_dir models/pilot_multitask \
        --wandb_group pilot_v2 --wandb_tags multitask mammal
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from chiaroscuro.metrics import binary_auprc, binary_auroc
from chiaroscuro.model_v2 import MultiTaskCapLoss, TROGDORv2, center_crop_1d
from chiaroscuro.pilot_dataset import MultiSampleCapDataset, input_channels_for_mode, load_manifest_entries


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/dbnascent_cap_manifest.tsv"))
    p.add_argument("--output_dir", type=Path, default=Path("models/pilot_v2"))
    p.add_argument("--task", choices=["multitask", "binary", "profile"], default="multitask")
    p.add_argument("--train_splits", nargs="+", default=["train"])
    p.add_argument("--val_splits", nargs="+", default=["val"])
    p.add_argument("--clades", nargs="+", default=["mammal"])
    p.add_argument("--exclude_protocols", nargs="*", default=[])
    p.add_argument("--exclude_chroms", nargs="*", default=["chr8", "chr9"])
    p.add_argument("--extra_train_splits", nargs="*", default=[], help="Optional extra splits to append to train (e.g. nonmammal).")
    p.add_argument("--extra_train_clades", nargs="*", default=[], help="Optional clades for --extra_train_splits (e.g. invertebrate).")
    p.add_argument("--extra_train_exclude_biosamples", nargs="*", default=[], help="Optional 'Organism:biosample' entries to hold out from extra train splits.")
    p.add_argument("--extra_train_exclude_chroms", nargs="*", default=[], help="Optional chroms to hold out from extra train splits (e.g. chr2R chrI).")
    p.add_argument("--window_size", type=int, default=65536)
    p.add_argument("--crop_size", type=int, default=32768)
    p.add_argument("--output_stride", type=int, default=4)
    p.add_argument("--tile_bp", type=int, default=1024)
    p.add_argument(
        "--steps_per_epoch",
        type=int,
        default=2048,
        help="Total training windows per epoch across all DDP ranks (default: 2048).",
    )
    p.add_argument("--val_windows_per_condition", type=int, default=64)
    p.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Per-rank batch size (global batch size = batch_size * world_size).",
    )
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw", help="Optimizer ('muon' uses Muon for 2D linear weights + AdamW for rest).")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--muon_lr", type=float, default=0.02, help="LR for Muon 2D linear weights when --optimizer muon.")
    p.add_argument("--muon_wd", type=float, default=0.03, help="Weight decay for Muon when --optimizer muon.")
    p.add_argument("--lr_schedule", choices=["cosine", "wsd"], default="cosine", help="LR schedule: 'cosine' or 'wsd' (warmup-stable-decay).")
    p.add_argument("--wsd_decay_frac", type=float, default=0.25, help="Fraction of steps for final cosine decay in WSD schedule.")
    p.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps (effective global batch = batch_size * world_size * grad_accum).")
    p.add_argument("--warmup_steps", type=int, default=200)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--pos_weight", type=float, default=1.0)
    p.add_argument("--w_binary", type=float, default=1.0)
    p.add_argument("--predict_summit", action="store_true", help="Enable width-invariant CenterNet summit heatmap head.")
    p.add_argument("--stranded_heads", action="store_true", help="Emit strand-resolved 2-channel (+/-) binary and summit heads for PINTS-style TSS calling.")
    p.add_argument("--joint_stranded_heads", action="store_true", help="Keep unstranded 1-ch TRE heads AND add auxiliary 2-ch (+/-) TSS binary & summit heads for PINTS-style output.")
    p.add_argument("--w_stranded_binary", type=float, default=2.5, help="Loss weight for joint auxiliary stranded binary head.")
    p.add_argument("--w_stranded_summit", type=float, default=5.0, help="Loss weight for joint auxiliary stranded summit head.")
    p.add_argument("--clade_heads", nargs="*", default=[], help="Optional Enformer/Borzoi-style per-clade thin heads (e.g. mammal invertebrate).")
    p.add_argument("--w_summit", type=float, default=0.0, help="Loss weight for CenterNet summit heatmap BCE.")
    p.add_argument("--summit_sigma_bp", type=float, default=24.0, help="Gaussian sigma in bp for summit heatmap target.")
    p.add_argument("--w_profile", type=float, default=1.0)
    p.add_argument("--w_count", type=float, default=0.5)
    p.add_argument(
        "--min_tile_counts",
        type=float,
        default=10.0,
        help="Minimum raw 5'-cap reads in a 1 kb tile for profile KL supervision (default: 10).",
    )
    p.add_argument(
        "--profile_all_tiles",
        action="store_true",
        help="Supervise profile KL on all tiles >= min_tile_counts instead of peak-overlapping tiles only.",
    )
    p.add_argument(
        "--profile_smooth_sigma_bp",
        type=float,
        default=0.0,
        help="Optional Gaussian smoothing sigma in bp applied to raw 5'-cap targets before profile KL (default: 0).",
    )
    p.add_argument(
        "--profile_random_shift",
        action="store_true",
        help="Randomize 1 kb tile phase every training step for shift-invariant profile KL.",
    )
    p.add_argument("--input_mode", choices=["basic", "enriched"], default="basic")
    p.add_argument("--biosample_temp", type=float, default=0.0, help="Biosample sampling exponent (0=uniform, 0.5=sqrt).")
    p.add_argument("--downsample_prob", type=float, default=0.5)
    p.add_argument("--min_sim_depth", type=float, default=5_000_000.0)
    p.add_argument("--max_sim_depth", type=float, default=100_000_000.0)
    p.add_argument("--blur_prob", type=float, default=0.0, help="Probability of mild 3'-end Gaussian blur augmentation.")
    p.add_argument("--max_blur_sigma_bp", type=float, default=10.0)
    p.add_argument("--stem_channels", type=int, default=32)
    p.add_argument("--base_channels", type=int, default=64)
    p.add_argument("--inner_channels", nargs="+", type=int, default=[96, 128, 160])
    p.add_argument("--dilations", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32, 64, 128])
    p.add_argument("--block_type", choices=["res", "cheri"], default="res", help="Residual block type ('res' or ConvNeXt/Cherimoya 'cheri').")
    p.add_argument("--kernel_size", type=int, default=None, help="Conv kernel size (default: 5 for 'res', 7 for 'cheri').")
    p.add_argument("--cheri_expansion", type=int, default=2, help="MLP channel expansion factor inside CheriBlock1D.")
    p.add_argument("--residual_scale", type=float, default=0.15, help="Initial LayerScale residual multiplier inside CheriBlock1D.")
    p.add_argument("--head_refine_dilations", nargs="*", type=int, default=[], help="Optional dilated refinement blocks at output_stride before heads (e.g. 1 2 4).")
    p.add_argument("--split_task_heads", action="store_true", help="Add dedicated Cheri/Res adapters separating binary vs summit/profile heads.")
    p.add_argument("--attn_layers", type=int, default=0, help="Number of RoPE Transformer blocks in bottleneck.")
    p.add_argument("--attn_heads", type=int, default=8)
    p.add_argument("--ema_decay", type=float, default=0.0, help="Model EMA decay (e.g. 0.995; 0 disables).")
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_bf16", action="store_true")
    p.add_argument("--seed", type=int, default=42)

    # Logging & Weights & Biases
    p.add_argument("--log_every", type=int, default=20, help="Log train metrics every N optimizer steps.")
    p.add_argument("--wandb_project", default="TROGDOR-v2", help="W&B project name.")
    p.add_argument("--wandb_entity", default=None, help="Optional W&B entity/team.")
    p.add_argument("--wandb_group", default=None, help="Optional W&B run group (e.g. for ablations).")
    p.add_argument("--wandb_tags", nargs="*", default=[], help="Optional W&B tags.")
    p.add_argument(
        "--wandb_mode",
        choices=["online", "offline", "disabled"],
        default="online",
        help="W&B mode (default: online; use 'offline' on compute nodes without internet).",
    )
    p.add_argument("--no_wandb", action="store_true", help="Alias for --wandb_mode disabled.")
    p.add_argument("--run_name", default=None, help="W&B run name (default: output_dir basename).")
    return p.parse_args()


def setup_distributed(device_arg: str) -> tuple[bool, int, int, int, torch.device]:
    """Initialize DDP if launched via ``torchrun`` (WORLD_SIZE > 1).

    Returns ``(is_ddp, rank, local_rank, world_size, device)``.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_ddp = world_size > 1

    if is_ddp:
        if device_arg.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
            backend = "nccl"
        else:
            device = torch.device("cpu")
            backend = "gloo"
        dist.init_process_group(backend=backend)
    else:
        device = torch.device(device_arg)

    return is_ddp, rank, local_rank, world_size, device


def _pearson_1d(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else float("nan")


def _all_reduce_dict(stats: dict[str, float], device: torch.device, is_ddp: bool, world_size: int) -> dict[str, float]:
    """Average a dict of scalar floats across DDP ranks."""
    if not is_ddp or not stats:
        return stats
    keys = sorted(stats.keys())
    tensor = torch.tensor([stats[k] for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    tensor /= world_size
    return {k: float(v) for k, v in zip(keys, tensor.tolist())}


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    criterion: MultiTaskCapLoss,
    loader: DataLoader,
    crop_bins: int,
    tile_bins: int,
    output_stride: int,
    device: torch.device,
    use_bf16: bool,
    is_ddp: bool,
    rank: int,
    world_size: int,
) -> dict[str, float]:
    """Run distributed validation and compute exact global metrics on rank 0."""
    model.eval()
    loss_sum = 0.0
    n_batches = 0

    bin_probs_all = []
    bin_labels_all = []
    prof_corrs: list[float] = []
    summit_errs_bp = []
    pred_lc_all = []
    true_lc_all = []

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        yb = batch["y_binary"].to(device, non_blocking=True)
        ys = batch["y_summit"].to(device, non_blocking=True)
        ysb = batch["y_stranded_binary"].to(device, non_blocking=True) if "y_stranded_binary" in batch else None
        yss = batch["y_stranded_summit"].to(device, non_blocking=True) if "y_stranded_summit" in batch else None
        yp = batch["y_profile"].to(device, non_blocking=True)
        ym = batch["y_mask"].to(device, non_blocking=True)
        tscale = batch["target_scale"].to(device, non_blocking=True)
        clades = batch.get("clade")

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            outputs = model(x, clades=clades) if clades is not None else model(x)
            loss, _ = criterion(
                outputs,
                yb,
                yp,
                ym,
                tscale,
                crop_bins=crop_bins,
                y_summit=ys,
                y_stranded_binary=ysb,
                y_stranded_summit=yss,
            )

        loss_sum += float(loss.item())
        n_batches += 1

        ym_c = center_crop_1d(ym, crop_bins)

        if "binary_logits" in outputs:
            probs = torch.sigmoid(center_crop_1d(outputs["binary_logits"], crop_bins))
            yb_c = center_crop_1d(yb, crop_bins)
            keep = ym_c.expand_as(probs) > 0.5
            if keep.any():
                bin_probs_all.append(probs[keep].cpu().numpy().astype(np.float32))
                bin_labels_all.append(yb_c[keep].cpu().numpy().astype(np.uint8))

        if "profile_logits" in outputs:
            plog = center_crop_1d(outputs["profile_logits"], crop_bins)
            yp_c = center_crop_1d(yp, crop_bins)
            B, C, L = yp_c.shape
            n_tiles = L // tile_bins
            plog_t = plog.reshape(B, C, n_tiles, tile_bins)
            yp_t = yp_c.reshape(B, C, n_tiles, tile_bins)
            ym_t = ym_c.reshape(B, 1, n_tiles, tile_bins).mean(dim=-1)
            tile_valid = (ym_t >= 0.99).expand(B, C, n_tiles)
            tcounts = yp_t.sum(dim=-1)

            if "tile_log_counts" in outputs:
                pred_lc = center_crop_1d(outputs["tile_log_counts"], n_tiles)
                true_lc = torch.log1p(tcounts * tscale)
                if tile_valid.any():
                    pred_lc_all.append(pred_lc[tile_valid].cpu().numpy().astype(np.float32))
                    true_lc_all.append(true_lc[tile_valid].cpu().numpy().astype(np.float32))

            yb_c_p = center_crop_1d(yb, crop_bins).max(dim=1, keepdim=True).values
            has_peak = (yb_c_p.reshape(B, 1, n_tiles, tile_bins).max(dim=-1).values > 0.5).expand(
                B, C, n_tiles
            )
            active = tile_valid & has_peak & (tcounts >= criterion.min_tile_counts)
            if active.any():
                p_pred = torch.softmax(plog_t[active], dim=-1).cpu().numpy()
                p_true = (yp_t[active] / tcounts[active].unsqueeze(-1)).cpu().numpy()
                pred_arg = p_pred.argmax(axis=-1)
                true_arg = p_true.argmax(axis=-1)
                summit_errs_bp.append((np.abs(pred_arg - true_arg) * output_stride).astype(np.int32))
                for pp, pt in zip(p_pred, p_true):
                    r = _pearson_1d(pp, pt)
                    if not math.isnan(r):
                        prof_corrs.append(r)

    local_payload = {
        "loss_sum": loss_sum,
        "n_batches": n_batches,
        "bin_probs": np.concatenate(bin_probs_all) if bin_probs_all else np.zeros(0, dtype=np.float32),
        "bin_labels": np.concatenate(bin_labels_all) if bin_labels_all else np.zeros(0, dtype=np.uint8),
        "pred_lc": np.concatenate(pred_lc_all) if pred_lc_all else np.zeros(0, dtype=np.float32),
        "true_lc": np.concatenate(true_lc_all) if true_lc_all else np.zeros(0, dtype=np.float32),
        "prof_corrs": prof_corrs,
        "summit_errs": np.concatenate(summit_errs_bp) if summit_errs_bp else np.zeros(0, dtype=np.int32),
    }

    if is_ddp:
        gathered = [None] * world_size if rank == 0 else None
        dist.gather_object(local_payload, gathered, dst=0)
        if rank != 0:
            return {}
        payloads = gathered
    else:
        payloads = [local_payload]

    tot_loss = sum(p["loss_sum"] for p in payloads)
    tot_batches = sum(p["n_batches"] for p in payloads)
    metrics: dict[str, float] = {"val_loss": tot_loss / max(tot_batches, 1)}

    all_probs = [p["bin_probs"] for p in payloads if len(p["bin_probs"])]
    all_labels = [p["bin_labels"] for p in payloads if len(p["bin_labels"])]
    if all_probs:
        p_cat = torch.from_numpy(np.concatenate(all_probs))
        y_cat = torch.from_numpy(np.concatenate(all_labels)).long()
        if y_cat.sum() > 0:
            metrics["val_auprc"] = float(binary_auprc(p_cat, y_cat).item())
            metrics["val_auroc"] = float(binary_auroc(p_cat, y_cat).item())

    all_plc = [p["pred_lc"] for p in payloads if len(p["pred_lc"])]
    all_tlc = [p["true_lc"] for p in payloads if len(p["true_lc"])]
    if all_plc:
        metrics["val_count_r"] = _pearson_1d(np.concatenate(all_plc), np.concatenate(all_tlc))

    all_pcorrs = [r for p in payloads for r in p["prof_corrs"]]
    if all_pcorrs:
        metrics["val_prof_r"] = float(np.mean(all_pcorrs))

    all_errs = [p["summit_errs"] for p in payloads if len(p["summit_errs"])]
    if all_errs:
        metrics["val_summit_med_bp"] = float(np.median(np.concatenate(all_errs)))

    return metrics


def main() -> None:
    args = parse_args()
    is_ddp, rank, local_rank, world_size, device = setup_distributed(args.device)
    is_main = rank == 0
    wandb_mode = "disabled" if args.no_wandb else args.wandb_mode
    run = None

    try:
        # Distinct RNG seed per rank for data/dropout; identical model init via seed + DDP broadcast
        torch.manual_seed(args.seed)
        np.random.seed(args.seed + rank)

        use_bf16 = (not args.no_bf16) and (device.type == "cuda") and torch.cuda.is_bf16_supported()
        crop_bins = args.crop_size // args.output_stride
        tile_bins = args.tile_bp // args.output_stride

        train_entries = load_manifest_entries(
            args.manifest,
            splits=args.train_splits,
            clades=args.clades,
            exclude_protocols=args.exclude_protocols,
            exclude_chroms=args.exclude_chroms,
            window_size=args.window_size,
        )
        if args.extra_train_splits:
            extra_entries = load_manifest_entries(
                args.manifest,
                splits=args.extra_train_splits,
                clades=args.extra_train_clades or None,
                exclude_org_biosamples=args.extra_train_exclude_biosamples or None,
                exclude_protocols=args.exclude_protocols,
                exclude_chroms=args.extra_train_exclude_chroms,
                window_size=args.window_size,
            )
            seen_cids = {e.condition_id for e in train_entries}
            train_entries.extend(e for e in extra_entries if e.condition_id not in seen_cids)
        val_entries = load_manifest_entries(
            args.manifest,
            splits=args.val_splits,
            clades=args.clades,
            exclude_protocols=args.exclude_protocols,
            exclude_chroms=args.exclude_chroms,
            window_size=args.window_size,
        )

        # Divide total steps_per_epoch evenly across ranks so global epoch budget is constant
        steps_per_rank = max(args.batch_size, int(math.ceil(args.steps_per_epoch / world_size)))

        train_ds = MultiSampleCapDataset(
            train_entries,
            window_size=args.window_size,
            output_stride=args.output_stride,
            mode="train",
            steps_per_epoch=steps_per_rank,
            biosample_temp=args.biosample_temp,
            downsample_prob=args.downsample_prob,
            min_sim_depth=args.min_sim_depth,
            max_sim_depth=args.max_sim_depth,
            input_mode=args.input_mode,
            blur_prob=args.blur_prob,
            max_blur_sigma_bp=args.max_blur_sigma_bp,
            summit_sigma_bp=args.summit_sigma_bp,
            stranded_heads=args.stranded_heads,
            joint_stranded_heads=args.joint_stranded_heads,
            seed=args.seed + rank,
        )
        val_ds = MultiSampleCapDataset(
            val_entries,
            window_size=args.window_size,
            output_stride=args.output_stride,
            mode="val",
            val_windows_per_condition=args.val_windows_per_condition,
            input_mode=args.input_mode,
            summit_sigma_bp=args.summit_sigma_bp,
            stranded_heads=args.stranded_heads,
            joint_stranded_heads=args.joint_stranded_heads,
            seed=args.seed + 1000,
        )

        pin = device.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin,
            drop_last=True,
        )
        val_sampler = (
            DistributedSampler(val_ds, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False)
            if is_ddp
            else None
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            sampler=val_sampler,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin,
        )

        predict_binary = args.task in ("multitask", "binary")
        predict_profile = args.task in ("multitask", "profile")
        predict_summit = bool(args.predict_summit or args.w_summit > 0.0)
        in_ch = input_channels_for_mode(args.input_mode)

        kernel_size = args.kernel_size if args.kernel_size is not None else (7 if args.block_type == "cheri" else 5)
        args.kernel_size = kernel_size

        raw_model = TROGDORv2(
            in_channels=in_ch,
            output_stride=args.output_stride,
            stem_channels=args.stem_channels,
            base_channels=args.base_channels,
            inner_channels=tuple(args.inner_channels),
            dilations=tuple(args.dilations),
            kernel_size=kernel_size,
            block_type=args.block_type,
            cheri_expansion=args.cheri_expansion,
            residual_scale=args.residual_scale,
            head_refine_dilations=tuple(args.head_refine_dilations),
            split_task_heads=args.split_task_heads,
            tile_bp=args.tile_bp,
            predict_binary=predict_binary,
            predict_profile=predict_profile,
            predict_summit=predict_summit,
            stranded_heads=args.stranded_heads,
            joint_stranded_heads=args.joint_stranded_heads,
            clade_heads=tuple(args.clade_heads),
            attn_layers=args.attn_layers,
            attn_heads=args.attn_heads,
            dropout=args.dropout,
        ).to(device)

        ema_model = None
        if args.ema_decay > 0.0:
            ema_model = copy.deepcopy(raw_model).eval()
            for p in ema_model.parameters():
                p.requires_grad_(False)

        model: torch.nn.Module = (
            DDP(raw_model, device_ids=[local_rank] if device.type == "cuda" else None)
            if is_ddp
            else raw_model
        )

        prof_sigma_bins = args.profile_smooth_sigma_bp / float(args.output_stride) if args.profile_smooth_sigma_bp > 0 else 0.0
        criterion = MultiTaskCapLoss(
            tile_bins=tile_bins,
            pos_weight=args.pos_weight,
            w_binary=args.w_binary if predict_binary else 0.0,
            w_summit=args.w_summit if predict_summit else 0.0,
            w_stranded_binary=args.w_stranded_binary if args.joint_stranded_heads else 0.0,
            w_stranded_summit=args.w_stranded_summit if args.joint_stranded_heads else 0.0,
            w_profile=args.w_profile if predict_profile else 0.0,
            w_count=args.w_count if predict_profile else 0.0,
            min_tile_counts=args.min_tile_counts,
            profile_peaks_only=not args.profile_all_tiles,
            profile_smooth_sigma=prof_sigma_bins,
            profile_random_shift=args.profile_random_shift,
        )

        grad_accum = max(1, int(args.grad_accum))
        opt_steps_per_epoch = max(1, len(train_loader) // grad_accum)
        total_steps = max(1, args.epochs * opt_steps_per_epoch)
        warmup = min(args.warmup_steps, max(1, total_steps // 10))

        def _make_sched(opt: torch.optim.Optimizer):
            if args.lr_schedule == "wsd":
                decay_steps = max(1, int(round(total_steps * float(args.wsd_decay_frac))))
                stable_steps = max(0, total_steps - warmup - decay_steps)
                scheds = [
                    torch.optim.lr_scheduler.LinearLR(
                        opt, start_factor=1e-4, end_factor=1.0, total_iters=warmup
                    )
                ]
                milestones = [warmup]
                if stable_steps > 0:
                    scheds.append(
                        torch.optim.lr_scheduler.ConstantLR(
                            opt, factor=1.0, total_iters=stable_steps
                        )
                    )
                    milestones.append(warmup + stable_steps)
                scheds.append(
                    torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=max(1, total_steps - milestones[-1]), eta_min=1e-6
                    )
                )
                return torch.optim.lr_scheduler.SequentialLR(
                    opt, schedulers=scheds, milestones=milestones
                )
            return torch.optim.lr_scheduler.SequentialLR(
                opt,
                schedulers=[
                    torch.optim.lr_scheduler.LinearLR(
                        opt, start_factor=1e-4, end_factor=1.0, total_iters=warmup
                    ),
                    torch.optim.lr_scheduler.CosineAnnealingLR(
                        opt, T_max=max(1, total_steps - warmup), eta_min=1e-6
                    ),
                ],
                milestones=[warmup],
            )

        optimizers: list[torch.optim.Optimizer] = []
        if args.optimizer == "muon":
            muon_params, adam_params = raw_model.muon_param_groups()
            if muon_params:
                optimizers.append(
                    torch.optim.Muon(muon_params, lr=args.muon_lr, weight_decay=args.muon_wd)
                )
            if adam_params:
                optimizers.append(
                    torch.optim.AdamW(adam_params, lr=args.lr, weight_decay=args.weight_decay)
                )
        else:
            optimizers.append(
                torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
            )
        schedulers = [_make_sched(opt) for opt in optimizers]
        optimizer = optimizers[-1]  # primary AdamW lr reference for logging

        if is_main:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            cfg = {
                **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "world_size": world_size,
                "global_batch_size": args.batch_size * world_size * grad_accum,
                "num_parameters": raw_model.num_parameters,
                "receptive_field_bp": raw_model.receptive_field_bp,
                "n_train_conditions": len(train_entries),
                "n_val_conditions": len(val_entries),
                "train_biosamples": sorted({f"{e.organism}:{e.biosample}" for e in train_entries}),
                "val_biosamples": sorted({f"{e.organism}:{e.biosample}" for e in val_entries}),
            }
            (args.output_dir / "config.json").write_text(json.dumps(cfg, indent=2))
            print(
                f"TROGDORv2 ({args.task}): {raw_model.num_parameters:,} params | "
                f"RF ~{raw_model.receptive_field_bp:,} bp | stride={args.output_stride} bp | "
                f"train={len(train_entries)} conds, val={len(val_entries)} conds | "
                f"world_size={world_size} (global_bs={args.batch_size * world_size}) | "
                f"device={device} | bf16={use_bf16} | wandb={wandb_mode}",
                flush=True,
            )

            if wandb_mode != "disabled":
                import wandb

                run = wandb.init(
                    project=args.wandb_project,
                    entity=args.wandb_entity,
                    group=args.wandb_group,
                    tags=args.wandb_tags or None,
                    name=args.run_name or args.output_dir.name,
                    mode=wandb_mode,
                    dir=str(args.output_dir),
                    config=cfg,
                )

        if is_ddp:
            dist.barrier()

        log_path = args.output_dir / "train_log.tsv"
        best_score = -float("inf")
        global_step = 0

        for epoch in range(1, args.epochs + 1):
            model.train()
            criterion.train()
            t0 = time.time()
            t_log = t0
            tr_totals: dict[str, float] = {}
            win_totals: dict[str, float] = {}
            win_steps = 0
            n_steps = 0

            for opt in optimizers:
                opt.zero_grad(set_to_none=True)
            accum_idx = 0
            for batch in train_loader:
                x = batch["x"].to(device, non_blocking=True)
                yb = batch["y_binary"].to(device, non_blocking=True)
                ys = batch["y_summit"].to(device, non_blocking=True)
                ysb = batch["y_stranded_binary"].to(device, non_blocking=True) if "y_stranded_binary" in batch else None
                yss = batch["y_stranded_summit"].to(device, non_blocking=True) if "y_stranded_summit" in batch else None
                yp = batch["y_profile"].to(device, non_blocking=True)
                ym = batch["y_mask"].to(device, non_blocking=True)
                tscale = batch["target_scale"].to(device, non_blocking=True)
                clades = batch.get("clade")

                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    outputs = model(x, clades=clades) if (args.clade_heads and clades is not None) else model(x)
                    loss, parts = criterion(
                        outputs,
                        yb,
                        yp,
                        ym,
                        tscale,
                        crop_bins=crop_bins,
                        y_summit=ys,
                        y_stranded_binary=ysb,
                        y_stranded_summit=yss,
                    )

                (loss / float(grad_accum)).backward()
                accum_idx += 1

                for k, v in parts.items():
                    tr_totals[k] = tr_totals.get(k, 0.0) + v
                    win_totals[k] = win_totals.get(k, 0.0) + v
                n_steps += 1

                if accum_idx < grad_accum:
                    continue
                accum_idx = 0

                if args.grad_clip > 0:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
                else:
                    grad_norm = 0.0
                for opt, sched in zip(optimizers, schedulers):
                    opt.step()
                    sched.step()
                    opt.zero_grad(set_to_none=True)
                if ema_model is not None:
                    # Ramp EMA decay smoothly during early steps so initial weights don't dominate
                    decay = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
                    with torch.no_grad():
                        for pe, pm in zip(ema_model.parameters(), raw_model.parameters()):
                            pe.mul_(decay).add_(pm, alpha=1.0 - decay)
                        for be, bm in zip(ema_model.buffers(), raw_model.buffers()):
                            be.copy_(bm)

                win_totals["grad_norm"] = win_totals.get("grad_norm", 0.0) + grad_norm
                win_steps += 1
                global_step += 1

                if args.log_every > 0 and global_step % args.log_every == 0:
                    avg_win = {
                        k: v / (win_steps if k == "grad_norm" else (win_steps * grad_accum))
                        for k, v in win_totals.items()
                    }
                    avg_win = _all_reduce_dict(avg_win, device, is_ddp, world_size)
                    dt = max(time.time() - t_log, 1e-6)
                    if is_main and run is not None:
                        step_log = {f"train/{k}": v for k, v in avg_win.items()}
                        step_log["train/lr"] = optimizer.param_groups[0]["lr"]
                        step_log["train/windows_per_s"] = (win_steps * grad_accum * args.batch_size * world_size) / dt
                        run.log(step_log, step=global_step)
                    win_totals = {}
                    win_steps = 0
                    t_log = time.time()

            train_time = time.time() - t0
            tr_avg = {k: v / max(n_steps, 1) for k, v in tr_totals.items()}
            tr_avg = _all_reduce_dict(tr_avg, device, is_ddp, world_size)

            t1 = time.time()
            criterion.eval()
            eval_model = ema_model if ema_model is not None else model
            val_m = evaluate(
                eval_model,
                criterion,
                val_loader,
                crop_bins=crop_bins,
                tile_bins=tile_bins,
                output_stride=args.output_stride,
                device=device,
                use_bf16=use_bf16,
                is_ddp=is_ddp,
                rank=rank,
                world_size=world_size,
            )
            val_time = time.time() - t1

            if is_main:
                score = val_m.get("val_auprc", -val_m["val_loss"]) if predict_binary else -val_m["val_loss"]
                saved = score > best_score
                save_src = ema_model if ema_model is not None else raw_model
                if saved:
                    best_score = score
                    torch.save(save_src.state_dict(), args.output_dir / "best.torch")
                    if run is not None:
                        run.summary["best_score"] = best_score
                        run.summary["best_epoch"] = epoch

                row = {
                    "epoch": epoch,
                    "step": global_step,
                    "train_s": round(train_time, 1),
                    "val_s": round(val_time, 1),
                    **{f"train_{k}": v for k, v in tr_avg.items()},
                    **val_m,
                    "saved": saved,
                }
                write_hdr = not log_path.exists()
                with log_path.open("a", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(row.keys()), delimiter="\t")
                    if write_hdr:
                        w.writeheader()
                    w.writerow(row)

                if run is not None:
                    wb_epoch = {
                        "epoch": epoch,
                        "time/train_s": train_time,
                        "time/val_s": val_time,
                        "val/best_score": best_score,
                        **{f"epoch_train/{k}": v for k, v in tr_avg.items()},
                        **{f"val/{k.removeprefix('val_')}": v for k, v in val_m.items()},
                    }
                    run.log(wb_epoch, step=global_step)

                summary = " | ".join(
                    f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in row.items()
                    if k not in ("step",)
                )
                print(summary, flush=True)

            if is_ddp:
                dist.barrier()

        if is_main:
            save_src = ema_model if ema_model is not None else raw_model
            torch.save(save_src.state_dict(), args.output_dir / "final.torch")
    finally:
        if run is not None:
            run.finish()
        if is_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
