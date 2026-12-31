# triton_ops.py
"""Fused Triton inference megakernel for ``CheriBlock1D``.

Collapses an entire ``CheriBlock1D`` forward pass::

    DWConv1d(k, dilation) -> per-position LayerNorm(C)
        -> Linear(C -> H) -> GELU -> Linear(H -> C)
        -> h0 + gamma * delta

into a **single** GPU kernel with zero intermediate HBM roundtrips and zero
``(B, C, L) <-> (B, L, C)`` transpose copies.

Uses the exact same parameter tensors as PyTorch ``CheriBlock1D`` (zero
checkpoint changes, zero retraining), registers as a ``torch.library.triton_op``
for seamless ``torch.compile`` integration without graph breaks, and falls back
transparently to pure PyTorch on CPU/MPS or when Triton is unavailable.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU/non-Triton environments
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False

_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}


def triton_supported_for(x: torch.Tensor) -> bool:
    """Return True if the fused Triton megakernel can run natively on ``x``'s GPU & dtype.

    Guards against Pascal/older GPUs (``cc < 7.0``, unsupported by Triton 3.x)
    and emulated ``bf16`` on Volta/Turing (``cc < 8.0``).
    """
    if not HAS_TRITON or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float32):
        return False
    idx = x.device.index if x.device.index is not None else torch.cuda.current_device()
    cap = _DEVICE_CAP_CACHE.get(idx)
    if cap is None:
        cap = torch.cuda.get_device_capability(x.device)
        _DEVICE_CAP_CACHE[idx] = cap
    major, _minor = cap
    if major < 7:
        return False
    if x.dtype == torch.bfloat16 and major < 8:
        return False
    return True


if HAS_TRITON:

    def _get_cheri_autotune_configs():
        return [
            triton.Config({"BLOCK_L": 16, "BLOCK_H": 32}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_L": 32, "BLOCK_H": 64}, num_warps=4, num_stages=1),
            triton.Config({"BLOCK_L": 32, "BLOCK_H": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_L": 64, "BLOCK_H": 64}, num_warps=8, num_stages=2),
        ]

    def _prune_cheri_configs(configs, named_args, **kwargs):
        block_c = named_args.get("BLOCK_C", kwargs.get("BLOCK_C", 64))
        use_bf16 = named_args.get("USE_BF16", kwargs.get("USE_BF16", True))
        elem_bytes = 2 if use_bf16 else 4
        valid = []
        for cfg in configs:
            bl = cfg.kwargs["BLOCK_L"]
            bh = cfg.kwargs["BLOCK_H"]
            stages = cfg.num_stages
            # Conservative shared-memory budget (< 48 KB so it fits V100/T4/A100/L40S/H100)
            est_smem = (block_c * bh + bh * block_c + bl * block_c) * elem_bytes * stages
            if est_smem <= 48 * 1024:
                valid.append(cfg)
        return valid or [configs[0]]

    @triton.autotune(
        configs=_get_cheri_autotune_configs(),
        key=["C", "H", "K", "DILATION", "USE_BF16"],
        prune_configs_by={"early_config_prune": _prune_cheri_configs},
    )
    @triton.jit
    def _cheri_block_infer_kernel(
        X_ptr,
        W_dw_ptr,
        B_dw_ptr,
        W_ln_ptr,
        B_ln_ptr,
        W1_ptr,
        B1_ptr,
        W2_ptr,
        B2_ptr,
        Gamma_ptr,
        Out_ptr,
        B,
        L,
        stride_xb,
        stride_xc,
        stride_xl,
        stride_ob,
        stride_oc,
        stride_ol,
        stride_w1_h,
        stride_w1_c,
        stride_w2_c,
        stride_w2_h,
        eps,
        C: tl.constexpr,
        H: tl.constexpr,
        K: tl.constexpr,
        DILATION: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_H: tl.constexpr,
        USE_BF16: tl.constexpr,
    ):
        pid = tl.program_id(0)
        n_l_tiles = tl.cdiv(L, BLOCK_L)
        b = pid // n_l_tiles
        l_tile = pid % n_l_tiles

        l_offs = l_tile * BLOCK_L + tl.arange(0, BLOCK_L)  # (BLOCK_L,)
        l_mask = l_offs < L
        c_offs = tl.arange(0, BLOCK_C)  # (BLOCK_C,)
        c_mask = c_offs < C

        x_base = X_ptr + b.to(tl.int64) * stride_xb
        half_k: tl.constexpr = K // 2

        # 1. Load h0 once (reused for residual) & accumulate K-tap dilated depthwise conv in fp32
        h0_mask = c_mask[:, None] & l_mask[None, :]
        h0_raw = tl.load(
            x_base + c_offs[:, None] * stride_xc + l_offs[None, :] * stride_xl,
            mask=h0_mask,
            other=0.0,
        )
        h0_fp32 = h0_raw.to(tl.float32)

        b_dw = tl.load(B_dw_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        acc = tl.broadcast_to(b_dw[:, None], (BLOCK_C, BLOCK_L))

        for t in tl.static_range(K):
            w_t = tl.load(W_dw_ptr + c_offs * K + t, mask=c_mask, other=0.0).to(tl.float32)
            if t == half_k:
                acc = acc + w_t[:, None] * h0_fp32
            else:
                tap_l = l_offs + (t - half_k) * DILATION
                tap_mask = c_mask[:, None] & (tap_l[None, :] >= 0) & (tap_l[None, :] < L)
                x_t = tl.load(
                    x_base + c_offs[:, None] * stride_xc + tap_l[None, :] * stride_xl,
                    mask=tap_mask,
                    other=0.0,
                ).to(tl.float32)
                acc = acc + w_t[:, None] * x_t

        # 2. Per-position LayerNorm(C) in fp32 across axis=0 (channel dim)
        acc_m = tl.where(c_mask[:, None], acc, 0.0)
        mean = tl.sum(acc_m, axis=0) / C
        diff = tl.where(c_mask[:, None], acc - mean[None, :], 0.0)
        var = tl.sum(diff * diff, axis=0) / C
        rstd = tl.rsqrt(var + eps)

        w_ln = tl.load(W_ln_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        b_ln = tl.load(B_ln_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        y = (diff * rstd[None, :]) * w_ln[:, None] + b_ln[:, None]
        y = tl.where(c_mask[:, None], y, 0.0)

        # Transpose (BLOCK_C, BLOCK_L) -> (BLOCK_L, BLOCK_C) in registers for Tensor Core MLP
        y_lc = tl.trans(y)
        y_dot = y_lc.to(tl.bfloat16) if USE_BF16 else y_lc

        # 3. Tiled MLP: Linear1(C -> H) + exact GELU + Linear2(H -> C), zero HBM intermediates
        out_lc = tl.zeros((BLOCK_L, BLOCK_C), dtype=tl.float32)
        for h0_i in range(0, H, BLOCK_H):
            h_offs = h0_i + tl.arange(0, BLOCK_H)
            h_mask = h_offs < H

            w1_t = tl.load(
                W1_ptr + h_offs[None, :] * stride_w1_h + c_offs[:, None] * stride_w1_c,
                mask=c_mask[:, None] & h_mask[None, :],
                other=0.0,
            )
            w1_dot = w1_t.to(tl.bfloat16) if USE_BF16 else w1_t.to(tl.float32)
            if USE_BF16:
                hid = tl.dot(y_dot, w1_dot, out_dtype=tl.float32)
            else:
                hid = tl.dot(y_dot, w1_dot, input_precision="ieee", out_dtype=tl.float32)

            b1_t = tl.load(B1_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            hid = hid + b1_t[None, :]
            # Exact erf GELU matching torch.nn.functional.gelu(approximate="none")
            hid = 0.5 * hid * (1.0 + tl.math.erf(hid * 0.7071067811865476))
            hid = tl.where(h_mask[None, :], hid, 0.0)
            hid_dot = hid.to(tl.bfloat16) if USE_BF16 else hid

            w2_t = tl.load(
                W2_ptr + c_offs[None, :] * stride_w2_c + h_offs[:, None] * stride_w2_h,
                mask=h_mask[:, None] & c_mask[None, :],
                other=0.0,
            )
            w2_dot = w2_t.to(tl.bfloat16) if USE_BF16 else w2_t.to(tl.float32)
            if USE_BF16:
                out_lc = tl.dot(hid_dot, w2_dot, acc=out_lc, out_dtype=tl.float32)
            else:
                out_lc = tl.dot(hid_dot, w2_dot, acc=out_lc, input_precision="ieee", out_dtype=tl.float32)

        b2 = tl.load(B2_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        out_lc = out_lc + b2[None, :]

        # 4. Transpose back -> LayerScale residual add -> coalesced (B, C, L) store
        gamma_v = tl.load(Gamma_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        res = h0_fp32 + gamma_v[:, None] * tl.trans(out_lc)

        out_ptrs = Out_ptr + b.to(tl.int64) * stride_ob + c_offs[:, None] * stride_oc + l_offs[None, :] * stride_ol
        tl.store(out_ptrs, res.to(Out_ptr.dtype.element_ty), mask=h0_mask)

    @triton_op("chiaroscuro::cheri_block_infer", mutates_args=())
    def cheri_block_infer(
        x: torch.Tensor,
        w_dw: torch.Tensor,
        b_dw: torch.Tensor,
        w_ln: torch.Tensor,
        b_ln: torch.Tensor,
        w1: torch.Tensor,
        b1: torch.Tensor,
        w2: torch.Tensor,
        b2: torch.Tensor,
        gamma: torch.Tensor,
        dilation: int,
        eps: float,
    ) -> torch.Tensor:
        """Fused Triton inference op for ``CheriBlock1D`` on CUDA (bf16 or fp32)."""
        B, _C_dyn, L = x.shape
        H = int(w1.shape[0])
        C = int(w1.shape[1])
        K = int(w_dw.shape[2])
        w_dw_2d = w_dw.squeeze(1).contiguous()
        b_dw_c = b_dw.contiguous()
        w_ln_c = w_ln.contiguous()
        b_ln_c = b_ln.contiguous()
        b1_c = b1.contiguous()
        b2_c = b2.contiguous()
        gamma_c = gamma.reshape(-1).contiguous()

        out = torch.empty_like(x)
        block_c = max(16, triton.next_power_of_2(C))
        use_bf16 = x.dtype == torch.bfloat16

        grid = lambda meta: (B * triton.cdiv(L, meta["BLOCK_L"]),)
        wrap_triton(_cheri_block_infer_kernel)[grid](
            x,
            w_dw_2d,
            b_dw_c,
            w_ln_c,
            b_ln_c,
            w1,
            b1_c,
            w2,
            b2_c,
            gamma_c,
            out,
            B,
            L,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            w1.stride(0),
            w1.stride(1),
            w2.stride(0),
            w2.stride(1),
            eps,
            C=C,
            H=H,
            K=K,
            DILATION=dilation,
            BLOCK_C=block_c,
            USE_BF16=use_bf16,
        )
        return out

else:  # pragma: no cover

    def cheri_block_infer(*args, **kwargs):  # type: ignore[misc]
        raise RuntimeError("Triton is not available in this environment.")
