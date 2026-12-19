# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton latent KV attention kernels for SM120 (RTX 5090, vLLM v0.35.0)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, tldevice, triton

MLA_INT4_STRIDE_BYTES = 256

_SHEAR_TILE = tl.constexpr(128)
_CACHED_NUM_SMS: int | None = None


def _get_num_sms() -> int:
    global _CACHED_NUM_SMS
    if _CACHED_NUM_SMS is None:
        if torch.cuda.is_available():
            _CACHED_NUM_SMS = int(
                torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
            )
        else:
            _CACHED_NUM_SMS = 170
    return _CACHED_NUM_SMS


def plan_mla_decode_splits(
    num_reqs: int, max_query_len: int, block_m: int = 32, num_heads: int = 24
) -> int:
    """Select Split-KV split count based on batch shape (CUDA-graph safe)."""
    m_tiles = triton.cdiv(max_query_len * num_heads, block_m)
    base_ctas = max(1, num_reqs * m_tiles)
    num_sms = _get_num_sms()
    eff_waves = 1 if base_ctas <= 4 else 2
    target_ctas = num_sms * eff_waves
    splits = max(2, target_ctas // base_ctas)
    return max(1, min(splits, num_sms))


# ---------------------------------------------------------------------------
# 0. Shared Self-Contained Kernels: Split-KV Combine & Chunked Prefill GQA
# ---------------------------------------------------------------------------


@triton.jit
def _mla_decode_combine_kernel(
    OPart,
    LsePart,
    OutLat,
    LseOut,
    stride_op_s,
    stride_op_t,
    stride_op_h,
    stride_lp_s,
    stride_lp_t,
    stride_ol_t,
    stride_ol_h,
    stride_lo_t,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d_tile = tl.program_id(2)

    splits = tl.arange(0, BLOCK_S)
    s_mask = splits < NUM_SPLITS
    lse_s = tl.load(
        LsePart + splits.to(tl.int64) * stride_lp_s + tok * stride_lp_t + head,
        mask=s_mask,
        other=float("-inf"),
    )
    m = tl.max(lse_s, axis=0)
    empty = m == float("-inf")
    m_safe = tl.where(empty, 0.0, m)
    w = tl.where(s_mask & (lse_s > float("-inf")), tl.exp2(lse_s - m_safe), 0.0)
    w_sum = tl.sum(w, axis=0)
    lse_final = tl.where(
        empty | (w_sum == 0.0),
        float("-inf"),
        (m_safe + tl.log2(tl.where(w_sum > 0.0, w_sum, 1.0))) * 0.6931471805599453,
    )
    if d_tile == 0:
        tl.store(LseOut + tok * stride_lo_t + head, lse_final)

    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    w_norm = w / tl.where(w_sum > 0.0, w_sum, 1.0)
    o_ptrs = (
        OPart
        + splits.to(tl.int64)[:, None] * stride_op_s
        + tok * stride_op_t
        + head * stride_op_h
        + offs_d[None, :]
    )
    o_vals = tl.load(o_ptrs, mask=s_mask[:, None], other=0.0)
    o_merged = tl.sum(o_vals * w_norm[:, None], axis=0)
    tl.store(
        OutLat + tok * stride_ol_t + head * stride_ol_h + offs_d,
        o_merged.to(OutLat.dtype.element_ty),
    )


@triton.jit
def _mla_prefill_chunk_kernel(
    Q,
    K,
    V,
    Rel,
    SeqLenPtr,
    Out,
    Lse,
    softmax_scale,
    q_len,
    k0,
    klen,
    stride_q_t,
    stride_q_h,
    stride_k_t,
    stride_k_h,
    stride_v_t,
    stride_v_h,
    stride_rel_t,
    stride_out_t,
    stride_out_h,
    stride_lse_h,
    stride_lse_t,
    G: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HAS_REL: tl.constexpr,
    UPDATE: tl.constexpr,
):
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634

    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return

    seqlen_k = tl.load(SeqLenPtr)
    past = seqlen_k - q_len
    eff_klen = tl.maximum(tl.minimum(klen, seqlen_k - k0), 0)

    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    if (pos_hi < k0) or (eff_klen <= 0):
        if not UPDATE:
            rows = tl.arange(0, BLOCK_M)
            tok = first_tok + rows // G
            row_valid = (rows < TOKENS * G) & (tok < q_len)
            head = kv_head * G + rows % G
            offs_d = tl.arange(0, D)
            tl.store(
                Out
                + tok.to(tl.int64)[:, None] * stride_out_t
                + head[:, None] * stride_out_h
                + offs_d[None, :],
                tl.zeros([BLOCK_M, D], tl.float32),
                mask=row_valid[:, None],
            )
            tl.store(
                Lse + head * stride_lse_h + tok.to(tl.int64) * stride_lse_t,
                tl.full([BLOCK_M], float("-inf"), tl.float32),
                mask=row_valid,
            )
        return

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = tok.to(tl.int64)
    pos = past + tok

    k_max = tl.minimum(eff_klen, pos_hi - k0 + 1)
    num_iters = (k_max + BLOCK_N - 1) // BLOCK_N

    offs_d = tl.arange(0, D)
    offs_n = tl.arange(0, BLOCK_N)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )

    if HAS_REL:
        tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
        rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
        rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    k_base = K + kv_head * stride_k_h
    v_base = V + kv_head * stride_v_h

    if HAS_REL:
        n_fast_hi = tl.maximum(pos_lo + 1 - E - k0, 0) // BLOCK_N
        num_fast = tl.minimum(num_iters, n_fast_hi)
    else:
        num_fast = tl.minimum(
            num_iters,
            tl.maximum(tl.minimum(eff_klen, pos_lo + 1 - k0), 0) // BLOCK_N,
        )

    for i in range(num_fast):
        local_k = (i * BLOCK_N + offs_n).to(tl.int64)
        k = tl.trans(
            tl.load(k_base + local_k[:, None] * stride_k_t + offs_d[None, :]).to(q.dtype)
        )
        s = tl.dot(q, k) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_base + local_k[:, None] * stride_v_t + offs_d[None, :]).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    for i in range(num_fast, num_iters):
        local_k = i * BLOCK_N + offs_n
        key_valid = local_k < eff_klen
        keys = k0 + local_k
        k = tl.trans(
            tl.load(
                k_base + local_k.to(tl.int64)[:, None] * stride_k_t + offs_d[None, :],
                mask=key_valid[:, None],
                other=0.0,
            ).to(q.dtype)
        )
        s = tl.dot(q, k) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if HAS_REL:
            in_extent = visible & (dist < E) & row_valid[:, None]
            bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
            s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(
            v_base + local_k.to(tl.int64)[:, None] * stride_v_t + offs_d[None, :],
            mask=key_valid[:, None],
            other=0.0,
        ).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse_new = tl.where(
        empty,
        float("-inf"),
        (m_i + tl.log2(tl.where(empty, 1.0, l_i))) * 0.6931471805599453,
    )

    out_ptrs = (
        Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :]
    )
    lse_ptrs = Lse + head * stride_lse_h + token * stride_lse_t

    if UPDATE:
        lse_old = tl.load(lse_ptrs, mask=row_valid, other=float("-inf"))
        o_old = tl.load(out_ptrs, mask=row_valid[:, None], other=0.0)
        m_comb = tl.maximum(lse_old, lse_new)
        both_empty = m_comb == float("-inf")
        m_safe = tl.where(both_empty, 0.0, m_comb)
        w_old = tl.where(lse_old > float("-inf"), tl.exp2((lse_old - m_safe) * LOG2E), 0.0)
        w_new = tl.where(lse_new > float("-inf"), tl.exp2((lse_new - m_safe) * LOG2E), 0.0)
        denom = w_old + w_new
        inv_d = 1.0 / tl.where(denom > 0.0, denom, 1.0)
        o_comb = o_old * (w_old * inv_d)[:, None] + o * (w_new * inv_d)[:, None]
        lse_comb = tl.where(
            both_empty | (denom == 0.0),
            float("-inf"),
            m_safe + tl.log2(tl.where(denom > 0.0, denom, 1.0)) * 0.6931471805599453,
        )
        tl.store(out_ptrs, o_comb, mask=row_valid[:, None])
        tl.store(lse_ptrs, lse_comb, mask=row_valid)
    else:
        tl.store(out_ptrs, o, mask=row_valid[:, None])
        tl.store(lse_ptrs, lse_new, mask=row_valid)


@triton.jit
def _load_int4_g64_tile_128(
    Cache_u8,
    Scale_u8,
    c_offsets,      # [BLOCK_N] int64 byte offset in Cache_u8
    s_offsets,      # [BLOCK_N] int64 byte offset in Scale_u8 (already + visit_idx*32)
    quad_idx,       # 0..3 -> dims [quad*128 : quad*128 + 128] (2 groups of 64!)
    mask,           # [BLOCK_N] bool
    dtype: tl.constexpr,
):
    """Unpack 128 BF16 elements (2 groups of 64) for BLOCK_N tokens from 64 packed bytes + 2 FP8 scales."""
    byte_off = tl.arange(0, 64)       # 64 bytes -> 128 nibbles
    grp_for_byte = byte_off // 32     # 0 or 1
    base_b = quad_idx * 64
    base_g = quad_idx * 2

    packed = tl.load(
        Cache_u8 + c_offsets[:, None] + base_b + byte_off[None, :],
        mask=mask[:, None],
        other=0x88,
    ).to(tl.int32)

    sc = tl.load(
        Scale_u8.to(tl.pointer_type(tl.float8e4nv)) + s_offsets[:, None] + base_g + grp_for_byte[None, :],
        mask=mask[:, None],
        other=0.0,
    ).to(tl.float32)

    lo = ((packed & 0xF) - 8).to(tl.float32) * sc
    hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * sc
    return tl.interleave(lo.to(dtype), hi.to(dtype))  # [BLOCK_N, 128]


@triton.jit
def _load_int4_g128_tile_128(
    Cache_u8,
    Scale_u8,
    c_offsets,      # [BLOCK_N] int64 byte offset in Cache_u8
    s_offsets,      # [BLOCK_N] int64 byte offset in Scale_u8 (already + scale_off)
    quad_idx,       # 0..3 -> 1 group of 128 dims!
    mask,
    dtype: tl.constexpr,
):
    """Unpack 128 BF16 elements (1 group of 128) for BLOCK_N tokens from 64 packed bytes + 1 FP8 scale."""
    byte_off = tl.arange(0, 64)
    packed = tl.load(
        Cache_u8 + c_offsets[:, None] + quad_idx * 64 + byte_off[None, :],
        mask=mask[:, None],
        other=0x88,
    ).to(tl.int32)
    sc = tl.load(
        Scale_u8.to(tl.pointer_type(tl.float8e4nv)) + s_offsets + quad_idx,
        mask=mask,
        other=0.0,
    ).to(tl.float32)[:, None]
    lo = ((packed & 0xF) - 8).to(tl.float32) * sc
    hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * sc
    return tl.interleave(lo.to(dtype), hi.to(dtype))


@triton.jit
def _latent8_write_g128_kernel(
    C_in,           # [T, 512] bf16
    Cache_u8,       # [NumBlocks, PAGE, 256] uint8
    Scale_u8,       # [NumBlocks, PAGE, 256] uint8
    SlotMap,        # [T] int64
    scale_off,      # int32 byte offset inside Scale_u8
    stride_in_t,
    stride_c_blk,
    stride_c_slot,
    stride_s_blk,
    stride_s_slot,
    PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)  # 0..3 (128 dims -> 64 packed bytes + 1 fp8 scale)
    slot = tl.load(SlotMap + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // PAGE
    off = slot % PAGE
    dst_c = Cache_u8 + blk * stride_c_blk + off * stride_c_slot
    dst_s = Scale_u8 + blk * stride_s_blk + off * stride_s_slot + scale_off

    src_g = C_in + t * stride_in_t + g * 128
    idx64 = tl.arange(0, 64)
    x_lo = tl.load(src_g + idx64 * 2).to(tl.float32)
    x_hi = tl.load(src_g + idx64 * 2 + 1).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=0), tl.max(tl.abs(x_hi), axis=0))
    amax = tl.maximum(amax, 1e-6)
    sc_raw = tl.minimum(tl.maximum(tl.div_rn(amax, 7.0), 0.001953125), 448.0)
    sc_fp8 = sc_raw.to(tl.float8e4nv)
    sc_f32 = tl.maximum(sc_fp8.to(tl.float32), 1e-6)

    q_lo = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_lo, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    q_hi = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_hi, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    packed = ((q_lo & 0xF) | ((q_hi & 0xF) << 4)).to(tl.uint8)

    tl.store(dst_c + g * 64 + idx64, packed)
    tl.store(dst_s.to(tl.pointer_type(tl.float8e4nv)) + g, sc_fp8)


@triton.jit
def _latent8_gather_g128_kernel(
    Cache_u8, Scale_u8, BlockTableReq, C_out,
    scale_off, k0, klen,
    stride_c_blk, stride_c_slot, stride_s_blk, stride_s_slot, stride_out_t,
    PAGE: tl.constexpr,
):
    local_t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)  # 0..3
    if local_t >= klen:
        return
    gpos = k0 + local_t
    page = tl.load(BlockTableReq + gpos // PAGE).to(tl.int64)
    slot = gpos % PAGE
    src_c = Cache_u8 + page * stride_c_blk + slot * stride_c_slot
    src_s = Scale_u8 + page * stride_s_blk + slot * stride_s_slot + scale_off

    idx64 = tl.arange(0, 64)
    packed = tl.load(src_c + g * 64 + idx64).to(tl.int32)
    sc = tl.load(src_s.to(tl.pointer_type(tl.float8e4nv)) + g).to(tl.float32)

    q_lo = ((packed & 0xF) - 8).to(tl.float32) * sc
    q_hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * sc
    dst_g = C_out + local_t * stride_out_t + g * 128
    tl.store(dst_g + idx64 * 2, q_lo.to(tl.bfloat16))
    tl.store(dst_g + idx64 * 2 + 1, q_hi.to(tl.bfloat16))


@triton.jit
def _latent8_write_g64_kernel(
    C_in,           # [T, d_c] bf16 (d_c in 512, 640, 768)
    Cache_u8,       # [NumBlocks, PAGE, 256] uint8 (dims 0..511)
    Ext0_u8,        # [NumBlocks, PAGE, 256] uint8 (dims 512..639 @ ext0_off)
    Ext1_u8,        # [NumBlocks, PAGE, 256] uint8 (dims 640..767 @ ext1_off)
    Scale_u8,       # [NumBlocks, PAGE, 256] uint8 (scales @ scale_off)
    SlotMap,        # [T] int64
    scale_off,
    ext0_off,
    ext1_off,
    stride_in_t,
    stride_c_blk,
    stride_c_slot,
    stride_e0_blk,
    stride_e0_slot,
    stride_e1_blk,
    stride_e1_slot,
    stride_s_blk,
    stride_s_slot,
    PAGE: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)  # 0..7 (512), 0..9 (640), or 0..11 (768)
    slot = tl.load(SlotMap + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // PAGE
    off = slot % PAGE

    src_g = C_in + t * stride_in_t + g * 64
    idx32 = tl.arange(0, 32)
    x_lo = tl.load(src_g + idx32 * 2).to(tl.float32)
    x_hi = tl.load(src_g + idx32 * 2 + 1).to(tl.float32)

    amax = tl.maximum(tl.max(tl.abs(x_lo), axis=0), tl.max(tl.abs(x_hi), axis=0))
    amax = tl.maximum(amax, 1e-6)
    sc_raw = tl.minimum(tl.maximum(tl.div_rn(amax, 7.0), 0.001953125), 448.0)
    sc_fp8 = sc_raw.to(tl.float8e4nv)
    sc_f32 = tl.maximum(sc_fp8.to(tl.float32), 1e-6)

    q_lo = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_lo, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    q_hi = tl.minimum(tl.maximum(tldevice.rint(tl.div_rn(x_hi, sc_f32)), -7.0), 7.0).to(tl.int32) + 8
    packed = ((q_lo & 0xF) | ((q_hi & 0xF) << 4)).to(tl.uint8)

    if g < 8:
        dst = Cache_u8 + blk * stride_c_blk + off * stride_c_slot + g * 32
    elif g < 10:
        dst = Ext0_u8 + blk * stride_e0_blk + off * stride_e0_slot + ext0_off + (g - 8) * 32
    else:
        dst = Ext1_u8 + blk * stride_e1_blk + off * stride_e1_slot + ext1_off + (g - 10) * 32
    tl.store(dst + idx32, packed)
    dst_s = Scale_u8 + blk * stride_s_blk + off * stride_s_slot + scale_off
    tl.store(dst_s.to(tl.pointer_type(tl.float8e4nv)) + g, sc_fp8)


@triton.jit
def _latent8_gather_g64_kernel(
    Cache_u8, Ext0_u8, Ext1_u8, Scale_u8, BlockTableReq, C_out,
    scale_off, ext0_off, ext1_off, k0, klen,
    stride_c_blk, stride_c_slot,
    stride_e0_blk, stride_e0_slot,
    stride_e1_blk, stride_e1_slot,
    stride_s_blk, stride_s_slot,
    stride_out_t,
    PAGE: tl.constexpr,
):
    local_t = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    if local_t >= klen:
        return
    gpos = k0 + local_t
    page = tl.load(BlockTableReq + gpos // PAGE).to(tl.int64)
    slot = gpos % PAGE

    idx32 = tl.arange(0, 32)
    if g < 8:
        src = Cache_u8 + page * stride_c_blk + slot * stride_c_slot + g * 32
    elif g < 10:
        src = Ext0_u8 + page * stride_e0_blk + slot * stride_e0_slot + ext0_off + (g - 8) * 32
    else:
        src = Ext1_u8 + page * stride_e1_blk + slot * stride_e1_slot + ext1_off + (g - 10) * 32
    packed = tl.load(src + idx32).to(tl.int32)
    src_s = Scale_u8 + page * stride_s_blk + slot * stride_s_slot + scale_off
    sc = tl.load(src_s.to(tl.pointer_type(tl.float8e4nv)) + g).to(tl.float32)

    q_lo = ((packed & 0xF) - 8).to(tl.float32) * sc
    q_hi = (((packed >> 4) & 0xF) - 8).to(tl.float32) * sc
    dst_g = C_out + local_t * stride_out_t + g * 64
    tl.store(dst_g + idx32 * 2, q_lo.to(tl.bfloat16))
    tl.store(dst_g + idx32 * 2 + 1, q_hi.to(tl.bfloat16))


@triton.jit
def _latent8_absorbed_decode_kernel(
    Q_lat,          # [T, H, d_c] bf16
    Cache_u8,       # [NumBlocks, PAGE, 256] uint8 (dims 0..383 or 0..511)
    Ext0_u8,        # [NumBlocks, PAGE, 256] uint8 (dims 512..639 @ EXT0_OFF)
    Ext1_u8,        # [NumBlocks, PAGE, 256] uint8 (dims 640..767 @ EXT1_OFF)
    Scale_u8,       # [NumBlocks, PAGE, 256] uint8 (scales @ scale_off)
    Rel,
    BlockTable,
    SeqLens,
    CuSeqlensQ,
    Out,
    Lse,
    softmax_scale,
    scale_off,
    num_tokens,
    num_splits,
    stride_q_t,
    stride_q_h,
    stride_c_blk,
    stride_c_slot,
    stride_e0_blk,
    stride_e0_slot,
    stride_e1_blk,
    stride_e1_slot,
    stride_s_blk,
    stride_s_slot,
    stride_rel_t,
    stride_bt,
    stride_out_s,
    stride_out_t,
    stride_out_h,
    stride_lse_s,
    stride_lse_t,
    H: tl.constexpr,
    E: tl.constexpr,
    PAGE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINGLE_SPLIT: tl.constexpr,
    N_TILES: tl.constexpr,
    USE_G128: tl.constexpr,
    EXT0_OFF: tl.constexpr,
    EXT1_OFF: tl.constexpr,
):
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    TILES_PER_PAGE: tl.constexpr = PAGE // BLOCK_N

    m_tile = tl.program_id(0)
    split = tl.program_id(1)
    req = tl.program_id(2)

    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    total_rows = q_len * H
    first_row = m_tile * BLOCK_M
    if first_row >= total_rows:
        return

    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = first_row + tl.arange(0, BLOCK_M)
    row_valid = rows < total_rows
    tok = tl.minimum(rows // H, q_len - 1)
    head = rows % H
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_row // H
    pos_hi = past + tl.minimum((first_row + BLOCK_M - 1) // H, q_len - 1)

    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - split + num_splits - 1, 0) // num_splits

    d128 = tl.arange(0, 128)
    offs_n = tl.arange(0, BLOCK_N)

    q_base = Q_lat + token[:, None] * stride_q_t + head[:, None] * stride_q_h
    q0 = tl.load(q_base + (0 + d128)[None, :], mask=row_valid[:, None], other=0.0)
    q1 = tl.load(q_base + (128 + d128)[None, :], mask=row_valid[:, None], other=0.0)
    q2 = tl.load(q_base + (256 + d128)[None, :], mask=row_valid[:, None], other=0.0)
    if N_TILES >= 4:
        q3 = tl.load(q_base + (384 + d128)[None, :], mask=row_valid[:, None], other=0.0)
    if N_TILES >= 5:
        q4 = tl.load(q_base + (512 + d128)[None, :], mask=row_valid[:, None], other=0.0)
    if N_TILES >= 6:
        q5 = tl.load(q_base + (640 + d128)[None, :], mask=row_valid[:, None], other=0.0)

    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    a0 = tl.zeros([BLOCK_M, 128], tl.float32)
    a1 = tl.zeros([BLOCK_M, 128], tl.float32)
    a2 = tl.zeros([BLOCK_M, 128], tl.float32)
    if N_TILES >= 4:
        a3 = tl.zeros([BLOCK_M, 128], tl.float32)
    if N_TILES >= 5:
        a4 = tl.zeros([BLOCK_M, 128], tl.float32)
    if N_TILES >= 6:
        a5 = tl.zeros([BLOCK_M, 128], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt

    n_fast_hi = tl.maximum(pos_lo + 1 - E, 0) // BLOCK_N
    num_fast = tl.minimum(
        num_iters,
        tl.maximum(n_fast_hi - split + num_splits - 1, 0) // num_splits,
    )

    for i in range(num_fast):
        n = split + i * num_splits
        if TILES_PER_PAGE >= 1:
            page = tl.load(block_table + n // TILES_PER_PAGE).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            keys = n * BLOCK_N + offs_n
            page = tl.load(block_table + keys // PAGE).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        c_ptrs = page * stride_c_blk + slot * stride_c_slot
        s_ptrs = page * stride_s_blk + slot * stride_s_slot + scale_off
        all_true = offs_n >= 0

        if USE_G128:
            c0 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 0, all_true, q0.dtype)
            c1 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 1, all_true, q1.dtype)
            c2 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 2, all_true, q2.dtype)
            s_acc = tl.dot(q0, tl.trans(c0)) + tl.dot(q1, tl.trans(c1)) + tl.dot(q2, tl.trans(c2))
            if N_TILES >= 4:
                c3 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 3, all_true, q3.dtype)
                s_acc = s_acc + tl.dot(q3, tl.trans(c3))
            s = s_acc * qk_scale
        else:
            c0 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 0, all_true, q0.dtype)
            c1 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 1, all_true, q1.dtype)
            c2 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 2, all_true, q2.dtype)
            s_acc = tl.dot(q0, tl.trans(c0)) + tl.dot(q1, tl.trans(c1)) + tl.dot(q2, tl.trans(c2))
            if N_TILES >= 4:
                c3 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 3, all_true, q3.dtype)
                s_acc = s_acc + tl.dot(q3, tl.trans(c3))
            if N_TILES >= 5:
                e0_ptrs = page * stride_e0_blk + slot * stride_e0_slot + EXT0_OFF
                c4 = _load_int4_g64_tile_128(Ext0_u8, Scale_u8, e0_ptrs, s_ptrs + 8, 0, all_true, q4.dtype)
                s_acc = s_acc + tl.dot(q4, tl.trans(c4))
            if N_TILES >= 6:
                e1_ptrs = page * stride_e1_blk + slot * stride_e1_slot + EXT1_OFF
                c5 = _load_int4_g64_tile_128(Ext1_u8, Scale_u8, e1_ptrs, s_ptrs + 10, 0, all_true, q5.dtype)
                s_acc = s_acc + tl.dot(q5, tl.trans(c5))
            s = s_acc * qk_scale

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(q0.dtype)

        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c0)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c1)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c2)
        if N_TILES >= 4:
            a3 = a3 * alpha[:, None] + tl.dot(p_cast, c3)
        if N_TILES >= 5:
            a4 = a4 * alpha[:, None] + tl.dot(p_cast, c4)
        if N_TILES >= 6:
            a5 = a5 * alpha[:, None] + tl.dot(p_cast, c5)
        m_i = m_new

    for i in range(num_fast, num_iters):
        n = split + i * num_splits
        n_start = n * BLOCK_N
        keys = n_start + offs_n
        key_valid = keys < seqlen_k
        if TILES_PER_PAGE >= 1:
            page = tl.load(block_table + n // TILES_PER_PAGE, mask=n_start < seqlen_k, other=0).to(tl.int64)
            slot = ((n % TILES_PER_PAGE) * BLOCK_N + offs_n).to(tl.int64)
        else:
            page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0).to(tl.int64)
            slot = (keys % PAGE).to(tl.int64)
        c_ptrs = page * stride_c_blk + slot * stride_c_slot
        s_ptrs = page * stride_s_blk + slot * stride_s_slot + scale_off

        if USE_G128:
            c0 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 0, key_valid, q0.dtype)
            c1 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 1, key_valid, q1.dtype)
            c2 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 2, key_valid, q2.dtype)
            s_acc = tl.dot(q0, tl.trans(c0)) + tl.dot(q1, tl.trans(c1)) + tl.dot(q2, tl.trans(c2))
            if N_TILES >= 4:
                c3 = _load_int4_g128_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 3, key_valid, q3.dtype)
                s_acc = s_acc + tl.dot(q3, tl.trans(c3))
            s = s_acc * qk_scale
        else:
            c0 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 0, key_valid, q0.dtype)
            c1 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 1, key_valid, q1.dtype)
            c2 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 2, key_valid, q2.dtype)
            s_acc = tl.dot(q0, tl.trans(c0)) + tl.dot(q1, tl.trans(c1)) + tl.dot(q2, tl.trans(c2))
            if N_TILES >= 4:
                c3 = _load_int4_g64_tile_128(Cache_u8, Scale_u8, c_ptrs, s_ptrs, 3, key_valid, q3.dtype)
                s_acc = s_acc + tl.dot(q3, tl.trans(c3))
            if N_TILES >= 5:
                e0_ptrs = page * stride_e0_blk + slot * stride_e0_slot + EXT0_OFF
                c4 = _load_int4_g64_tile_128(Ext0_u8, Scale_u8, e0_ptrs, s_ptrs + 8, 0, key_valid, q4.dtype)
                s_acc = s_acc + tl.dot(q4, tl.trans(c4))
            if N_TILES >= 6:
                e1_ptrs = page * stride_e1_blk + slot * stride_e1_slot + EXT1_OFF
                c5 = _load_int4_g64_tile_128(Ext1_u8, Scale_u8, e1_ptrs, s_ptrs + 10, 0, key_valid, q5.dtype)
                s_acc = s_acc + tl.dot(q5, tl.trans(c5))
            s = s_acc * qk_scale

        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        p_cast = p.to(q0.dtype)

        a0 = a0 * alpha[:, None] + tl.dot(p_cast, c0)
        a1 = a1 * alpha[:, None] + tl.dot(p_cast, c1)
        a2 = a2 * alpha[:, None] + tl.dot(p_cast, c2)
        if N_TILES >= 4:
            a3 = a3 * alpha[:, None] + tl.dot(p_cast, c3)
        if N_TILES >= 5:
            a4 = a4 * alpha[:, None] + tl.dot(p_cast, c4)
        if N_TILES >= 6:
            a5 = a5 * alpha[:, None] + tl.dot(p_cast, c5)
        m_i = m_new

    empty = l_i == 0.0
    inv_l = 1.0 / tl.where(empty, 1.0, l_i)
    o0, o1, o2 = a0 * inv_l[:, None], a1 * inv_l[:, None], a2 * inv_l[:, None]
    if N_TILES >= 4:
        o3 = a3 * inv_l[:, None]
    if N_TILES >= 5:
        o4 = a4 * inv_l[:, None]
    if N_TILES >= 6:
        o5 = a5 * inv_l[:, None]
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))

    if SINGLE_SPLIT:
        out_base = Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h
        tl.store(out_base + (0 + d128)[None, :], o0.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2.to(Out.dtype.element_ty), mask=row_valid[:, None])
        if N_TILES >= 4:
            tl.store(out_base + (384 + d128)[None, :], o3.to(Out.dtype.element_ty), mask=row_valid[:, None])
        if N_TILES >= 5:
            tl.store(out_base + (512 + d128)[None, :], o4.to(Out.dtype.element_ty), mask=row_valid[:, None])
        if N_TILES >= 6:
            tl.store(out_base + (640 + d128)[None, :], o5.to(Out.dtype.element_ty), mask=row_valid[:, None])
        tl.store(Lse + token * stride_lse_t + head, lse2 * 0.6931471805599453, mask=row_valid)
    else:
        out_base = (
            Out
            + split.to(tl.int64) * stride_out_s
            + token[:, None] * stride_out_t
            + head[:, None] * stride_out_h
        )
        tl.store(out_base + (0 + d128)[None, :], o0, mask=row_valid[:, None])
        tl.store(out_base + (128 + d128)[None, :], o1, mask=row_valid[:, None])
        tl.store(out_base + (256 + d128)[None, :], o2, mask=row_valid[:, None])
        if N_TILES >= 4:
            tl.store(out_base + (384 + d128)[None, :], o3, mask=row_valid[:, None])
        if N_TILES >= 5:
            tl.store(out_base + (512 + d128)[None, :], o4, mask=row_valid[:, None])
        if N_TILES >= 6:
            tl.store(out_base + (640 + d128)[None, :], o5, mask=row_valid[:, None])
        tl.store(
            Lse + split.to(tl.int64) * stride_lse_s + token * stride_lse_t + head,
            lse2,
            mask=row_valid,
        )


LATENT8_DIMS = (512, 512, 512, 640, 512, 512, 512, 768)
LATENT8_IS_G128 = (False, True, False, False, False, False, True, False)
LATENT8_SCALE_OFF = (0, 42, 8, 32, 16, 24, 60, 48)
LATENT8_EXT0_OFF = (0, 0, 0, 64, 0, 0, 0, 128)
LATENT8_EXT1_OFF = (0, 0, 0, 0, 0, 0, 0, 192)


def latent8_write_cache(
    c_in: torch.Tensor,
    cache_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    slot_mapping: torch.Tensor,
    visit_idx: int,
) -> None:
    T = c_in.shape[0]
    if T == 0:
        return
    d_c = c_in.shape[1]
    assert d_c == LATENT8_DIMS[visit_idx], f"GALA-8 mismatch: visit {visit_idx} expects {LATENT8_DIMS[visit_idx]}, got {d_c}"
    cache_u8 = cache_raw.view(torch.uint8)
    scale_u8 = scale_raw.view(torch.uint8)
    s_off = LATENT8_SCALE_OFF[visit_idx]
    if LATENT8_IS_G128[visit_idx]:
        assert d_c == 512
        _latent8_write_g128_kernel[(T, 4)](
            c_in, cache_u8, scale_u8, slot_mapping, s_off,
            c_in.stride(0), cache_u8.stride(0), cache_u8.stride(1),
            scale_u8.stride(0), scale_u8.stride(1),
            PAGE=cache_u8.shape[1], num_warps=2,
        )
    else:
        _latent8_write_g64_kernel[(T, d_c // 64)](
            c_in, cache_u8, scale_u8, scale_u8, scale_u8, slot_mapping,
            s_off, LATENT8_EXT0_OFF[visit_idx], LATENT8_EXT1_OFF[visit_idx],
            c_in.stride(0),
            cache_u8.stride(0), cache_u8.stride(1),
            scale_u8.stride(0), scale_u8.stride(1),
            scale_u8.stride(0), scale_u8.stride(1),
            scale_u8.stride(0), scale_u8.stride(1),
            PAGE=cache_u8.shape[1], num_warps=2,
        )


def latent8_gather_chunk(cache_raw, scale_raw, bt_req, c_slice, visit_idx, k0, klen):
    d_c = LATENT8_DIMS[visit_idx]
    cache_u8 = cache_raw.view(torch.uint8)
    scale_u8 = scale_raw.view(torch.uint8)
    s_off = LATENT8_SCALE_OFF[visit_idx]
    e0_off = LATENT8_EXT0_OFF[visit_idx]
    e1_off = LATENT8_EXT1_OFF[visit_idx]
    is_g128 = LATENT8_IS_G128[visit_idx]

    if is_g128:
        _latent8_gather_g128_kernel[(klen, 4)](
            cache_u8, scale_u8, bt_req, c_slice, s_off, k0, klen,
            cache_u8.stride(0), cache_u8.stride(1), scale_u8.stride(0), scale_u8.stride(1),
            c_slice.stride(0), PAGE=cache_u8.shape[1], num_warps=2,
        )
    else:
        _latent8_gather_g64_kernel[(klen, d_c // 64)](
            cache_u8, scale_u8, scale_u8, scale_u8, bt_req, c_slice,
            s_off, e0_off, e1_off, k0, klen,
            cache_u8.stride(0), cache_u8.stride(1),
            scale_u8.stride(0), scale_u8.stride(1),
            scale_u8.stride(0), scale_u8.stride(1),
            scale_u8.stride(0), scale_u8.stride(1),
            c_slice.stride(0), PAGE=cache_u8.shape[1], num_warps=2,
        )


def latent8_prefill_chunked_attention(
    q: torch.Tensor,
    cache_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_ukv: torch.Tensor,
    rel_logits: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    query_lens_cpu,
    seq_lens_cpu,
    softmax_scale: float,
) -> None:
    _, H, D = q.shape
    num_kv_heads = w_ukv.shape[0] // (2 * D)
    d_c = w_ukv.shape[1]
    assert d_c == LATENT8_DIMS[visit_idx], f"GALA-8 prefill d_c mismatch: visit {visit_idx} expects {LATENT8_DIMS[visit_idx]}, got {d_c}"
    G = H // num_kv_heads
    extent = rel_logits.shape[2] - 256
    chunk_size = 32768

    max_seq = int(max(seq_lens_cpu)) if len(seq_lens_cpu) > 0 else 0
    buf_len = min(chunk_size, max(max_seq, 1))
    c_buf = torch.empty((buf_len, d_c), dtype=torch.bfloat16, device=q.device)

    q_offset = 0
    for r in range(len(query_lens_cpu)):
        q_len = int(query_lens_cpu[r])
        seqlen_k_ub = int(seq_lens_cpu[r])
        if q_len <= 0:
            continue
        past_ub = seqlen_k_ub - q_len
        q_req = q[q_offset : q_offset + q_len]
        rel_req = rel_logits[q_offset : q_offset + q_len + 128]
        out_req = out[q_offset : q_offset + q_len]
        lse_req = lse[:, q_offset : q_offset + q_len]
        bt_req = block_table[r]
        seq_ptr = cache_seqlens[r : r + 1]

        block_m, num_warps = (128, 8) if q_len >= 128 else (64, 4)
        block_n = 64
        tokens_per_tile = block_m // G
        grid = (triton.cdiv(q_len, tokens_per_tile), num_kv_heads)

        for k0 in range(0, seqlen_k_ub, chunk_size):
            klen = min(chunk_size, seqlen_k_ub - k0)
            c_slice = c_buf[:klen]
            latent8_gather_chunk(cache_raw, scale_raw, bt_req, c_slice, visit_idx, k0, klen)
            kv_chunk = F.linear(c_slice, w_ukv).view(klen, 2, num_kv_heads, D)
            k_chunk = kv_chunk[:, 0]
            v_chunk = kv_chunk[:, 1]
            has_rel = (k0 + klen) > (past_ub - extent - 32)
            stages = 2 if (block_m == 128 and has_rel) else 3
            _mla_prefill_chunk_kernel[grid](
                q_req, k_chunk, v_chunk, rel_req, seq_ptr, out_req, lse_req,
                softmax_scale, q_len, k0, klen,
                q_req.stride(0), q_req.stride(1),
                k_chunk.stride(0), k_chunk.stride(1),
                v_chunk.stride(0), v_chunk.stride(1),
                rel_req.stride(0), out_req.stride(0), out_req.stride(1),
                lse_req.stride(0), lse_req.stride(1),
                G=G, D=D, E=extent, BLOCK_M=block_m, BLOCK_N=block_n,
                HAS_REL=has_rel, UPDATE=(k0 > 0), num_warps=num_warps, num_stages=stages,
            )
        q_offset += q_len

    if q_offset < out.shape[0]:
        out[q_offset:].zero_()
        lse[:, q_offset:].zero_()


def latent8_absorbed_decode_attention(
    q: torch.Tensor,
    cache_raw: torch.Tensor,
    scale_raw: torch.Tensor,
    visit_idx: int,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    output: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
) -> None:
    from .attention import gate_sink

    T, H, D = q.shape
    num_kv_heads = w_uk.shape[0]
    G = H // num_kv_heads
    d_c = w_uk.shape[2]
    assert d_c == LATENT8_DIMS[visit_idx] and D == 128 and num_kv_heads == 8 and G == 3
    n_tiles = d_c // 128
    is_g128 = LATENT8_IS_G128[visit_idx]
    s_off = LATENT8_SCALE_OFF[visit_idx]
    e0_off = LATENT8_EXT0_OFF[visit_idx]
    e1_off = LATENT8_EXT1_OFF[visit_idx]
    c_u8 = cache_raw.view(torch.uint8)
    s_u8 = scale_raw.view(torch.uint8)
    page = c_u8.shape[1]
    extent = rel_logits.shape[2] - 256
    num_reqs = cache_seqlens.shape[0]

    q_act = q[:num_actual_tokens]
    q_g = (
        q_act.view(num_actual_tokens, num_kv_heads, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, D)
    )
    q_lat = (
        torch.bmm(q_g, w_uk)
        .view(num_kv_heads, num_actual_tokens, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, d_c)
        .contiguous()
    )

    # Keep the widest decode tile within the SM120 shared-memory limit.
    block_m = 32 if n_tiles == 4 else 16
    block_n = 32
    num_warps = 4
    num_stages = 1

    num_splits = plan_mla_decode_splits(num_reqs, max_query_len, block_m=block_m, num_heads=H)
    m_tiles = triton.cdiv(max_query_len * H, block_m)
    grid = (m_tiles, num_splits, num_reqs)

    o_lat = torch.empty((num_actual_tokens, H, d_c), dtype=q.dtype, device=q.device)
    lse = torch.empty((num_actual_tokens, H), dtype=torch.float32, device=q.device)

    if num_splits == 1:
        _latent8_absorbed_decode_kernel[grid](
            q_lat, c_u8, s_u8, s_u8, s_u8, rel_logits, block_table, cache_seqlens, cu_seqlens_q,
            o_lat, lse, softmax_scale, s_off, num_actual_tokens, 1,
            q_lat.stride(0), q_lat.stride(1),
            c_u8.stride(0), c_u8.stride(1),
            s_u8.stride(0), s_u8.stride(1),
            s_u8.stride(0), s_u8.stride(1),
            s_u8.stride(0), s_u8.stride(1),
            rel_logits.stride(0), block_table.stride(0),
            0, o_lat.stride(0), o_lat.stride(1), 0, lse.stride(0),
            H=H, E=extent, PAGE=page, BLOCK_M=block_m, BLOCK_N=block_n,
            SINGLE_SPLIT=True, N_TILES=n_tiles, USE_G128=is_g128,
            EXT0_OFF=e0_off, EXT1_OFF=e1_off,
            num_warps=num_warps, num_stages=num_stages,
        )
    else:
        o_part = torch.empty((num_splits, num_actual_tokens, H, d_c), dtype=torch.float32, device=q.device)
        lse_part = torch.empty((num_splits, num_actual_tokens, H), dtype=torch.float32, device=q.device)
        _latent8_absorbed_decode_kernel[grid](
            q_lat, c_u8, s_u8, s_u8, s_u8, rel_logits, block_table, cache_seqlens, cu_seqlens_q,
            o_part, lse_part, softmax_scale, s_off, num_actual_tokens, num_splits,
            q_lat.stride(0), q_lat.stride(1),
            c_u8.stride(0), c_u8.stride(1),
            s_u8.stride(0), s_u8.stride(1),
            s_u8.stride(0), s_u8.stride(1),
            s_u8.stride(0), s_u8.stride(1),
            rel_logits.stride(0), block_table.stride(0),
            o_part.stride(0), o_part.stride(1), o_part.stride(2), lse_part.stride(0), lse_part.stride(1),
            H=H, E=extent, PAGE=page, BLOCK_M=block_m, BLOCK_N=block_n,
            SINGLE_SPLIT=False, N_TILES=n_tiles, USE_G128=is_g128,
            EXT0_OFF=e0_off, EXT1_OFF=e1_off,
            num_warps=num_warps, num_stages=num_stages,
        )
        block_s = triton.next_power_of_2(num_splits)
        block_d = 64
        _mla_decode_combine_kernel[(num_actual_tokens, H, d_c // block_d)](
            o_part, lse_part, o_lat, lse,
            o_part.stride(0), o_part.stride(1), o_part.stride(2),
            lse_part.stride(0), lse_part.stride(1),
            o_lat.stride(0), o_lat.stride(1), lse.stride(0),
            NUM_SPLITS=num_splits, BLOCK_S=block_s, BLOCK_D=block_d, num_warps=4,
        )

    o_g = (
        o_lat.view(num_actual_tokens, num_kv_heads, G, d_c)
        .permute(1, 0, 2, 3)
        .reshape(num_kv_heads, num_actual_tokens * G, d_c)
    )
    o_act = (
        torch.bmm(o_g, w_uv)
        .view(num_kv_heads, num_actual_tokens, G, D)
        .permute(1, 0, 2, 3)
        .reshape(num_actual_tokens, H, D)
        .float()
    )
    if num_actual_tokens < T:
        out_full = torch.zeros((T, H, D), dtype=torch.float32, device=q.device)
        lse_full = torch.zeros((T, H), dtype=torch.float32, device=q.device)
        out_full[:num_actual_tokens] = o_act
        lse_full[:num_actual_tokens] = lse
        gate_sink(out_full, gate, lse_full, sinks, output)
    else:
        gate_sink(o_act, gate, lse, sinks, output)
