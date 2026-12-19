# SPDX-License-Identifier: Apache-2.0
"""Run after apply_patches.sh on an RTX 5090."""
import torch
import torch.nn.functional as F

from vllm.models.inkling2.nvidia.ops.attention import gate_sink
from vllm.models.inkling2.nvidia.ops.mla_int4_sm120 import (
    latent8_absorbed_decode_attention,
    latent8_gather_chunk,
    latent8_prefill_chunked_attention,
    latent8_write_cache,
)


def quantized_reference(x, group):
    values = x.float().reshape(len(x), -1, group)
    peak = values.abs().amax(dim=-1, keepdim=True)
    scale = (peak.double() / 7).float().clamp(2**-9, 448).to(torch.float8_e4m3fn).float()
    codes = torch.round((values.double() / scale.double()).float()).clamp(-7, 7)
    return (codes * scale).reshape_as(x).bfloat16()


def reference(q, latent, weight, rel, gate, sinks):
    n, length = len(q), len(latent)
    kv = F.linear(latent, weight).view(length, 2, 8, 128).float()
    k, v = kv.repeat_interleave(3, dim=2).unbind(1)
    logits = torch.einsum("thd,shd->ths", q.float(), k) * (128**-0.5)
    positions = length - n + torch.arange(n, device=q.device)
    dist = positions[:, None] - torch.arange(length, device=q.device)
    bias = rel.gather(2, dist[:, None].clamp(0, 1023).expand(-1, 24, -1))
    logits += bias.masked_fill(dist[:, None] >= 1024, 0)
    logits.masked_fill_(dist[:, None] < 0, -torch.inf)
    lse = logits.logsumexp(-1)
    out = torch.einsum("ths,shd->thd", logits.softmax(-1), v)
    out *= (lse - sinks.float()).sigmoid()[:, :, None]
    return out.flatten(1) * gate.float().sigmoid()


def sheared_logits(rel, past):
    n = len(rel)
    out = rel.new_zeros((n + 128, 24, 1280))
    for t in range(n):
        end = min((t // 128 + 1) * 128, n)
        base = ((past + end + 127) // 128) * 128 - 1280
        right = past + t - base + 1
        out[t, :, right - 1024:right] = rel[t].flip(-1)
    return out


def test_correctness():
    torch.manual_seed(42)
    print(torch.cuda.get_device_name())
    device = "cuda"
    length, page = 2100, 512
    table = torch.tensor([[5, 2, 7, 1, 4, 0, 3, 6]], dtype=torch.int32, device=device)
    indices = torch.arange(length, device=device)
    slots = table[0, indices // page] * page + indices % page
    scales = torch.zeros((8, page, 256), dtype=torch.uint8, device=device)
    seq = torch.tensor([length], dtype=torch.int32, device=device)
    layout = [(512, 64), (512, 128), (512, 64), (640, 64),
              (512, 64), (512, 64), (512, 128), (768, 64)]
    caches = []
    for visit, (dim, group) in enumerate(layout):
        latent = torch.randn(length, dim, device=device, dtype=torch.bfloat16) * 0.8
        cache = torch.zeros_like(scales)
        latent8_write_cache(latent, cache, scales, slots, visit)
        caches.append((cache, quantized_reference(latent, group)))

    # Read only after all visits have written their shared page.
    for visit, (cache, expected) in enumerate(caches):
        dim, group = layout[visit]
        got = torch.empty_like(expected)
        latent8_gather_chunk(cache, scales, table[0], got, visit, 0, length)
        error = (got - expected).abs().max().item()
        print(f"visit={visit} dim={dim} group={group} max_abs_err={error}")
        assert torch.equal(got, expected)
        weight = torch.randn(2048, dim, dtype=torch.bfloat16, device=device) * dim**-0.5
        uk = weight[:1024].view(8, 128, dim)
        uv = weight[1024:].view(8, 128, dim).transpose(1, 2).contiguous()
        for n in (1, 8, 137):
            q = torch.randn(n, 24, 128, dtype=torch.bfloat16, device=device)
            rel = torch.randn(n, 24, 1024, dtype=q.dtype, device=device) * 0.2
            shifted = sheared_logits(rel, length - n)
            gate = torch.randn(n, 3072, dtype=q.dtype, device=device)
            sinks = torch.randn(n, 24, dtype=q.dtype, device=device) * 0.3
            ref = reference(q, expected, weight, rel, gate, sinks)
            if n <= 8:
                decoded = torch.empty_like(gate)
                latent8_absorbed_decode_attention(
                    q, cache, scales, visit, uk, uv, shifted, gate, sinks, decoded,
                    block_table=table, cache_seqlens=seq,
                    cu_seqlens_q=torch.tensor([0, n], dtype=torch.int32, device=device),
                    max_query_len=n, num_actual_tokens=n, softmax_scale=128**-0.5,
                )
                check("decode", decoded, ref)
            out = torch.empty_like(q, dtype=torch.float32)
            lse = torch.empty(24, n, dtype=torch.float32, device=device)
            latent8_prefill_chunked_attention(
                q, cache, scales, visit, weight, shifted, out, lse,
                block_table=table, cache_seqlens=seq, query_lens_cpu=[n],
                seq_lens_cpu=[length], softmax_scale=128**-0.5,
            )
            prefilled = torch.empty_like(gate)
            gate_sink(out, gate, lse.t(), sinks, prefilled)
            check("prefill", prefilled, ref)


def check(name, result, ref):
    cosine = F.cosine_similarity(result.float().flatten(), ref.flatten(), dim=0).item()
    print(f"  {name} q={len(result)} cosine={cosine:.8f}")
    assert cosine > 0.999


if __name__ == "__main__":
    test_correctness()
    print("PASS")
