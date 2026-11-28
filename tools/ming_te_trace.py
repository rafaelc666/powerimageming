#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_te_trace.py — oráculo do THINKER (TE V2) por componente, fidelidade 1:1 com
comfy/text_encoders/ming_image.py. Dumps .bin f32 cru no padrão da casa (mtk-*.bin)
para o ming_think.c comparar elemento a elemento (método M5/compara-m5.py).

Fluxo real (texto-only, sem imagem de referência):
  template "<role>SYSTEM</role>…<role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>"
           + "<image><imagePatch></image>"
  → o <imagePatch> (id 157157) é UM token substituído pelos 256 query_tokens
  → seq = [tokens_antes] + 256 queries + [tokens_depois]  (tail causal: não afeta nada antes,
    mantido por fidelidade de posições)
  → M-RoPE: texto t=h=w=pos; bloco query = 1 posição temporal (t=start), w espalha arange(256)-127
  → captures ANTES das camadas 5 e 12 + norm final (3 × [seq][2048])
  → cap_feats = hidden[:, start:start+256] (vai pro connector, F2d)
  → direct = capturas[:, :start-1] (vai pra proj_directvlm, F2d)
"""
import json, math, struct, sys
from pathlib import Path
import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
TE = BB / "ComfyUI/models/text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors"
OUT = BB / "motor-c/tools"
sys.path.insert(0, str(BB / "ComfyUI"))

PROMPT = "banho e tosa com agendamento online"
IMAGE_PATCH_TOKEN = 157157
IMAGE_BLOCK = "<image><imagePatch></image>"
TEMPLATE = ("<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>"
            "<role>HUMAN</role>{}<|role_end|><role>ASSISTANT</role>" + IMAGE_BLOCK)

# --- tokenizer (mesma fonte do F2b: tokenizer_json embutido no safetensors) ---
from tokenizers import Tokenizer
with open(TE, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    hdr = json.loads(f.read(n))
tj = hdr['tokenizer_json']
s, e = tj['data_offsets']
with open(TE, 'rb') as f:
    f.seek(8 + n + s)
    tok_json = json.loads(f.read(e - s).decode('utf-8'))
tok = Tokenizer.from_str(json.dumps(tok_json))
full_ids = tok.encode(TEMPLATE.format(PROMPT), add_special_tokens=False).ids
patch_pos = [i for i, t in enumerate(full_ids) if t == IMAGE_PATCH_TOKEN]
assert len(patch_pos) == 1, f"esperava 1 imagePatch, achei {patch_pos}"
start = patch_pos[0]
N_text = start  # tokens de texto antes do bloco
print(f"[trace] template+prompt: {len(full_ids)} ids | patch em {start} | texto={N_text} ids")

# --- seq real: texto + 256 queries + tail ---
from safetensors.torch import safe_open
f = safe_open(str(TE), framework="pt")
def W(k): return f.get_tensor(k).float()

qt = W("query_tokens")                                   # [256][2048]
tail_ids = full_ids[start + 1:]
emb = W("thinker.embed_tokens.weight")
parts = [emb[torch.tensor(full_ids[:start])], qt]
if tail_ids:
    parts.append(emb[torch.tensor(tail_ids)])
x = torch.cat(parts, dim=0)
seq = x.shape[0]
def dump(name, tensor):
    (OUT / f"mtk-{name}.bin").write_bytes(tensor.detach().float().contiguous().numpy().tobytes())
dump("x0", x)
print(f"[trace] seq={seq} (texto {start} + queries 256 + tail {len(tail_ids)}) | norma x0: {float(x.norm()):.4f}")

# --- M-RoPE (BailingMoeV2.freqs_cis com blocks=[(start,1,256)]) ---
rope_dim, theta = 64, 600000.0
inv = 1.0 / (theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32) / rope_dim))  # [32]
t = torch.arange(seq, dtype=torch.float32)
t[start + 256:] -= 255          # o bloco ocupa UMA posição temporal
h = t.clone(); w = t.clone()
t[start:start + 256] = float(start)
h[start:start + 256] = float(start)   # gh=1
w[start:start + 256] = float(start) + torch.arange(256, dtype=torch.float32) - 127.0
freqs = t[:, None] * inv[None, :]                          # [seq][32]
freqs[:, 0:24:2] = h[:, None] * inv[None, 0:24:2]          # 12 freqs do eixo h
freqs[:, 1:24:2] = w[:, None] * inv[None, 1:24:2]          # 12 freqs do eixo w
cos = torch.cat((freqs, freqs), dim=-1).cos()              # [seq][64]
sin = freqs.sin()                                          # [seq][32]

def partial_rope(q, k):
    # apply_partial_rope: rotação nos 64 primeiros dims, split-half NeoX
    # M = [[cos, -sin], [sin, cos]] · coluna (x1, x2), x1=dims 0-31, x2=dims 32-63
    q1, q2 = q[..., :32], q[..., 32:64]
    k1, k2 = k[..., :32], k[..., 32:64]
    q1o = q1 * cos[..., :32] - q2 * sin
    q2o = q2 * cos[..., 32:] + q1 * sin
    k1o = k1 * cos[..., :32] - k2 * sin
    k2o = k2 * cos[..., 32:] + k1 * sin
    q = torch.cat([q1o, q2o, q[..., 64:]], dim=-1)
    k = torch.cat([k1o, k2o, k[..., 64:]], dim=-1)
    return q, k

def attn_heads(hidden_states, layer):
    qkv = (hidden_states @ W(f"thinker.layers.{layer}.attention.query_key_value.weight").T).float()
    qkv = qkv.view(seq, 24, 128).transpose(0, 1)  # [24][seq][128]
    xq, xk, xv = qkv[:16], qkv[16:20], qkv[20:24]
    xq = torch.nn.functional.rms_norm(xq, (128,), W(f"thinker.layers.{layer}.attention.q_norm.weight"), 1e-6)
    xk = torch.nn.functional.rms_norm(xk, (128,), W(f"thinker.layers.{layer}.attention.k_norm.weight"), 1e-6)
    xq, xk = partial_rope(xq, xk)
    xk = xk.repeat_interleave(4, dim=0)  # GQA: kv head j atende q heads 4j..4j+3
    xv = xv.repeat_interleave(4, dim=0)
    scale = 1.0 / math.sqrt(128)
    scores = torch.einsum('hsd,htd->hst', xq, xk) * scale
    mask = torch.full((seq, seq), torch.finfo(torch.float32).min / 4).triu_(1)
    scores = scores + mask
    attn = torch.softmax(scores, dim=-1)
    out = torch.einsum('hst,htd->hsd', attn, xv)  # [16][seq][128]
    return out.permute(1, 0, 2).reshape(seq, 2048)

def dense_mlp(hh, layer):
    g = hh @ W(f"thinker.layers.{layer}.mlp.gate_proj.weight").T
    u = hh @ W(f"thinker.layers.{layer}.mlp.up_proj.weight").T
    return (torch.nn.functional.silu(g) * u) @ W(f"thinker.layers.{layer}.mlp.down_proj.weight").T

def moe(hh, layer):
    scores = torch.sigmoid(hh.float() @ W(f"thinker.layers.{layer}.mlp.gate.proj.weight").T.float())
    bias = W(f"thinker.layers.{layer}.mlp.gate.expert_bias")
    routing = scores + bias
    grouped = routing.view(seq, 8, 32)
    g2 = grouped.topk(2, dim=-1)[0].sum(dim=-1)
    gidx = torch.topk(g2, k=4, dim=-1, sorted=False)[1]
    gmask = torch.zeros(seq, 8, dtype=torch.bool).scatter_(1, gidx, True)
    masked = grouped.masked_fill(~gmask.unsqueeze(-1), float("-inf")).view(seq, -1)
    tidx = torch.topk(masked, k=8, dim=-1, sorted=False)[1]
    tw = torch.gather(scores, 1, tidx)
    tw = tw / (tw.sum(dim=-1, keepdim=True) + 1e-20) * 2.5
    gu = f.get_tensor(f"thinker.layers.{layer}.mlp.experts.gate_up_proj.weight")   # bf16 [256][1024][2048]
    dn = f.get_tensor(f"thinker.layers.{layer}.mlp.experts.down_proj.weight")      # bf16 [256][2048][512]
    out = torch.zeros(seq, 2048)
    # agrupado por expert (mesma soma de moe_experts_forward)
    for e in range(256):
        rows = (tidx == e).nonzero(as_tuple=True)[0]
        if rows.numel() == 0:
            continue
        xs = hh[rows].float()
        wf = gu[e].float()
        g, u = xs @ wf[:512].T, xs @ wf[512:].T
        w_e = (tw[rows] * (tidx[rows] == e)).sum(dim=1, keepdim=True)  # peso do expert e (≤1 slot/token)
        out[rows] += w_e * ((torch.nn.functional.silu(g) * u) @ dn[e].float().T)
    sh_g = hh @ W(f"thinker.layers.{layer}.mlp.shared_experts.gate_proj.weight").T
    sh_u = hh @ W(f"thinker.layers.{layer}.mlp.shared_experts.up_proj.weight").T
    sh = (torch.nn.functional.silu(sh_g) * sh_u) @ W(f"thinker.layers.{layer}.mlp.shared_experts.down_proj.weight").T
    return out + sh

captured = []
for i in range(20):
    if i in (5, 12):
        captured.append(x.clone())
        dump(f"cap{i}", x)
        print(f"[trace] captura L{i} (entrada): norma {float(x.norm()):.4f}")
    hpre = torch.nn.functional.rms_norm(x, (2048,), W(f"thinker.layers.{i}.input_layernorm.weight"), 1e-6)
    a = attn_heads(hpre, i)
    x = x + a @ W(f"thinker.layers.{i}.attention.dense.weight").T
    if i == 0:
        dump("attn0", a)
    hpre = torch.nn.functional.rms_norm(x, (2048,), W(f"thinker.layers.{i}.post_attention_layernorm.weight"), 1e-6)
    if i == 0:
        m = dense_mlp(hpre, i)
        dump("mlp0", m)
    else:
        m = moe(hpre, i)
        if i == 1:
            dump("moe1", m)
    x = x + m
    dump(f"L{i}", x)
    print(f"[trace] L{i} pós-mlp: norma {float(x.norm()):.4f}")
x = torch.nn.functional.rms_norm(x, (2048,), W("thinker.norm.weight"), 1e-6)
captured.append(x)
dump("fin", x)
print(f"[trace] final norm: {float(x.norm()):.4f}")

# ================= CONNECTOR (F2d) — MingConnector + proj_in/out + direct =====
# ref: ming_image.py MingConnector (TransformerBlock da llama.py, mask=None,
# rope FULL θ=1M, q/k/v separados COM bias, GQA 12Q/2KV) + proj_in + proj_out.
CAPS = 256
hidden_caps = x[start:start + CAPS]                        # [256][2048]
cn = torch.nn.functional.linear(hidden_caps, W("proj_in.weight"), W("proj_in.bias"))
print(f"[trace] cn0 pós-proj_in: {float(cn.norm()):.4f}")
dump("cn-in", cn)

pos = torch.arange(CAPS, dtype=torch.float32).unsqueeze(0)
invf = 1.0 / (1000000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128))
fqs = (invf[None, :, None].expand(1, -1, 1) @ pos[:, None, :]).transpose(1, 2)[0]  # [256][64]
ccos = torch.cat((fqs, fqs), dim=-1).cos()                 # [256][128]
csin = fqs.sin()                                           # [256][64]

def conn_rope(q, k):
    # rope FULL (64 pares) split-half NeoX — mesma matemática do thinker
    q1, q2 = q[..., :64], q[..., 64:]
    k1, k2 = k[..., :64], k[..., 64:]
    qo = torch.cat([q1 * ccos[..., :64] - q2 * csin, q2 * ccos[..., 64:] + q1 * csin], dim=-1)
    ko = torch.cat([k1 * ccos[..., :64] - k2 * csin, k2 * ccos[..., 64:] + k1 * csin], dim=-1)
    return qo, ko

def conn_attn(hc, li):
    q = torch.nn.functional.linear(hc, W(f"connector.layers.{li}.self_attn.q_proj.weight"), W(f"connector.layers.{li}.self_attn.q_proj.bias"))
    k = torch.nn.functional.linear(hc, W(f"connector.layers.{li}.self_attn.k_proj.weight"), W(f"connector.layers.{li}.self_attn.k_proj.bias"))
    v = torch.nn.functional.linear(hc, W(f"connector.layers.{li}.self_attn.v_proj.weight"), W(f"connector.layers.{li}.self_attn.v_proj.bias"))
    q = q.view(CAPS, 12, 128).transpose(0, 1)  # [12][256][128]
    k = k.view(CAPS, 2, 128).transpose(0, 1)
    v = v.view(CAPS, 2, 128).transpose(0, 1)
    q, k = conn_rope(q, k)
    k = k.repeat_interleave(6, dim=0)  # GQA 12/2
    v = v.repeat_interleave(6, dim=0)
    scores = torch.einsum('hsd,htd->hst', q, k) / math.sqrt(128)
    attn = torch.softmax(scores, dim=-1)                       # SEM máscara causal
    out = torch.einsum('hst,htd->hsd', attn, v)
    return out.transpose(0, 1).reshape(CAPS, 1536)

for li in range(28):
    hc = torch.nn.functional.rms_norm(cn, (1536,), W(f"connector.layers.{li}.input_layernorm.weight"), 1e-6)
    a = conn_attn(hc, li)
    cn = cn + torch.nn.functional.linear(a, W(f"connector.layers.{li}.self_attn.o_proj.weight"))
    hc = torch.nn.functional.rms_norm(cn, (1536,), W(f"connector.layers.{li}.post_attention_layernorm.weight"), 1e-6)
    g = hc @ W(f"connector.layers.{li}.mlp.gate_proj.weight").T
    u = hc @ W(f"connector.layers.{li}.mlp.up_proj.weight").T
    cn = cn + ((torch.nn.functional.silu(g) * u) @ W(f"connector.layers.{li}.mlp.down_proj.weight").T)
    dump(f"cn{li}", cn)
    print(f"[trace] cn{li}: {float(cn.norm()):.4f}")
cn = torch.nn.functional.rms_norm(cn, (1536,), W("connector.norm.weight"), 1e-6)
caps = torch.nn.functional.linear(cn, W("proj_out.weight"), W("proj_out.bias"))  # [256][2560]
dump("caps", caps)
print(f"[trace] caps (cap_feats): norma {float(caps.norm()):.4f}")

# direct: capturas [:, :start-1] empilhadas na feature → RMSNorm(eps 1e-5) → Linear
cut = start - 1
direct = torch.cat([c[:cut] for c in captured], dim=-1)      # [cut][6144]
direct = torch.nn.functional.rms_norm(direct, (6144,), W("proj_directvlm.0.weight"), 1e-5)
direct = torch.nn.functional.linear(direct, W("proj_directvlm.1.weight"), W("proj_directvlm.1.bias"))
dump("direct", direct)
print(f"[trace] direct: [{cut}][3840] norma {float(direct.norm()):.4f}")
print(f"[trace] ctx do DiT = cat(cap_embedder(caps), direct) = [{CAPS + cut}][3840]")
print("[trace] dumps mtk-*.bin prontos")
