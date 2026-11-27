#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_oracle_leve.py — oráculo POR COMPONENTE (~100 MB de RAM, não 12 GB).

Carrega via safe_open SÓ os tensores do cap_embedder + context_refiner.0,
monta as classes oficiais (lumina/model.py) e roda o bloco com o MESMO
input do motor C (tools/oraculo-ctx.bin). Imprime as normas intermediárias
que o C imprime (M2dq/M2dc) — comparação direta, máquina segura.
"""
import sys
from pathlib import Path

import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

from safetensors.torch import safe_open  # noqa: E402
import comfy.ops  # noqa: E402
from comfy.ldm.lumina.model import JointTransformerBlock  # noqa: E402
from comfy.ldm.flux.layers import EmbedND  # noqa: E402

PESOS = BB / "ComfyUI/models/diffusion_models/ming_image_0.1_design_bf16.safetensors"
NCAP, DIM, HEADS, HD = 32, 3840, 30, 128

torch.set_num_threads(4)  # máquina segura: 4 threads, não 8

# --- pesos sob demanda ---
tens = {}
with safe_open(str(PESOS), framework="pt") as f:
    chaves = [k for k in f.keys() if k.startswith(("cap_embedder", "context_refiner.0."))]
    for k in chaves:
        tens[k] = f.get_tensor(k).float()
print(f"leves carregados: {len(tens)} tensores")

# --- t_embedder (temb — só pra conferir com o C: 7.1248) ---
tw = {}
with safe_open(str(PESOS), framework="pt") as f:
    for k in ("t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias",
              "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias"):
        tw[k] = f.get_tensor(k).float()
t_in = torch.tensor([500.0])
half = 128
freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, dtype=torch.float32) / half)
t0 = torch.cat([torch.cos(t_in * freqs), torch.sin(t_in * freqs)])
temb = torch.nn.functional.linear(torch.nn.functional.silu(
    torch.nn.functional.linear(t0, tw["t_embedder.mlp.0.weight"], tw["t_embedder.mlp.0.bias"])),
    tw["t_embedder.mlp.2.weight"], tw["t_embedder.mlp.2.bias"])
print(f"[leve] norma t0: {float(t0.norm()):.4f}")
print(f"[leve] norma temb: {float(temb[0].float().norm()):.4f}")
from comfy.ldm.modules.diffusionmodules.mmdit import TimestepEmbedder
import comfy.ops as _ops2
ops = _ops2.pick_operations(torch.float32, torch.float32, fp8_optimizations=False, model_config=None)
tem = TimestepEmbedder(1024, frequency_embedding_size=256, output_size=256, operations=ops)
sdt = {k.split("t_embedder.",1)[1]: v for k, v in tw.items()}
tem.load_state_dict(sdt)
with torch.no_grad():
    temb_mod = tem(torch.tensor([0.5]) * 1000.0, torch.float32)
    print(f"[M2dt] temb via modulo: {float(temb_mod[0].float().norm()):.4f}")
    print(f"[M2dt2] temb 0-7: {[round(float(v),6) for v in temb_mod[0,:8]]}")
    _h = torch.nn.functional.silu(torch.nn.functional.linear(t0, tw["t_embedder.mlp.0.weight"], tw["t_embedder.mlp.0.bias"]))
    print(f"[M2dt] pos-mlp0-silu: {float(_h.norm()):.4f}")
    from comfy.ldm.modules.diffusionmodules.util import timestep_embedding as _tse
    tfreq = _tse(torch.tensor([500.0]), 256, max_period=10000)
    print(f"[M2du] tfreq norm: {float(tfreq.norm()):.4f} | maxdiff t0: {float((tfreq[0]-t0).abs().max()):.6f}")

# --- cap_embedder ---
ctx = torch.frombuffer(bytearray(open(BB / "motor-c/tools/oraculo-ctx.bin", "rb").read()),
                       dtype=torch.float32).reshape(1, NCAP, 2560).clone()
cap = torch.nn.functional.linear(
    torch.nn.functional.rms_norm(ctx, (2560,), tens["cap_embedder.0.weight"], 1e-5),
    tens["cap_embedder.1.weight"], tens["cap_embedder.1.bias"])
_rn = torch.nn.functional.rms_norm(ctx, (2560,), tens["cap_embedder.0.weight"], 1e-5)
print(f"[M2dr] rmsnorm0-4: {_rn[0,0,0].item():.6f} {_rn[0,0,1].item():.6f} {_rn[0,0,2].item():.6f} {_rn[0,0,3].item():.6f} | norma: {float(_rn[0].norm()):.4f}")
_lnb = torch.nn.functional.linear(_rn, tens["cap_embedder.1.weight"], tens["cap_embedder.1.bias"])
_bb = tens["cap_embedder.1.bias"]
print(f"[M2db2] bias0-4: {_bb[0].item():.6f} {_bb[1].item():.6f} {_bb[2].item():.6f} {_bb[3].item():.6f} | norma bias: {float(_bb.norm()):.4f}")
print(f"[M2dvb] token1 linear COM bias 0-4: {_lnb[0,1,0].item():.6f} {_lnb[0,1,1].item():.6f} {_lnb[0,1,2].item():.6f} {_lnb[0,1,3].item():.6f} | norma tok1: {float(_lnb[0,1].norm()):.4f}")
print(f"[M2db2] cap com bias (32 tokens): {float(_lnb[0].float().norm()):.4f}")
_ln = torch.nn.functional.linear(_rn, tens["cap_embedder.1.weight"])
print(f"[M2dr] linear0-4: {_ln[0,0,0].item():.6f} {_ln[0,0,1].item():.6f} {_ln[0,0,2].item():.6f} {_ln[0,0,3].item():.6f} | norma: {float(_ln[0].norm()):.4f}")
print(f"[M2dr] ctx0-4: {ctx[0,0,0].item():.6f} {ctx[0,0,1].item():.6f} {ctx[0,0,2].item():.6f} {ctx[0,0,3].item():.6f}")
print(f"[M2dr] rmsnorm4-12: {_rn[0,0,4].item():.6f} {_rn[0,0,5].item():.6f} {_rn[0,0,6].item():.6f} {_rn[0,0,7].item():.6f} {_rn[0,0,8].item():.6f} {_rn[0,0,9].item():.6f} {_rn[0,0,10].item():.6f} {_rn[0,0,11].item():.6f}")
print(f"[M2dr] norma parcial 100: {float(_rn[0,0,:100].norm()):.4f} | ctx4-8: {ctx[0,0,4].item():.6f} {ctx[0,0,5].item():.6f} {ctx[0,0,6].item():.6f} {ctx[0,0,7].item():.6f}")
_w = tens["cap_embedder.0.weight"]
print(f"[M2dw] peso100-107: {_w[100].item():.6f} {_w[101].item():.6f} {_w[102].item():.6f} {_w[103].item():.6f} {_w[104].item():.6f} {_w[105].item():.6f} {_w[106].item():.6f} {_w[107].item():.6f}")
print(f"[M2dw] ctx100-107: {ctx[0,0,100].item():.6f} {ctx[0,0,101].item():.6f} {ctx[0,0,102].item():.6f} {ctx[0,0,103].item():.6f} {ctx[0,0,104].item():.6f} {ctx[0,0,105].item():.6f} {ctx[0,0,106].item():.6f} {ctx[0,0,107].item():.6f}")
print(f"[M2dv] token1 rmsnorm0-4: {_rn[0,1,0].item():.6f} {_rn[0,1,1].item():.6f} {_rn[0,1,2].item():.6f} {_rn[0,1,3].item():.6f} | norma tok1: {float(_rn[0,1].norm()):.4f}")
print(f"[M2dv] token1 linear0-4: {_ln[0,1,0].item():.6f} {_ln[0,1,1].item():.6f} {_ln[0,1,2].item():.6f} {_ln[0,1,3].item():.6f} | norma tok1: {float(_ln[0,1].norm()):.4f}")
print(f"[M2dv] token1 ctx0-4: {ctx[0,1,0].item():.6f} {ctx[0,1,1].item():.6f} {ctx[0,1,2].item():.6f} {ctx[0,1,3].item():.6f}")
print(f"[M2dw] rmsnorm100-107: {_rn[0,0,100].item():.6f} {_rn[0,0,101].item():.6f} {_rn[0,0,102].item():.6f} {_rn[0,0,103].item():.6f} {_rn[0,0,104].item():.6f} {_rn[0,0,105].item():.6f} {_rn[0,0,106].item():.6f} {_rn[0,0,107].item():.6f}")
print(f"[M2dw] peso norma total: {float(_w.norm()):.4f} | max abs: {_w.abs().max().item():.4f}")
print(f"[leve] norma cap (pré-refiner): {float(cap[0].float().norm()):.4f}")

# --- posições + freqs (EmbedND oficial) ---
nd = EmbedND(dim=128, theta=256, axes_dim=[32, 48, 48])
pos = torch.zeros(1, NCAP, 3)
pos[0, :, 0] = torch.arange(NCAP) + 1.0
freqs_cis = nd(pos).movedim(1, 2)

# --- bloco context_refiner.0 (classe oficial, não modulado) ---
ops = comfy.ops.pick_operations(torch.float32, torch.float32,
                                fp8_optimizations=False, model_config=None)
blk = JointTransformerBlock(0, DIM, HEADS, HEADS, 256, 8.0 / 3.0, 1e-5,
                            qk_norm=True, modulation=False,
                            z_image_modulation=True,
                            operation_settings={"operations": ops, "device": None, "dtype": None})
sd = {k.split("context_refiner.0.", 1)[1]: v for k, v in tens.items()
      if k.startswith("context_refiner.0.")}
faltam, _ = blk.load_state_dict(sd, strict=False)
print(f"bloco: {len(sd)} pesos | faltando {len(faltam)}")

with torch.no_grad():
    nh = blk.attention_norm1(cap)
    qkv = blk.attention.qkv(nh)
    print(f"[leve] qkv out: {float(qkv[0].float().norm()):.4f}")
    xq = qkv[:, :, :HEADS * HD].view(1, NCAP, HEADS, HD)
    xq_n = blk.attention.q_norm(xq)
    attn_out = blk.attention(nh, None, freqs_cis)
    x = cap + blk.attention_norm2(attn_out)
    print(f"[leve] pos-attn-resid: {float(x[0].float().norm()):.4f}")
    x = x + blk.ffn_norm2(blk.feed_forward(blk.ffn_norm1(x)))
    print(f"[leve] pos-ffn-resid: {float(x[0].float().norm()):.4f}")
    print(f"[leve] bloco out: {float(x[0].float().norm()):.4f}")

# ---------- lado imagem: patchify + x_embedder + posições + noise_refiner.0 ----------
with safe_open(str(PESOS), framework="pt") as f:
    imgw = {k: f.get_tensor(k).float() for k in f.keys()
            if k.startswith(("x_embedder", "noise_refiner.0."))}
print(f"leves imagem: {len(imgw)} tensores")

xb = torch.frombuffer(bytearray(open(BB / "motor-c/tools/oraculo-x.bin", "rb").read()),
                      dtype=torch.float32).reshape(1, 16, 16, 16).clone()
pH = pW = 2
Ht, Wt = 16 // pH, 16 // pW
pats = xb.view(1, 16, Ht, pH, Wt, pW).permute(0, 2, 4, 3, 5, 1).reshape(1, Ht * Wt, 64)
img = torch.nn.functional.linear(pats, imgw["x_embedder.weight"], imgw["x_embedder.bias"])
print(f"[leve] norma img (pré-refiner): {float(img[0].float().norm()):.4f}")

nd2 = EmbedND(dim=128, theta=256, axes_dim=[32, 48, 48])
posx = torch.zeros(1, Ht * Wt, 3)
posx[0, :, 0] = 33.0
posx[0, :, 1] = torch.arange(Ht, dtype=torch.float32).view(-1, 1).repeat(1, Wt).flatten()
posx[0, :, 2] = torch.arange(Wt, dtype=torch.float32).view(1, -1).repeat(Ht, 1).flatten()
fx = nd2(posx).movedim(1, 2)

blk2 = JointTransformerBlock(0, DIM, HEADS, HEADS, 256, 8.0 / 3.0, 1e-5,
                             qk_norm=True, modulation=True,
                             z_image_modulation=True,
                             operation_settings={"operations": ops, "device": None, "dtype": None})
sd2 = {k.split("noise_refiner.0.", 1)[1]: v for k, v in imgw.items()
       if k.startswith("noise_refiner.0.")}
faltam2, _ = blk2.load_state_dict(sd2, strict=False)
print(f"bloco img: {len(sd2)} pesos | faltando {len(faltam2)}")
temb_in = temb_mod  # o temb CORRETO (via módulo TimestepEmbedder, norma 7.1248)
_hooks_normas = {}
def _hk(nome):
    def fn(mod, inp, out):
        t = out[0] if isinstance(out, tuple) else out
        _hooks_normas[nome] = float(t[0].float().norm())
    return fn
for nome, mod_ in [("norm1", blk2.attention_norm1), ("qkv", blk2.attention.qkv),
                   ("attn", blk2.attention), ("out", blk2.attention.out),
                   ("norm2", blk2.attention_norm2), ("ffn_norm1", blk2.ffn_norm1),
                   ("ffn", blk2.feed_forward), ("ffn_norm2", blk2.ffn_norm2)]:
    mod_.register_forward_hook(_hk(nome))
with torch.no_grad():
    _ada = blk2.adaLN_modulation(temb_in)[0]
_w2 = blk2.attention_norm2.weight
print(f"[M2dn2] norma wn (attention_norm2): {float(_w2.norm()):.4f} | rms: {float(_w2.float().pow(2).mean().sqrt()):.4f}")
with torch.no_grad():
    _o = blk2.attention.out(_attn_out_holder[0]) if False else None
    # norm2 aplicado à saída do out-proj (capturada pelo hook 'out')
    _opin = None
    _opout = _hooks_normas.get("out", 0)
    out = blk2(img, None, fx, temb_in)
    print(f"[leve] noise_refiner_0 out: {float(x[0].float().norm()):.4f}")
print("[M2dh]", {k: round(v,4) for k,v in _hooks_normas.items()})
_M = fx[0, :, 0, :, :]  # [64, 2, 2] matrices do token img (33,0,1)
_cos = torch.stack([_M[p,0,0] for p in range(8)])
_sin = torch.stack([_M[p,1,0] for p in range(8)])
print(f"[M2df] img tok(33,0,1) cos0-7: {_cos.tolist()}")
print(f"[M2df] img tok(33,0,1) sin0-7: {_sin.tolist()}")
