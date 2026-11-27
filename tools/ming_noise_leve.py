#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_noise_leve.py — oráculo do noise_refiner.0 (~100 MB), versão limpa.

Carrega SÓ os tensores do noise_refiner.0 + t_embedder + cap/x bins, monta as
classes oficiais e imprime: temb, ada (com gates), norm2 token0, residual,
saída do bloco — os mesmos pontos que o C imprime em [M2d*].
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
from comfy.ldm.modules.diffusionmodules.mmdit import TimestepEmbedder  # noqa: E402

PESOS = BB / "ComfyUI/models/diffusion_models/ming_image_0.1_design_bf16.safetensors"
NCAP, DIM, HEADS, HD = 32, 3840, 30, 128

torch.set_num_threads(4)

ops = comfy.ops.pick_operations(torch.float32, torch.float32,
                                fp8_optimizations=False, model_config=None)

# --- temb ---
tw = {}
with safe_open(str(PESOS), framework="pt") as f:
    for k in ("t_embedder.mlp.0.weight", "t_embedder.mlp.0.bias",
              "t_embedder.mlp.2.weight", "t_embedder.mlp.2.bias"):
        tw[k] = f.get_tensor(k).float()
tem = TimestepEmbedder(1024, frequency_embedding_size=256, output_size=256, operations=ops)
tem.load_state_dict({k.split("t_embedder.", 1)[1]: v for k, v in tw.items()})
temb_in = tem(torch.tensor([0.5]) * 1000.0, torch.float32)
print(f"[leve] temb norma: {float(temb_in[0].norm()):.4f} | 0-3: {temb_in[0,:3].tolist()}")

# --- img tokens (patchify + x_embedder) ---
with safe_open(str(PESOS), framework="pt") as f:
    imgw = {k: f.get_tensor(k).float() for k in f.keys()
            if k.startswith(("x_embedder", "noise_refiner.0."))}
xb = torch.frombuffer(bytearray(open(BB / "motor-c/tools/oraculo-x.bin", "rb").read()),
                      dtype=torch.float32).reshape(1, 16, 16, 16).clone()
pH = pW = 2
Ht, Wt = 16 // pH, 16 // pW
pats = xb.view(1, 16, Ht, pH, Wt, pW).permute(0, 2, 4, 3, 5, 1).reshape(1, Ht * Wt, 64)
img = torch.nn.functional.linear(pats, imgw["x_embedder.weight"], imgw["x_embedder.bias"])
print(f"[leve] img norma (pré-refiner): {float(img[0].norm()):.4f}")

# --- posições + freqs (pos 33,h,w) ---
nd2 = EmbedND(dim=128, theta=256, axes_dim=[32, 48, 48])
posx = torch.zeros(1, Ht * Wt, 3)
posx[0, :, 0] = 33.0
posx[0, :, 1] = torch.arange(Ht, dtype=torch.float32).view(-1, 1).repeat(1, Wt).flatten()
posx[0, :, 2] = torch.arange(Wt, dtype=torch.float32).view(1, -1).repeat(Ht, 1).flatten()
fx = nd2(posx).movedim(1, 2)

# --- noise_refiner.0 (classe oficial, modulado) ---
blk2 = JointTransformerBlock(0, DIM, HEADS, HEADS, 256, 8.0 / 3.0, 1e-5,
                             qk_norm=True, modulation=True,
                             z_image_modulation=True,
                             operation_settings={"operations": ops, "device": None, "dtype": None})
sd2 = {k.split("noise_refiner.0.", 1)[1]: v for k, v in imgw.items()
       if k.startswith("noise_refiner.0.")}
faltam2, _ = blk2.load_state_dict(sd2, strict=False)
print(f"bloco: {len(sd2)} pesos | faltando {len(faltam2)}")

_ada = blk2.adaLN_modulation(temb_in)[0]
print(f"[leve] ada norma: {float(_ada.norm()):.4f}")
print(f"[leve] gates 0-7: {[round(float(v), 6) for v in _ada[3840:3848]]}")
print(f"[leve] scale_msa 0-3: {[round(float(v), 6) for v in _ada[:4]]}")

with torch.no_grad():
    _cap = {}
    def _capout(mod, inp, out):
        _cap['out_proj'] = out[0].detach().clone()
    blk2.attention.out.register_forward_hook(_capout)
    _n2raw = {}
    def _capn2(mod, inp, out):
        _n2raw['n2'] = out[0].detach().clone()
    blk2.attention_norm2.register_forward_hook(_capn2)
    out = blk2(img, None, fx, temb_in)
    _op = _cap['out_proj']; _n2 = _n2raw['n2']
    for tk in (0, 1):
        print(f"[M2dn3] torch norm2 tok{tk} 0-3: {_n2[tk,0].item():.6f} {_n2[tk,1].item():.6f} {_n2[tk,2].item():.6f} {_n2[tk,3].item():.6f} | norma tok{tk}: {float(_n2[tk].norm()):.4f}")
    print(f"[M2dn3] torch out-proj tok1 0-3: {_op[1,0].item():.6f} {_op[1,1].item():.6f} | norma tok1: {float(_op[1].norm()):.4f}")
    print(f"[leve] noise_refiner_0 out: {float(out[0].float().norm()):.4f}")
