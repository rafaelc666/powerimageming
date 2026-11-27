#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_ref_leve.py — M5 debug por componente (~1.6 GB, régua do ZCode vivo).

Carrega SÓ x_embedder + noise_refiner.0/1 (bf16→fp32), replica o patchify do
Ming path (main + ref com posições 33/34 no eixo t) e dumpa os intermediários
(m5l-*.bin). O C dumpa os mesmos (m5c-*.bin) — comparação elemento a elemento
localiza o módulo que diverge, sem os 12 GB."""
import sys
from pathlib import Path

import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

from safetensors.torch import safe_open  # noqa: E402
import sys as _s
_s.argv.append("--cpu")                        # o caminho oficial do comfy pra CPU
import comfy.ops  # noqa: E402
from comfy.ldm.lumina.model import JointTransformerBlock  # noqa: E402
from comfy.ldm.flux.layers import EmbedND  # noqa: E402

PESOS = BB / "ComfyUI/models/diffusion_models/ming_image_0.1_design_bf16.safetensors"
TOOLS = BB / "motor-c/tools"
DIM, HEADS, HD = 3840, 30, 128

torch.set_num_threads(4)

ops = comfy.ops.pick_operations(torch.float32, torch.float32,
                                fp8_optimizations=False, model_config=None)

# --- pesos: t_embedder + x_embedder + os 2 blocos do noise_refiner (~1.1 GB fp32) ---
with safe_open(str(PESOS), framework="pt") as f:
    w = {k: f.get_tensor(k).float() for k in f.keys()
         if k.startswith(("t_embedder", "x_embedder", "noise_refiner.0.", "noise_refiner.1."))}

# --- inputs (os mesmos do stage 10 do C) ---
x = torch.frombuffer(bytearray(open(TOOLS / "m3-latente-torch.bin", "rb").read()),
                     dtype=torch.float32).reshape(1, 16, 16, 16).clone()
mu = torch.frombuffer(bytearray(open(TOOLS / "m5-ref-latente-torch.bin", "rb").read()),
                      dtype=torch.float32).reshape(1, 16, 16, 16).clone()
ref = mu * 8.0064
from comfy.ldm.modules.diffusionmodules.mmdit import TimestepEmbedder  # noqa: E402
tem = TimestepEmbedder(1024, frequency_embedding_size=256, output_size=256, operations=ops)
tem.load_state_dict({k.split("t_embedder.", 1)[1]: v for k, v in w.items()
                     if k.startswith("t_embedder.")})
with torch.no_grad():
    temb_in = tem(torch.tensor([0.5]) * 1000.0, torch.float32)
print(f"x {float(x.norm()):.4f} | ref {float(ref.norm()):.4f} | temb {float(temb_in[0].norm()):.4f}",
      flush=True)

# --- patchify (main + ref) + x_embedder ---
pH = pW = 2
Ht, Wt = 16 // pH, 16 // pW


def patchify(t):
    return t.view(1, 16, Ht, pH, Wt, pW).permute(0, 2, 4, 3, 5, 1).reshape(1, Ht * Wt, 64)


pat_main = patchify(x)
pat_ref = patchify(ref)
emb_main = torch.nn.functional.linear(pat_main, w["x_embedder.weight"], w["x_embedder.bias"])
emb_ref = torch.nn.functional.linear(pat_ref, w["x_embedder.weight"], w["x_embedder.bias"])
print(f"pós-embed: main {float(emb_main[0].norm()):.4f} | ref {float(emb_ref[0].norm()):.4f}",
      flush=True)
emb_main[0].contiguous().numpy().tofile(TOOLS / "m5l-embed-main.bin")
emb_ref[0].contiguous().numpy().tofile(TOOLS / "m5l-embed-ref.bin")

# --- posições + freqs (main 33, ref 34) ---
nd = EmbedND(dim=HD, theta=256, axes_dim=[32, 48, 48])
posx = torch.zeros(1, 2 * Ht * Wt, 3)
posx[0, :Ht * Wt, 0] = 33.0
posx[0, Ht * Wt:, 0] = 34.0
for i in range(Ht * Wt):
    hi, wj = i // Wt, i % Wt
    posx[0, i, 1] = hi
    posx[0, i, 2] = wj
    posx[0, Ht * Wt + i, 1] = hi
    posx[0, Ht * Wt + i, 2] = wj
fx = nd(posx).movedim(1, 2)
print(f"freqs: {tuple(fx.shape)} norma {float(fx.norm()):.4f}", flush=True)
(TOOLS / "m5l-freqs.bin").write_bytes(fx.contiguous().numpy().tobytes())

# --- caminho do CAP: cap_embedder + context_refiner.0/1 (element-wise) ---
with safe_open(str(PESOS), framework="pt") as f:
    wcap = {k: f.get_tensor(k).float() for k in f.keys()
            if k.startswith(("cap_embedder", "context_refiner"))}
ctx = torch.frombuffer(bytearray(open(TOOLS / "oraculo-ctx.bin", "rb").read()),
                       dtype=torch.float32).clone().reshape(1, 32, 2560)
with torch.no_grad():
    import comfy.ldm.lumina.model as _lm
capn = _lm.RMS_norm(2560, eps=1e-5) if hasattr(_lm, 'RMS_norm') else None
# a RMS_norm do NextDiT: ops.RMSNorm no cap_embedder — usa a classe do ops
capn = ops.RMSNorm(2560, eps=1e-5, elementwise_affine=True)
capn.load_state_dict({"weight": wcap["cap_embedder.0.weight"]})
cn = capn(ctx)
print(f"cap pós-norm: {float(cn.detach()[0].norm()):.4f}", flush=True)
ce = torch.nn.functional.linear(cn, wcap["cap_embedder.1.weight"], wcap["cap_embedder.1.bias"])
print(f"cap pós-embedder: {float(ce.detach()[0].norm()):.4f}", flush=True)
ce.detach()[0].contiguous().numpy().tofile(TOOLS / "m5l-cap-embed.bin")

ndc = EmbedND(dim=HD, theta=256, axes_dim=[32, 48, 48])
posc = torch.zeros(1, 32, 3)
posc[0, :, 0] = torch.arange(1, 33, dtype=torch.float32)
fcc = ndc(posc).movedim(1, 2)
capx = ce
for bi in (0, 1):
    blk = JointTransformerBlock(bi, DIM, HEADS, HEADS, 256, 8.0 / 3.0, 1e-5,
                                qk_norm=True, modulation=False,
                                z_image_modulation=True,
                                operation_settings={"operations": ops, "device": None,
                                                    "dtype": None})
    if bi == 0:
        _int = {}
        blk.attention_norm1.register_forward_hook(
            lambda m, i, o: _int.__setitem__('n1', o.detach().clone()))
        blk.attention.register_forward_hook(
            lambda m, i, o: _int.__setitem__('attn', o.detach().clone()))
        blk.attention_norm2.register_forward_hook(
            lambda m, i, o: _int.__setitem__('n2', o.detach().clone()))
        blk.ffn_norm2.register_forward_hook(
            lambda m, i, o: _int.__setitem__('n2b', o.detach().clone()))
    sd = {k.split(f"context_refiner.{bi}.", 1)[1]: v for k, v in wcap.items()
          if k.startswith(f"context_refiner.{bi}.")}
    faltam, _ = blk.load_state_dict(sd, strict=False)
    print(f"ctxref.{bi}: {len(sd)} pesos | faltando {len(faltam)}", flush=True)
    with torch.no_grad():
        capx = blk(capx, None, fcc, None)
    print(f"cap pós ctxref.{bi}: {float(capx.detach()[0].norm()):.4f}", flush=True)
    if bi == 0:
        capx.detach()[0].contiguous().numpy().tofile(TOOLS / "m5l-ctxref0.bin")
    if bi == 0:
        for k, v in _int.items():
            print(f"  ctx0.{k}: {float(v[0].norm()):.4f}", flush=True)
            v[0].contiguous().numpy().tofile(TOOLS / f"m5l-ctx0-{k}.bin")
capx.detach()[0].contiguous().numpy().tofile(TOOLS / "m5l-capout.bin")

# --- noise_refiner.0 e .1 (classes oficiais) sobre os 128 tokens ---
img = torch.cat([emb_main, emb_ref], dim=1)  # [1, 128, 3840]
for bi in (0, 1):
    blk = JointTransformerBlock(bi, DIM, HEADS, HEADS, 256, 8.0 / 3.0, 1e-5,
                                qk_norm=True, modulation=True,
                                z_image_modulation=True,
                                operation_settings={"operations": ops, "device": None,
                                                    "dtype": None})
    sd = {k.split(f"noise_refiner.{bi}.", 1)[1]: v for k, v in w.items()
          if k.startswith(f"noise_refiner.{bi}.")}
    faltam, _ = blk.load_state_dict(sd, strict=False)
    print(f"nr.{bi}: {len(sd)} pesos | faltando {len(faltam)}", flush=True)
    with torch.no_grad():
        img = blk(img, None, fx, temb_in)
    print(f"pós nr.{bi}: total {float(img[0].norm()):.4f} | "
          f"main {float(img[0,:64].norm()):.4f} | ref {float(img[0,64:].norm()):.4f}",
          flush=True)
    img[0].contiguous().numpy().tofile(TOOLS / f"m5l-nr{bi}.bin")
print("dumps m5l-*.bin ok", flush=True)
