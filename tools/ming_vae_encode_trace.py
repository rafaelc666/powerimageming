#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_vae_encode_trace.py — M5: trace do ENCODE do VAE (imagem→latente).
LEVE (~200-400 MB). Dumps por estágio + o latente ref (mu) que entra no DiT.
Verifica também: o scale do wrapper comfy.sd.VAE.encode vs o mu bruto."""
import sys
from pathlib import Path

import numpy as np
import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

import comfy.sd  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

VAE = BB / "ComfyUI/models/vae/ming_image_vae_bf16.safetensors"
OUT = BB / "motor-c/tools"
torch.set_num_threads(4)

sd = load_file(str(VAE))
vae = comfy.sd.VAE(sd=sd)
m = vae.first_stage_model

# imagem sintética determinística RGBA 128×128 em [-1,1] (padrão estruturado)
rng = np.random.RandomState(51)
y, x = np.mgrid[0:128, 0:128]
base = np.stack([
    (np.sin(x / 9.0) + np.cos(y / 11.0)) * 0.4,
    (np.sin((x + y) / 14.0)) * 0.5,
    np.cos(x / 7.0) * 0.4 + 0.2,
    np.ones_like(x, dtype=float),
], axis=-1)  # [128,128,4]
base = np.clip(base, -1, 1).astype(np.float32)
img_bhwc = torch.from_numpy(base).unsqueeze(0)

# 1) caminho REAL do node (refs): vae.encode(imagem) — o wrapper do sd.py
z_wrap = vae.encode(img_bhwc).detach().float().cpu()
print(f"wrapper vae.encode: {tuple(z_wrap.shape)} norm={float(z_wrap.norm()):.4f}",
      flush=True)

# 2) mu bruto (first_stage_model.encode) p/ o trace por estágio
z5 = img_bhwc.permute(0, 3, 1, 2).unsqueeze(2).contiguous()  # [1,4,1,128,128]
z5 = z5.to(next(m.parameters()).device)                      # mesmo device dos pesos
targets = {}


def hook(name):
    def fn(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(o):
            print(f"{name:40s} {str(tuple(o.shape)):22s} norm={float(o.float().norm()):.4f}",
                  flush=True)
            targets[name] = o.detach().float().cpu().contiguous()
    return fn


def san(s):
    return s.strip().replace(" ", "_").replace(".", "_")


m.conv1.register_forward_hook(hook("quant_conv1"))
enc = m.encoder
enc.conv1.register_forward_hook(hook("enc_conv1"))
for i, blk in enumerate(enc.downsamples):
    blk.register_forward_hook(hook(f"down{i}"))
    for j, ch in enumerate(blk.children()):
        ch.register_forward_hook(hook(f"down{i}_{j}"))
for i, layer in enumerate(enc.middle):
    layer.register_forward_hook(hook(f"encmiddle{i}"))
enc.head.register_forward_hook(hook("enc_head"))

with torch.no_grad():
    mu_dev = m.encode(z5)
mu = mu_dev.float().cpu()

print(f"mu bruto: {tuple(mu.shape)} norm={float(mu.norm()):.4f}", flush=True)
print(f"mu[0,:,0,0,0] 5 primeiros: {[round(float(v),5) for v in mu[0,:5,0,0,0]]}", flush=True)
print(f"wrapper/mu: proporção média = {float((z_wrap/mu.clamp_min(1e-8)).float().mean()):.6f}",
      flush=True)

# dumps
for name, t in targets.items():
    (OUT / f"m5stage-{san(name)}.bin").write_bytes(t.numpy().tobytes())
(OUT / "m5-input-image.bin").write_bytes(
    img_bhwc.permute(0, 3, 1, 2).contiguous().numpy().tobytes())  # [1,4,128,128] BCHW
lat = mu[0, :, 0].contiguous()  # [16,16,16] CHW
(OUT / "m5-ref-latente-torch.bin").write_bytes(lat.numpy().tobytes())
(OUT / "m5-ref-via-wrapper.bin").write_bytes(
    z_wrap[0].contiguous().float().numpy().tobytes())
print(f"dumps: {len(targets) + 3} arquivos", flush=True)

# roundtrip: decode(mu) ≈ imagem de entrada?
with torch.no_grad():
    pix = m.decode(mu_dev)
rec = pix[0, :, 0].float().cpu()  # [4,128,128]
inp = img_bhwc[0].permute(2, 0, 1).float()  # [4,128,128]
d = (rec - inp).abs()
print(f"roundtrip decode(mu): maxdiff RGB={float(d[:3].max()):.4f} "
      f"alpha={float(d[3].max()):.4f} | norma rec={float(rec.norm()):.4f}", flush=True)
