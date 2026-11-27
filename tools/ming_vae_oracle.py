#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_vae_oracle.py — oráculo M4: decode da latente M3 pelo VAE do ComfyUI.

LEVE: o VAE inteiro é ~100-200 MB de pesos. Decodifica a latente final do M3
(tools/m3-latente-torch.bin) e dumpa: os pixels RGBA (bin + PNG) e as normas
por estágio. O C (ming_vae.inc) replica e compara.
"""
import sys
from pathlib import Path

import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

import comfy.sd  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

VAE_PATH = BB / "ComfyUI/models/vae/ming_image_vae_bf16.safetensors"
LAT = BB / "motor-c/tools/m3-latente-torch.bin"
TOOLS = BB / "motor-c/tools"

torch.set_num_threads(4)

sd = load_file(str(VAE_PATH))
print(f"tensores do VAE: {len(sd)}", flush=True)
vae = comfy.sd.VAE(sd=sd)
print(f"VAE: {type(vae.first_stage_model).__name__}", flush=True)

lat = torch.frombuffer(bytearray(open(LAT, "rb").read()),
                       dtype=torch.float32).reshape(1, 16, 16, 16).clone()
print(f"latente in: norma {float(lat.norm()):.4f}", flush=True)

with torch.no_grad():
    _m = vae.first_stage_model
    print(f'modelo direto: {type(_m).__name__}', flush=True)
    z5 = lat.unsqueeze(2)  # [1,16,1,16,16] B,C,T,H,W
    if hasattr(_m, 'decode'):
        pix5 = _m.decode(z5)
    else:
        pix5 = _m(z5)
    print(f'saída direta: {tuple(pix5.shape)}', flush=True)
    pixels = pix5 if pix5.ndim == 4 else pix5.squeeze(2)
print(f"decode: {tuple(pixels.shape)} | norma {float(pixels.float().norm()):.4f}", flush=True)

pix = pixels[0].float()
print(f"[M2dv] pixels 0-7 (RGB primeiros): {[round(float(v),5) for v in pix.flatten()[:8]]}", flush=True)
(TOOLS / "m4-pixels-torch.bin").write_bytes(pix.contiguous().numpy().tobytes())
print(f"pixels dumpados: {TOOLS / 'm4-pixels-torch.bin'}", flush=True)

# PNG pro olho (RGB)
try:
    from PIL import Image
    import numpy as np
    arr = (pix[:3].clamp(0, 1).numpy() * 255).astype("uint8")
    Image.fromarray(arr.transpose(1, 2, 0)).save(str(TOOLS / "m4-decode-preview.png"))
    print("preview PNG salvo", flush=True)
except Exception as e:
    print(f"PNG preview falhou: {e}", flush=True)
