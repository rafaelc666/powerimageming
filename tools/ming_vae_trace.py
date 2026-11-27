#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_vae_trace.py — trace do decode do VAE com hooks: sequência real de
módulos, shapes, normas e DUMPS por estágio (ground truth do M4-C).
LEVE: só o VAE (~200-400 MB) + ativações <1 GB."""
import sys
from pathlib import Path

import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

import comfy.sd  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

VAE = BB / "ComfyUI/models/vae/ming_image_vae_bf16.safetensors"
LAT = BB / "motor-c/tools/m3-latente-torch.bin"
OUT = BB / "motor-c/tools"

torch.set_num_threads(4)

sd = load_file(str(VAE))
vae = comfy.sd.VAE(sd=sd)
m = vae.first_stage_model
print(f"first_stage_model: {type(m).__name__}", flush=True)

lat = torch.frombuffer(bytearray(open(LAT, "rb").read()),
                       dtype=torch.float32).reshape(1, 16, 16, 16).clone()
print(f"latente: norma {float(lat.norm()):.4f}", flush=True)

targets = {}


def hook(name):
    def fn(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(o):
            print(f"{name:46s} {str(tuple(o.shape)):24s} norm={float(o.float().norm()):.4f}",
                  flush=True)
            targets[name] = o.detach().float().cpu().contiguous()
    return fn


def san(s):
    return s.strip().replace(" ", "_").replace(".", "_")


hs = []
m.conv2.register_forward_hook(hook("conv2"))
dec = m.decoder
dec.conv1.register_forward_hook(hook("dec_conv1"))
for i, layer in enumerate(dec.middle):
    layer.register_forward_hook(hook(f"middle{i}"))
    for j, ch in enumerate(layer.children()):
        ch.register_forward_hook(hook(f"middle{i}_{j}"))
for i, blk in enumerate(dec.upsamples):
    blk.register_forward_hook(hook(f"ups{i}"))
    for j, ch in enumerate(blk.children()):
        ch.register_forward_hook(hook(f"ups{i}_{j}"))
dec.head.register_forward_hook(hook("dec_head"))

with torch.no_grad():
    pix = m.decode(lat.unsqueeze(2))

print(f"final: {tuple(pix.shape)} norm={float(pix.float().norm()):.4f}", flush=True)
(OUT / "m4-pixels-torch.bin").write_bytes(pix.squeeze(2)[0].float().contiguous().numpy().tobytes())
print(f"pixels torch: {pix.numel()*4} bytes", flush=True)

for name, t in targets.items():
    (OUT / f"m4stage-{san(name)}.bin").write_bytes(t.numpy().tobytes())
print(f"dumps: {len(targets)} arquivos em {OUT}", flush=True)

# PNG pro olho
try:
    from PIL import Image
    p = pix.squeeze(2)[0].float()
    arr = (p[:3].clamp(0, 1).numpy() * 255).astype("uint8")
    Image.fromarray(arr.transpose(1, 2, 0)).save(str(OUT / "m4-decode-preview.png"))
    print("preview ok", flush=True)
except Exception as e:
    print(f"png: {e}", flush=True)
