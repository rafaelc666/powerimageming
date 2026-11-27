#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_sampler_torch.py — referência do M3: sampler euler 12 passos em torch.

SOLO: carrega o NextDiT (12 GB RSS) e roda o sampler completo com o ctx
sintético (seed 77). Dumpa: oraculo-x0.bin (o ruído) e a latente final.
O C (stage 7) replica e compara.
"""
import json
import sys
from pathlib import Path

import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

from comfy.ldm.lumina import model as lum  # noqa: E402
import comfy.ops  # noqa: E402

PESOS = BB / "ComfyUI/models/diffusion_models/ming_image_0.1_design_bf16.safetensors"
TOOLS = BB / "motor-c/tools"
NCAP, DIM, HEADS, HD = 32, 3840, 30, 128

torch.set_num_threads(8)

ops = comfy.ops.pick_operations(torch.float32, torch.float32,
                                fp8_optimizations=False, model_config=None)
m = lum.NextDiT(
    patch_size=2, in_channels=16, dim=3840, n_layers=30, n_refiner_layers=2,
    n_heads=30, n_kv_heads=30, multiple_of=256, ffn_dim_multiplier=8.0 / 3.0,
    norm_eps=1e-5, qk_norm=True, cap_feat_dim=2560,
    axes_dims=(32, 48, 48), axes_lens=(1536, 512, 512),
    rope_theta=256.0, z_image_modulation=True, time_scale=1000.0,
    masked_pad_multiple=32, image_model="ming_image", operations=ops,
)
from safetensors.torch import load_file  # noqa: E402
sd = load_file(str(PESOS))
sd = {k: v for k, v in sd.items() if k != "__ming_image__"}
m.load_state_dict(sd, strict=False)
m = m.eval()
print("modelo carregado", flush=True)

# ruído inicial (dumpa para o C replicar)
g = torch.Generator().manual_seed(78)
x = torch.randn(1, 16, 16, 16, generator=g)
(TOOLS / "oraculo-x0.bin").write_bytes(x.contiguous().numpy().tobytes())
ctx = torch.frombuffer(bytearray(open(TOOLS / "oraculo-ctx.bin", "rb").read()),
                       dtype=torch.float32).reshape(1, 32, 2560).clone()
print(f"x0 norma: {float(x.norm()):.4f}", flush=True)

# sigmas: ModelSamplingFlux shift + simple_scheduler (12 passos) — idêntico ao C
mm = (1.15 - 0.5) / 3840.0
b0 = 0.5 - mm * 256.0
seq_len = 64.0
shift = seq_len * mm + b0
es = torch.exp(torch.tensor(shift))
ts = es / (es + (10000.0 / torch.arange(1, 10001, dtype=torch.float64) - 1.0))
sig = [float(ts[10000 - (1 + int(st * (10000.0 / 12.0)))]) for st in range(12)] + [0.0]
print(f"shift={shift:.4f} sigma0={sig[0]:.4f} sigma11={sig[11]:.4f}", flush=True)

# euler flow-matching
with torch.no_grad():
    for st in range(12):
        v = m(x, torch.tensor([sig[st]]), ctx, num_tokens=32)
        x = x + (sig[st + 1] - sig[st]) * v
        print(f"  passo {st:2d}: σ={sig[st]:.4f}→{sig[st+1]:.4f} | norma x={float(x.norm()):.4f}",
              flush=True)

lat = x[0].float()
print(f"latente final norma: {float(lat.norm()):.4f}", flush=True)
(TOOLS / "m3-latente-torch.bin").write_bytes(lat.contiguous().numpy().tobytes())
print("latente salva em tools/m3-latente-torch.bin", flush=True)
