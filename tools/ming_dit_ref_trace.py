#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_dit_ref_trace.py — M5 parte 2: trace do DiT COM ref_frames.

SOLO (12 GB RSS — nunca rodar com o motor C vivo).
Inputs: latente M3 (m3-latente-torch.bin), ctx sintético (oraculo-ctx.bin),
ref = mu do encode × 8.0064 (m5-ref-latente-torch.bin, convenção real).
Roda _forward COM e SEM ref; hooks por layer; dumpa as duas saídas.
"""
import sys
from pathlib import Path

import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

from comfy.ldm.lumina import model as lum  # noqa: E402
import comfy.ops  # noqa: E402

PESOS = BB / "ComfyUI/models/diffusion_models/ming_image_0.1_design_bf16.safetensors"
TOOLS = BB / "motor-c/tools"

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

# inputs
x = torch.frombuffer(bytearray(open(TOOLS / "m3-latente-torch.bin", "rb").read()),
                     dtype=torch.float32).reshape(1, 16, 16, 16).clone()
ctx = torch.frombuffer(bytearray(open(TOOLS / "oraculo-ctx.bin", "rb").read()),
                       dtype=torch.float32).reshape(1, 32, 2560).clone()
mu = torch.frombuffer(bytearray(open(TOOLS / "m5-ref-latente-torch.bin", "rb").read()),
                      dtype=torch.float32).reshape(1, 16, 16, 16).clone()
ref = mu * 8.0064  # a convenção real do ref_frame (process_latent_in)
ts = torch.tensor([0.5])
print(f"x {float(x.norm()):.4f} | ctx {float(ctx.norm()):.4f} | ref {float(ref.norm()):.4f}",
      flush=True)

# hooks: cada layer do DiT (norma do output) + o 1º layer captura o input
norms_ref, norms_noref = {}, {}
inputs = {}


def mk(store, tag):
    def fn(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if tag == 0 and mod is m.layers[0]:
            i = inp[0]
            store["patchified"] = (tuple(i.shape), float(i.float().norm()))
        store[f"L{tag:02d}"] = float(o.float().norm())
    return fn


# hooks focados: magnitudes main vs ref nos módulos internos
def split_hook(name, n_main):
    def fn(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(o) and o.ndim >= 2:
            n = o.shape[-2] if o.ndim == 3 else o.shape[-1]
            tot = float(o.float().norm())
            mpart = float(o[..., :n_main, :].float().norm()) if o.ndim == 3 else float(o[..., :n_main].float().norm())
            rpart = float(o[..., n_main:, :].float().norm()) if o.ndim == 3 else float(o[..., n_main:].float().norm())
            print(f"HOOK {name}: shape={tuple(o.shape)} total={tot:.4f} a={mpart:.4f} b={rpart:.4f}", flush=True)
            (TOOLS / f"m5t-{name.replace('.','_')}.bin").write_bytes(
                o.detach().float().cpu().contiguous().numpy().tobytes())
    return fn

m.cap_embedder.register_forward_hook(split_hook("cap_embedder", 32))
m.x_embedder.register_forward_hook(split_hook("x_embedder", 64))
for i, layer in enumerate(m.noise_refiner):
    layer.register_forward_hook(split_hook(f"noise_refiner_{i}", 64))
for i, layer in enumerate(m.context_refiner):
    layer.register_forward_hook(split_hook(f"context_refiner_{i}", 32))

hs = []
for i, layer in enumerate(m.layers):
    hs.append(layer.register_forward_hook(mk(norms_ref, i)))

with torch.no_grad():
    out_ref = m._forward(x, ts, ctx, 32, ref_frames=[ref])
print("=== COM ref ===", flush=True)
print("patchify:", norms_ref.get("patchified"), flush=True)
for k in sorted(norms_ref):
    if k.startswith("L"):
        print(f"{k}: {norms_ref[k]:.4f}", flush=True)
print(f"final (neg_x0): {float(out_ref.norm()):.4f}", flush=True)
(TOOLS / "m5-dit-out-comref.bin").write_bytes(
    out_ref.detach().float().cpu().contiguous().numpy().tobytes())

for h in hs:
    h.remove()

hs2 = []
for i, layer in enumerate(m.layers):
    hs2.append(layer.register_forward_hook(mk(norms_noref, i)))
with torch.no_grad():
    out_noref = m._forward(x, ts, ctx, 32)
print("=== SEM ref ===", flush=True)
print("patchify:", norms_noref.get("patchified"), flush=True)
print(f"final (neg_x0): {float(out_noref.norm()):.4f}", flush=True)
(TOOLS / "m5-dit-out-semref.bin").write_bytes(
    out_noref.detach().float().cpu().contiguous().numpy().tobytes())

d = (out_ref - out_noref).abs()
print(f"efeito do ref: maxdiff {float(d.max()):.4f} | "
      f"tokens mudados: {(d.flatten() > 1e-4).sum().item()}/{d.numel()}", flush=True)
