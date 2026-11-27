#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_oracle.py — oráculo do M2: forward do DiT Ming em torch CPU.

Monta o OmniGen2Transformer2DModel das classes OFICIAIS do ComfyUI
(comfy/ldm/omnigen/omnigen2.py) com os pesos bf16 convertidos
(ming_image_0.1_design_bf16.safetensors) e roda UM forward com input
sintético determinístico. Devolve: norma de h após cada refiner/camada,
norma final e checksum do -output. O ming.c stage 6 replica e compara.

Uso (python do venv do ComfyUI — tem torch):
  "<venv>/bin/python" ming_oracle.py [--salvar caminho.json]

Referência: arquivo001.md seção "M2 — SEMÂNTICA EXATA DOS BLOCOS".
"""
import json
import struct
import sys
from pathlib import Path

import torch

BB = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio")
sys.path.insert(0, str(BB / "ComfyUI"))

import comfy.ops  # noqa: E402
import comfy.model_management as mm  # noqa: E402
from comfy.ldm.lumina import model as lum  # noqa: E402

PESOS = BB / "ComfyUI/models/diffusion_models/ming_image_0.1_design_bf16.safetensors"

# hiperparâmetros do ramo dim==3840 (model_detection.py) — arquivo001
CFG = dict(
    dim=3840, n_layers=30, n_heads=30, n_kv_heads=30,
    axes_dims=[32, 48, 48], axes_lens=[1536, 512, 512],
    rope_theta=256.0, ffn_dim_multiplier=(8.0 / 3.0),
    patch_size=2, in_channels=16, norm_eps=1e-5, time_scale=1000.0,
)


def carregar_pesos():
    with open(PESOS, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        off = 8 + n
    sd = {}
    with open(PESOS, "rb") as f:
        for k, t in hdr.items():
            if k == "__metadata__":
                continue
            s, e = t["data_offsets"]
            f.seek(off + s)
            raw = f.read(e - s)
            dt = {"BF16": torch.bfloat16, "F32": torch.float32,
                  "I8": torch.int8, "U8": torch.uint8}[t["dtype"]]
            sd[k] = torch.frombuffer(bytearray(raw), dtype=dt).reshape(t["shape"]).clone()
    return sd


def montar_modelo(sd):
    ops = comfy.ops.pick_operations(torch.float32, torch.float32,
                                    fp8_optimizations=False, model_config=None)
    m = lum.NextDiT(
        patch_size=CFG["patch_size"], in_channels=CFG["in_channels"],
        dim=CFG["dim"], n_layers=CFG["n_layers"], n_refiner_layers=2,
        n_heads=CFG["n_heads"], n_kv_heads=CFG["n_kv_heads"],
        multiple_of=256, ffn_dim_multiplier=CFG["ffn_dim_multiplier"],
        norm_eps=CFG["norm_eps"], qk_norm=True, cap_feat_dim=2560,
        axes_dims=tuple(CFG["axes_dims"]), axes_lens=tuple(CFG["axes_lens"]),
        rope_theta=CFG["rope_theta"], z_image_modulation=True,
        time_scale=1000.0, masked_pad_multiple=32,
        image_model="ming_image", operations=ops,
    )
    faltam, inutil = m.load_state_dict(sd, strict=False)
    return m, list(faltam), list(inutil)


def input_sinteto(h=16, w=16, n_ctx=32, seed=77):
    """x [1,16,h,w], context [1,n_ctx,2560], timestep [1], num_tokens=n_ctx.
    Determinístico: gerador com seed fixa."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, CFG["in_channels"], h, w, generator=g) * 0.7
    ctx = torch.randn(1, n_ctx, 2560, generator=g) * 0.5
    t = torch.tensor([0.5])
    return x, ctx, t, n_ctx


def main():
    salvar = None
    if "--salvar" in sys.argv:
        salvar = sys.argv[sys.argv.index("--salvar") + 1]

    torch.set_num_threads(4)
    sd = carregar_pesos()
    m, faltam, inutil = montar_modelo(sd)
    m = m.eval()
    print(f"pesos carregados: {len(sd)} | faltando: {len(faltam)} | inutil: {len(inutil)}")
    if faltam:
        print("  FALTANDO (amostra):", faltam[:8])
    if inutil:
        print("  inutil (amostra):", inutil[:8])

    x, ctx, t, n_ctx = input_sinteto()
    base = Path(__file__).resolve().parent
    (base / "oraculo-x.bin").write_bytes(x.contiguous().numpy().tobytes())
    (base / "oraculo-ctx.bin").write_bytes(ctx.contiguous().numpy().tobytes())
    print(f"inputs dumpados: oraculo-x.bin ({x.numel()*4} B), oraculo-ctx.bin ({ctx.numel()*4} B)")
    normas = {}
    with torch.no_grad():
        # hook leve: norma após cada layers.N
        handles = []
        for i, layer in enumerate(m.layers):
            def hook(mod, inp, out, i=i):
                normas[f"layer_{i:02d}"] = float(out[0].float().norm())
            handles.append(layer.register_forward_hook(hook))
        for nome, mod in (("noise_refiner_0", m.noise_refiner[0]),
                          ("noise_refiner_1", m.noise_refiner[1]),
                          ("context_refiner_0", m.context_refiner[0]),
                          ("context_refiner_1", m.context_refiner[1])):
            handles.append(mod.register_forward_hook(
                lambda mod, inp, out, n=nome: normas.__setitem__(
                    n, float(out[0].float().norm()))))

        out = m(x, t, ctx, num_tokens=n_ctx)

    for h in handles:
        h.remove()
    outn = out[0].float()
    resultado = {
        "cfg": CFG,
        "input": {"h": 16, "w": 16, "n_ctx": 32, "seed": 77},
        "normas": normas,
        "saida_norma": float(outn.norm()),
        "saida_soma": float(outn.sum()),
        "saida_absmax": float(outn.abs().max()),
        "saida_primeiros16": [round(float(v), 6) for v in outn.flatten()[:16]],
    }
    print(f"norma final: {resultado['saida_norma']:.4f} | "
          f"soma: {resultado['saida_soma']:.4f} | absmax: {resultado['saida_absmax']:.4f}")
    for k in sorted(normas):
        print(f"  {k}: {normas[k]:.4f}")
    if salvar:
        Path(salvar).write_text(json.dumps(resultado, indent=1))
        print(f"salvo em {salvar}")


if __name__ == "__main__":
    main()
