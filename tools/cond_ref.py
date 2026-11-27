#!/usr/bin/env python3
"""
Oráculo da Parte 1 do MiniMax Music 3 (condition encoder), em torch.

Lê os dumps crus que o `./motor minicond --dump-tensors/--dump-context` grava
e reproduz comfy/ldm/minimax_music/dit.py::aligned_condition, sem nenhuma
dependência do nosso código C:

    hidden  = ctx.reshape(T, 8, 4096)            # 8 fatias de 4096 por quadro
    weights = softmax(cond_layer_logits, dim=0)  # 8 pesos fixos (não dependem do dado)
    hidden  = einsum("lht,l->ht", hidden, weights)
    hidden  = cond_layer_scale * hidden          # escala ANTES da conv
    cond    = Conv1d(4096, 2048, k=3, padding=1)(hidden) + bias
    saida   = interpolate(cond, size=latent_length(T), mode="nearest")

latent_length(T) = max(1, int(T * 44100/24000 * 960/512)) — int() trunca, então
500 quadros dão 1722, não 1723. `--len N` força outro tamanho (é o que o plano
cita: 1723).

O layout de proj.weight no GGUF é [k][ic][oc] com k no índice mais rápido
(ne0=3), que é exatamente o reshape [2048, 4096, 3] = [out][in][kernel] que a
Conv1d do torch espera — por isso o reshape direto, sem permute.

Uso:
  .venv-cu124/bin/python tools/cond_ref.py --dir /tmp/mmcond \
      --ctx /tmp/mm_ctx.f32 --frames 500 --len 1723 --out /tmp/mm_ref.f32
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F


def latent_length(audio_frames: int) -> int:
    return max(1, int(audio_frames * 44100 / 24000 * 960 / 512))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="pasta com os 4 .f32 crus")
    ap.add_argument("--ctx", required=True, help="contexto F32 [frames][32768]")
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--len", type=int, default=0, help="0 = latent_length da referência")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=("fp32", "fp64"), default="fp32")
    args = ap.parse_args()

    dt = torch.float32 if args.dtype == "fp32" else torch.float64

    w = np.fromfile(f"{args.dir}/proj_weight.f32", dtype=np.float32)
    assert w.size == 2048 * 4096 * 3, w.size
    w = torch.from_numpy(w.reshape(2048, 4096, 3)).to(dt)

    b = torch.from_numpy(np.fromfile(f"{args.dir}/proj_bias.f32", dtype=np.float32)).to(dt)
    logits = torch.from_numpy(
        np.fromfile(f"{args.dir}/layer_weight_logits.f32", dtype=np.float32)
    ).to(dt)
    scale = float(np.fromfile(f"{args.dir}/layer_scale.f32", dtype=np.float32)[0])

    ctx = np.fromfile(args.ctx, dtype=np.float32)
    assert ctx.size == args.frames * 32768, (ctx.size, args.frames)
    hidden = torch.from_numpy(ctx.reshape(args.frames, 8, 4096)).to(dt)

    # [T, 8, 4096] -> [8, 4096, T], como o transpose(1,2).reshape(B,8,4096,T)
    hidden = hidden.permute(1, 2, 0)
    weights = torch.softmax(logits, dim=0)
    hidden = torch.einsum("lht,l->ht", hidden, weights)
    hidden = scale * hidden
    print("softmax:", " ".join(f"{v:.6f}" for v in weights.tolist()))
    print(f"layer_scale: {scale:.6f}")

    cond = F.conv1d(hidden.unsqueeze(0), w, b, padding=1)      # [1, 2048, T]
    size = args.len if args.len else latent_length(args.frames)
    out = F.interpolate(cond, size=size, mode="nearest")       # [1, 2048, size]

    arr = out.squeeze(0).permute(1, 0).contiguous().numpy().astype(np.float32)
    arr.tofile(args.out)
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    print(
        f"T={args.frames} -> len={size} "
        f"(referência: {latent_length(args.frames)}, plano: 1723 para 500) "
        f"rms={rms:.6f} dtype={args.dtype} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
