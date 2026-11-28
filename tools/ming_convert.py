#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ming_convert.py — F1 da fila do Ming: int8 convrot -> bf16 com desrotacionamento.

O Ming Image vem quantizado no esquema do comfy_kitchen: pesos I8 [out,in] +
weight_scale F32 [out,1] (por linha de saída) + Hadamard "regular" aplicado ao
peso em grupos de 256 no eixo de entrada (W_rot = W @ Hᵀ antes de quantizar).

Como H é ortogonal e simétrica, o motor C pode receber o peso REAL de volta:
    W_true = (i8 * scale) @ Hᵀ      (mesma operação de dequantize_int8_convrot_weight)
Convertendo UMA VEZ aqui, o motor C trabalha com bf16 puro (kernels existentes,
sem rotação em runtime) e o resultado fica matematicamente idêntico ao
ComfyUI — que em runtime rotaciona a ATIVAÇÃO para casar com o peso rotacionado.

Convenções copiadas de comfy_kitchen/tensor/int8_utils.py (21/11/2026):
- h4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]], Kronecker até 256, / √256
- grupos no eixo de entrada; reshape [out, in/256, 256] @ Hᵀ
- scale por linha de SAÍDA

Uso (python do venv do ComfyUI, tem torch):
  "<venv>/bin/python" ming_convert.py <in.safetensors> <out.safetensors> [--só-listar]
"""
import json
import struct
import sys

import torch

GROUP = 256


def build_h() -> torch.Tensor:
    """Hadamard regular 4^4 normalizada — convenção do comfy_kitchen."""
    h4 = torch.tensor([[1, 1, 1, -1],
                       [1, 1, -1, 1],
                       [1, -1, 1, 1],
                       [-1, 1, 1, 1]], dtype=torch.float32)
    h = h4
    s = 4
    while s < GROUP:
        h = torch.kron(h, h4)
        s *= 4
    h_t = (h / (GROUP ** 0.5)).T.contiguous()  # a lib roda @ h.T
    return h_t


def convert(path_in: str, path_out: str, listar: bool = False) -> None:
    with open(path_in, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        off = 8 + n
    hdr.pop("__metadata__", None)
    meta_out = {"proveniencia": "ming_convert.py F1 — int8 convrot desrotacionado (21/11/2026)"}

    if listar:
        i8 = [k for k, t in hdr.items() if t["dtype"] == "I8"]
        print(f"I8: {len(i8)} tensores; total {len(hdr)}")
        for k in i8[:10]:
            print(" ", k, hdr[k]["dtype"], hdr[k]["shape"])
        return

    H = build_h()
    print(f"H {tuple(H.shape)} — convrot groupsize {GROUP}", flush=True)

    # FASE 1 — plano completo a partir do header de entrada (sem ler dados):
    # cada tensor tem dtype/shape conhecidos, então os offsets de saída são
    # calculáveis antes de escrever qualquer byte. FASE 2 = header + stream.
    plano = []   # (chave, dtype_out, shape_out, bytes_len, tipo, dtype_in)
    n_i8 = n_pass = 0
    for k, t in sorted(hdr.items()):
        if "weight_scale" in k or "comfy_quant" in k or "comfy_attention.config" in k:
            continue  # vira parte do peso real; metadados não seguem
        if t["dtype"] == "I8" and k.endswith(".weight"):
            plano.append((k, "BF16", list(t["shape"]),
                          2 * __import__("math").prod(t["shape"]), "i8", None))
            n_i8 += 1
        else:
            s, e = t["data_offsets"]
            plano.append((k, t["dtype"], list(t["shape"]), e - s, "pass", None))
            n_pass += 1

    entries = {}
    cursor = 0
    for k, dt, sh, nbytes, _, _ in plano:
        entries[k] = {"dtype": dt, "shape": sh,
                      "data_offsets": [cursor, cursor + nbytes]}
        cursor += nbytes

    hdr_json = json.dumps({"__metadata__": meta_out, **entries},
                          separators=(",", ":")).encode("utf-8")
    pad = (8 - len(hdr_json) % 8) % 8
    hdr_json += b" " * pad

    saida = open(path_out, "wb")
    saida.write(struct.pack("<Q", len(hdr_json)))
    saida.write(hdr_json)          # dados começam EXATAMENTE em 8+len
    assert saida.tell() == 8 + len(hdr_json)

    with open(path_in, "rb") as f:
        for k, dt, sh, nbytes, tipo, _ in plano:
            if tipo == "i8":
                t = hdr[k]
                s, e = t["data_offsets"]
                f.seek(off + s)
                raw = f.read(e - s)
                sc_key = k[: -len("weight")] + "weight_scale"
                sc_hdr = hdr[sc_key]
                ss, se = sc_hdr["data_offsets"]
                f.seek(off + ss)
                sc = torch.frombuffer(bytearray(f.read(se - ss)),
                                      dtype=torch.float32).reshape(sc_hdr["shape"])
                w = torch.frombuffer(bytearray(raw), dtype=torch.int8)
                shape_in = list(t["shape"])
                w = w.float().reshape(shape_in)
                in_f = shape_in[-1]
                lead = 1
                for d in shape_in[:-1]:
                    lead *= d
                w2 = w.reshape(lead, in_f)
                if in_f % GROUP == 0:
                    w2 = (w2 * sc.reshape(lead, 1)).reshape(lead, in_f // GROUP, GROUP)
                    w2 = (w2 @ H).reshape(lead, in_f)   # desrotaciona
                else:
                    w2 = (w2 * sc.reshape(lead, 1))     # sem convrot: só dequantiza
                    print(f"  aviso: {k} in_f={in_f} não múltiplo de {GROUP} — dequant puro")
                w = w2.reshape(shape_in).to(torch.bfloat16).contiguous()
                data = w.view(torch.uint8).numpy().tobytes()
                print(f"  I8→BF16 {k} {list(t['shape'])}", flush=True)
            else:
                t = hdr[k]
                s, e = t["data_offsets"]
                f.seek(off + s)
                data = f.read(e - s)
            saida.write(data)
            del data
    saida.close()
    print(f"FIM: {n_i8} int8 convertidos, {n_pass} intactos, "
          f"header {len(hdr_json)} B, dados em 8+{len(hdr_json)} → {path_out}",
          flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2], "--só-listar" in sys.argv)
