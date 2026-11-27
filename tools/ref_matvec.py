#!/usr/bin/env python3
"""Referencia independente do matvec do motor.

Le o mesmo tensor do GGUF com um dequantizador escrito em Python puro (sem
biblioteca de GGUF) e calcula y = W x com o vetor que o motor gravou em
/tmp/motor-ref-x.bin. Serve para comparar com a saida de `motor kerneltest`.

uso: ref_matvec.py [modelo.gguf] [nome.do.tensor]
"""
import json
import struct
import sys

MODELO = sys.argv[1] if len(sys.argv) > 1 else (
    "../models/qwen3_tts/qwen3-tts-12hz-0.6b-base-q4_k.gguf")
TENSOR = sys.argv[2] if len(sys.argv) > 2 else "talker.blk.0.attn_q.weight"
VETOR = "/tmp/motor-ref-x.bin"

TIPOS = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 30: "BF16"}
FIXOS = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}


def fp16(h):
    return struct.unpack("<e", struct.pack("<H", h))[0]


def ler_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def pular(f, t):
    if t == 8:
        ler_str(f)
        return
    if t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if et in FIXOS:
            f.seek(FIXOS[et] * n, 1)
        else:
            for _ in range(n):
                pular(f, et)
        return
    f.seek(FIXOS[t], 1)


def q4k_scales(q, j):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4)
    return sc, m


def deq_q4k(blob, n):
    out = []
    for b in range(n // 256):
        blk = blob[b * 144:(b + 1) * 144]
        d = fp16(struct.unpack("<H", blk[0:2])[0])
        dmin = fp16(struct.unpack("<H", blk[2:4])[0])
        scales = blk[4:16]
        q = blk[16:144]
        pos = 0
        for j in range(0, 256, 64):
            sc1, m1 = q4k_scales(scales, pos)
            sc2, m2 = q4k_scales(scales, pos + 1)
            d1, mn1 = d * sc1, dmin * m1
            d2, mn2 = d * sc2, dmin * m2
            grupo = q[(j // 2):(j // 2) + 32]
            out.extend(d1 * (v & 0x0F) - mn1 for v in grupo)
            out.extend(d2 * (v >> 4) - mn2 for v in grupo)
            pos += 2
    return out


def deq_f16(blob, n):
    return list(struct.unpack("<%de" % n, blob[:2 * n]))


def deq_f32(blob, n):
    return list(struct.unpack("<%df" % n, blob[:4 * n]))


def deq_q8(blob, n):
    out = []
    for b in range(n // 32):
        blk = blob[b * 34:(b + 1) * 34]
        d = fp16(struct.unpack("<H", blk[0:2])[0])
        out.extend(d * q for q in struct.unpack("<32b", blk[2:34]))
    return out


def linha_bytes(tipo, cols):
    if tipo == 0:
        return cols * 4
    if tipo in (1, 30):
        return cols * 2
    if tipo == 8:
        return (cols // 32) * 34
    if tipo == 12:
        return (cols // 256) * 144
    raise SystemExit("tipo nao suportado: %s" % TIPOS.get(tipo, tipo))


f = open(MODELO, "rb")
if f.read(4) != b"GGUF":
    raise SystemExit("nao e GGUF")
versao = struct.unpack("<I", f.read(4))[0]
nt, nkv = struct.unpack("<QQ", f.read(16))
for _ in range(nkv):
    ler_str(f)
    pular(f, struct.unpack("<I", f.read(4))[0])

alvo = None
for _ in range(nt):
    nome = ler_str(f)
    nd = struct.unpack("<I", f.read(4))[0]
    dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
    tipo = struct.unpack("<I", f.read(4))[0]
    off = struct.unpack("<Q", f.read(8))[0]
    if nome == TENSOR:
        alvo = (dims, tipo, off)

if alvo is None:
    raise SystemExit("tensor ausente: " + TENSOR)

pos = f.tell()
data_off = (pos + 31) & ~31
dims, tipo, off = alvo
cols, rows = dims[0], dims[1]

x = struct.unpack("<%df" % cols, open(VETOR, "rb").read(4 * cols))

f.seek(data_off + off)
rb = linha_bytes(tipo, cols)
dec = {0: deq_f32, 1: deq_f16, 8: deq_q8, 12: deq_q4k}[tipo]

y = []
p8 = None
for r in range(rows):
    w = dec(f.read(rb), cols)
    if r == 0:
        p8 = w[:8]
    y.append(sum(a * b for a, b in zip(w, x)))

soma = sum(y)
l2 = sum(v * v for v in y)
print(json.dumps({
    "tensor": TENSOR,
    "type": TIPOS.get(tipo, tipo),
    "rows": rows,
    "cols": cols,
    "y": [round(y[0], 6), round(y[1], 6), round(y[2], 6), round(y[3], 6)],
    "sum": round(soma, 6),
    "l2": round(l2, 6),
    "w8": [round(v, 6) for v in p8],
    "x8": [round(v, 6) for v in x[:8]],
}))
