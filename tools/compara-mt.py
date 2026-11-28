#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compara-mt.py — dumps do think-check C (/tmp/mtc-*.bin) vs o trace torch
(mtk-*.bin) elemento a elemento. Régua do F2c (thinker do TE V2).
Mesmo padrão do compara-m5.py: maxdiff absoluto + relativo por ponto."""
import sys
from pathlib import Path

TOOLS = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c/tools")
TMP = Path("/tmp")

SEQ = 294
HID = 2048
CAPS = 256
CNH = 1536
CUT = 36
PONTOS = (
    [("x0", SEQ * HID), ("hpre0", SEQ * HID), ("qkv0", SEQ * 3072), ("qkvr0", SEQ * 3072),
     ("attn0", SEQ * HID), ("mlp0", SEQ * HID), ("moe1", SEQ * HID)]
    + [(f"L{i}", SEQ * HID) for i in range(20)]
    + [("cap5", SEQ * HID), ("cap12", SEQ * HID), ("fin", SEQ * HID)]
    + [("cn-in", CAPS * CNH)] + [(f"cn{i}", CAPS * CNH) for i in range(28)]
    + [("caps", CAPS * 2560), ("direct", CUT * 3840)]
)

def rd(p):
    import struct
    b = p.read_bytes()
    n = len(b) // 4
    return struct.unpack(f"<{n}f", b[: n * 4])

if __name__ == "__main__":
    apenas = sys.argv[1:] or None
    pior_rel, pior_nome = 0.0, ""
    total_ok = 0
    for nome, n in PONTOS:
        if apenas and nome not in apenas:
            continue
        ft, fc = TOOLS / f"mtk-{nome}.bin", TMP / f"mtc-{nome}.bin"
        if not ft.exists() or not fc.exists():
            print(f"{nome:8s} FALTA ({'torch' if not ft.exists() else 'C'})")
            continue
        a, b = rd(ft), rd(fc)
        if len(a) != len(b):
            print(f"{nome:8s} TAMANHO difere: torch {len(a)} vs C {len(b)}")
            continue
        mx, imx = 0.0, 0
        for i, (x, y) in enumerate(zip(a, b)):
            d = abs(x - y)
            if d > mx:
                mx, imx = d, i
        denom = max(1e-9, max(abs(v) for v in a))
        rel = mx / denom
        total_ok += 1
        if rel > pior_rel:
            pior_rel, pior_nome = rel, nome
        status = "OK " if rel < 2e-4 else ("~  " if rel < 2e-3 else "ERR")
        print(f"{nome:8s} {status} maxdiff {mx:.6e} rel {rel:.2e} (idx {imx})")
    print(f"\n{total_ok} pontos comparados | pior rel: {pior_rel:.2e} ({pior_nome})")
    if pior_rel < 2e-4:
        print("VEREDITO: thinker C = torch (régua M2) ✓")
    elif pior_rel < 2e-3:
        print("VEREDITO: dentro de tolerância f32 ordem diferente — revisar pontos ~")
    else:
        print("VEREDITO: DIVERGÊNCIA REAL — investigar o primeiro ponto ERR na ordem do pipeline")
