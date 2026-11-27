#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compara-m5.py — os dumps do C (m5c-*.bin) vs os do torch leve (m5l-*.bin),
elemento a elemento — localiza o módulo que diverge no caminho omni."""
import numpy as np
from pathlib import Path

TMP = Path("/tmp")
TOOLS = Path("/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c/tools")

PARES = [
    ("embed-main", TMP / "m5c-embed-main.bin", TOOLS / "m5l-embed-main.bin"),
    ("embed-ref", TMP / "m5c-embed-ref.bin", TOOLS / "m5l-embed-ref.bin"),
    ("nr0", TMP / "m5c-nr0.bin", TOOLS / "m5l-nr0.bin"),
    ("nr1", TMP / "m5c-nr1.bin", TOOLS / "m5l-nr1.bin"),
]

for nome, pc, pt in PARES:
    if not pc.exists() or not pt.exists():
        print(f"{nome:12s} dump ausente ({'C' if not pc.exists() else ''}"
              f"{'torch' if not pt.exists() else ''})")
        continue
    a = np.fromfile(pc, dtype=np.float32)
    b = np.fromfile(pt, dtype=np.float32)
    if a.shape != b.shape:
        print(f"{nome:12s} SHAPES DIFEREM: C {a.shape} vs torch {b.shape}")
        continue
    d = np.abs(a - b)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    print(f"{nome:12s} C {na:.4f} | torch {nb:.4f} | desvio {abs(na-nb)/nb*100:.3f}% | "
          f"maxdiff {float(d.max()):.5f} | media {float(d.mean()):.5f}")
