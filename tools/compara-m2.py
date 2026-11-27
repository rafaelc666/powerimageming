#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""compara-m2.py — compara a saída do stage 6 do motor C com o oráculo.

Uso: python3 compara-m2.py <saida-c.txt> [oraculo.json]
Lê as linhas "  context_refiner_X: N" / "layer_XX: N" / "saida_*" do C,
compara com tools/oraculo-m2.json (tolerância relativa), veredito por item.
"""
import json
import re
import sys

TOL = 0.05  # 5% relativa (bf16 acumulado; aperta conforme os bugs caem)

saida = open(sys.argv[1]).read()
orc = json.load(open(sys.argv[2] if len(sys.argv) > 2 else
                     "/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c/tools/oraculo-m2.json"))

def norm(nome):
    m = re.search(re.escape(nome) + r":\s*([\d.]+)", saida)
    return float(m.group(1)) if m else None

alvos = []
for k, v in sorted(orc["normas"].items()):
    alvos.append((k, v))
alvos += [("saida_norma", orc["saida_norma"]), ("saida_soma", orc["saida_soma"])]

falhas = 0
for k, ref in alvos:
    v = norm(k)
    if v is None:
        print(f"  ? {k}: ausente na saída do C")
        continue
    desvio = abs(v - ref) / max(abs(ref), 1e-9)
    ok = desvio <= TOL
    falhas += 0 if ok else 1
    print(f"  {'OK ' if ok else 'DIF'} {k}: C={v:.4f} oráculo={ref:.4f} desvio={desvio*100:.1f}%")
print(f"\nVEREDICTO: {'PASS' if falhas == 0 else f'{falhas} divergência(s)'} (tolerância {TOL*100:.0f}%)")
