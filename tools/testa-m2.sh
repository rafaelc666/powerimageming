#!/usr/bin/env bash
# testa-m2.sh — GERENTE do M2: roda FORA do ZCode, sobrevive a quedas.
# Uso (no terminal do dono ou via nohup do agente):
#   nohup "/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c/tools/testa-m2.sh" >/dev/null 2>&1 &
# Tudo vai para motor-c/tools/m2-gerente.log — qualquer sessão lê dali.
cd "/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c" || exit 1
LOG="tools/m2-gerente.log"
exec >> "$LOG" 2>&1
echo "=== [$(date '+%d/%m %H:%M:%S')] rodada M2 iniciada ==="
rm -f src/ming.o
make motor 2>&1 | tail -1
./motor ming --stage 6 > /tmp/m2-saida.txt 2>&1
grep -cE "layer_" /tmp/m2-saida.txt | xargs echo "linhas de camada na saída:"
python3 tools/compara-m2.py /tmp/m2-saida.txt tools/oraculo-m2.json
echo "=== [$(date '+%d/%m %H:%M:%S')] rodada concluída ==="
