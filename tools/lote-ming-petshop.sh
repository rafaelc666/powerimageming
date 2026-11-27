#!/usr/bin/env bash
# lote-ming-petshop.sh — gera fotos de produtos do PetShop com o MOTOR MING (C),
# UM POR VEZ, e instala em assets/img/loja/<nome>.jpg.
set -u
MOTOR="/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c/motor"
LOJA="/mnt/hd1/dev-projetos 10/PetShopFacil/assets/img/loja"
OUT="/tmp/ming-lote-petshop"
mkdir -p "$OUT"

while pgrep -f "^\\./motor ming-gen" >/dev/null 2>&1; do sleep 30; done

# nome_arquivo|seed|prompt
PRODUTOS=(
"racao|31|foto de produto: saco de ração para cachorro em estúdio, fundo branco limpo, iluminação suave, alta qualidade"
"petiscos|32|foto de produto: pacote de petiscos ossinhos para cachorro em estúdio, fundo branco limpo"
"brinquedos|33|foto de produto: bola de borracha e corda para brincar em estúdio, fundo branco limpo"
"caminha|34|foto de produto: cama redonda bouclé para pet em estúdio, fundo branco limpo"
"casinha|35|foto de produto: casinha de madeira para cachorro em estúdio, fundo branco limpo"
"coleira|36|foto de produto: coleira de couro para cachorro em estúdio, fundo branco limpo"
"peitoral|37|foto de produto: peitoral ajustável para cachorro em estúdio, fundo branco limpo"
"potes|38|foto de produto: dois potes de ração duplos para pet em estúdio, fundo branco limpo"
"roupinha|39|foto de produto: roupinha de cachorro em estúdio, fundo branco limpo"
"shampoo|40|foto de produto: frasco de shampoo para pet em estúdio, fundo branco limpo"
)

for item in "${PRODUTOS[@]}"; do
  IFS='|' read -r NOME SEED PROMPT <<< "$item"
  echo "[petshop] $NOME (seed $SEED) — $(date +%H:%M)" | tee -a /tmp/lote-ming-petshop.log
  "$MOTOR" ming-gen --prompt "$PROMPT" --seed "$SEED" --out "$OUT/$NOME.png" >> /tmp/lote-ming-petshop.log 2>&1 || { echo "FALHOU $NOME" | tee -a /tmp/lote-ming-petshop.log; continue; }
  if [ -f "$LOJA/$NOME.jpg" ]; then cp "$LOJA/$NOME.jpg" "$LOJA/$NOME.jpg.bak-antes-ming"; fi
  magick "$OUT/$NOME.png" -quality 85 "$LOJA/$NOME.jpg"
  echo "[petshop] ok: $NOME" | tee -a /tmp/lote-ming-petshop.log
done
echo "[petshop] CONCLUÍDO $(date)" | tee -a /tmp/lote-ming-petshop.log
