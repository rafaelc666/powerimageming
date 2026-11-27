#!/usr/bin/env bash
# lote-ming-produtos.sh — gera imagens de produtos com o MOTOR MING (C),
# UM POR VEZ (nunca dois), e instala em assets/img/loja/<nome>.jpg do Lava.
# Espera a amostra atual terminar antes de começar.
set -u
MOTOR="/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c/motor"
LOJA="/mnt/hd1/dev-projetos 10/LavaFacil/assets/img/loja"
OUT="/tmp/ming-lote"
mkdir -p "$OUT"

# aguarda a amostra/concorrente terminar
while pgrep -f "motor ming-gen" >/dev/null 2>&1; do sleep 30; done

# nome_arquivo|seed|prompt
PRODUTOS=(
"cera-liquida|11|foto de produto: pote de cera líquida carnaúba em estúdio, fundo cinza claro limpo, iluminação suave, alta qualidade"
"cera-pasta|12|foto de produto: lata de cera em pasta automotiva em estúdio, fundo cinza claro limpo, iluminação suave"
"luva-lavagem|13|foto de produto: luva de lavagem automotiva chenille colorida em estúdio, fundo cinza claro limpo"
"microfibras|14|foto de produto: pilha de panos de microfibra automotivos em estúdio, fundo cinza claro limpo"
"aspirador|15|foto de produto: aspirador portátil automotivo 12V em estúdio, fundo cinza claro limpo"
"escova-rodas|16|foto de produto: escova de rodas automotiva com cabo em estúdio, fundo cinza claro limpo"
"pretinho|17|foto de produto: frasco de pretinho para pneus em estúdio, fundo cinza claro limpo"
"limpa-vidros|18|foto de produto: spray limpa-vidros automotivo com rodo em estúdio, fundo cinza claro limpo"
"polidor-farois|19|foto de produto: kit polidor de faróis automotivo com aplicador em estúdio, fundo cinza claro limpo"
"aromatizante|20|foto de produto: aromatizante automotivo de madeira em estúdio, fundo cinza claro limpo"
)

# se a amostra existir, vira o shampoo (sem regerar)
if [ -f /tmp/amostra-shampoo.png ]; then
  echo "[lote] amostra -> shampoo-automotivo"
  cp /tmp/amostra-shampoo.png "$OUT/shampoo-automotivo.png"
fi

for item in "${PRODUTOS[@]}"; do
  IFS='|' read -r NOME SEED PROMPT <<< "$item"
  echo "[lote] $NOME (seed $SEED) — $(date +%H:%M)"
  "$MOTOR" ming-gen --prompt "$PROMPT" --seed "$SEED" --out "$OUT/$NOME.png" >> /tmp/lote-ming.log 2>&1 || { echo "FALHOU $NOME"; continue; }
  # backup da atual e instala a nova (jpg 85%)
  if [ -f "$LOJA/$NOME.jpg" ]; then cp "$LOJA/$NOME.jpg" "$LOJA/$NOME.jpg.bak-antes-ming"; fi
  magick "$OUT/$NOME.png" -quality 85 "$LOJA/$NOME.jpg"
  echo "[lote] ok: $NOME"
done
echo "[lote] CONCLUÍDO $(date)"
