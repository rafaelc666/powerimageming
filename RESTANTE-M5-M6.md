# RESTANTE-M5-M6.md — o que falta no motor C do Ming (handoff, 22/11 noite)

> Dono: Rafael. Contexto: 30M de tokens restantes na sessão — este MD garante
> a continuidade. Estado completo também em /mnt/hd1/arquivo001.md (seções M4
> FECHADO, M5, LOTE DE FERRAMENTAS) e na memória motor-c-ming-f6-geracao.

## O QUE JÁ ESTÁ FECHADO (não mexer, não re-validar)

- **F1** conversor int8→bf16 (`tools/ming_convert.py`) — hash-validado.
- **M2** forward DiT (`src/ming_m2.inc`, stage 6) — 0.007% no noise_refiner.
- **M3** sampler euler 12 passos (stage 7) — latente 1.25% vs torch.
- **M4** decode VAE + PNG writer (`src/ming_vae.inc`, stage 8) — **PIXEL-EXATO**,
  21 estágios 0.000%, final maxdiff 0.00000. Saídas: /tmp/m4-pixels-c.bin,
  /tmp/m4-c-preview.png.
- **M5a** encode VAE (stage 9) — **EXATO**: 16 estágios 0.000%, mu final
  7.8860 = 7.8860. Convencões provadas: encode espera imagem RGBA [0,1]
  (wrapper) = [-1,1] direto; mu é SEM scale; **ref_frame = mu × 8.0064**
  (process_latent_in — normaliza a variância do latente pra variância do
  ruído: 63.14 ≈ norma do randn 4096 el).
- C com mmap 12 GB = seguro (páginas evictable). Torch `load_file` 12 GB =
  MATA O ZCODE (6 quedas) — **NADA de torch >2 GB com o ZCode vivo; debug
  por componente (safe_open lazy) ~1.6 GB é O método** (ming_ref_leve.py).

## O QUE ESTÁ EM CURSO — M5b: o bug do caminho omni (stage 10)

**Sintoma**: DiT com 1 ref_frame: C final 67.12 vs torch 103.00 (34.8%).
SEM ref: 3.5% (normal, faixa M2). O ref no C causa queda de norma
(105.76→67.12) vs torch (109.61→103.00) — o ref "puxa" demais no C.

**Já provado IGUAL ao torch (não é o bug)**:
- patchify + x_embedder: main 732.4067/377.8670 (torch) vs 732.4075/377.8680 (C) ✓
- noise_refiner.0: total 1027.92 vs 1027.90 ✓ ; noise_refiner.1: 1022.45 vs 1022.72 ✓
  (ferramentas: tools/ming_ref_leve.py — torch LEVE ~1.6 GB — + dumps do C
  /tmp/m5c-embed-main|ref|nr0|nr1.bin + compara tools/compara-m5.py)
- ref_frame norma 63.1381 exato nos dois lados ✓
- `static float sc[MG_NTOT]` no mg_attn era overflow (96<160) mas caía em
  padding; JÁ corrigido p/ MG_NTOT_R.

**Suspeito atual**: o INPUT do layer-0 (X = [capout(32) + img(128)]):
torch layer-0 input = 2795.68 (hook no trace completo) mas a soma C
(capout 1042.56 + img 1022.72 = 1462) não fecha — **ou o capout do C no
stage 10 ≠ 1042.56 (ctx diferente?) ou algo entra a mais no torch**.
O print `X(layer-0 IN)` foi inserido em mg_dit_r (MG_TRACE_LAYERS=1 no
stage 10) + dump /tmp/m5c-X-in.bin. O run stage 10 em fundo deve ter
gravado /tmp/m5-stage10.log.

**Próximos passos (ordem)**:
1. Ler /tmp/m5-stage10.log → ver `capout(pós-ctxref)` e `X(layer-0 IN)`.
2. Se capout_C ≈ 1042.56 e X_C ≈ 1462: o torch 2795.68 tem algo a mais
   (2.5× no cap) → re-checar o context_refiner/cap_embedder no caminho
   omni (o ctx é o mesmo oraculo-ctx.bin — M2 validou; SUSPEITAR do
   `direct_context`/`ref_contexts` ou do temb no stage 10).
   Ferramenta: estender ming_ref_leve.py p/ cap_embedder+context_refiner
   (~0.6 GB) e comparar elemento a elemento com o C.
3. Se X_C ≈ 2795.68: o input tá certo e o bug é DENTRO dos 30 layers
   (suspeitar rope das refs nos layers — posições (34, h, w) — e a
   atenção com 160 tokens). Comparar L00..L29 (log do trace:
   /tmp/m5-dit-trace.log tem as normas por layer do torch COM ref:
   L00 2888.32 ... L29 42525.68; o C imprime as mesmas com MG_TRACE_LAYERS=1).
4. Fix cirúrgico → stage 10 sem trace → aceitar com desvio ≤ ~4% (a
   acumulação f32(C)/bf16(torch) do M2). O `efeito do ref` deve ser
   POSITIVO e proporcional ao torch (maxdiff ~1.38, todos os tokens mudam).

## M6 — ming-gen (depois do M5b fechado)

1. CLI: `motor ming-gen --prompt "..." --seed N --dna DNA-05|--ref <img> --out /tmp/out.png`
   - fluxo: conditioning (ctx real via TE — HOJE MVP usa ctx pré-computado
     / cache .bin por prompt; TE completo = v2) → ruído seed → 12 passos
     euler (mg_dit_r com refs se DNA/ref) → **latente ÷ 8.0064** (M4 provou
     que o decode espera o latente SEM scale mas o pipeline real comfy
     aplica process_latent_out = ÷8.0064 — decidir pela SSIM vs ComfyUI)
     → mg_vae_encode? NÃO — decode (stage 8 embutido) → PNG (v_png ✓).
2. HTTP `/v1/ming` (o motor já tem http.o) + progresso por passos.
3. **Primeira imagem 100% casa**: 128×128 de validação → depois 1024×1024
   com SSIM vs ComfyUI ≥ 0.8 (run pesado: o C é seguro; o ComfyUI de
   referência = só com o dono/ZCode fechado).
4. Consistência: `--dna DNA-05` lê data/characters/<id>/images/*.jpg →
   mg_vae_encode (stage 9 embutido) → ×8.0064 → refs. O caso de uso
   Jerusalém (prompts-jerusalem-biblica.md) = mesmo mecanismo com
   imagem-âncora de cenário.

## RÉGUAS DA MÁQUINA (inalienáveis)

- NUNCA torch >2 GB com o ZCode vivo (6 quedas provadas). Componente ≤2 GB ok.
- NUNCA ComfyUI para Ming (diretiva fixa). 12 passos não corta (qualidade).
- pkill nunca na mesma cadeia que cita o alvo; `npx paperclipai onboard`
  NUNCA em background (derrubou o ZCode #6) — interativo na mão do dono.
- Repos da lista do dono (8) instalados/registrados em projetos.md ✓
  (FreeVideo AppImage em _IA/apps/freevideo/ — o dono testa depois).
- Esteira Sophia rodando desde 15:36 — avisar o dono quando terminar
  (log /tmp/esteira-biblioteca.log).
