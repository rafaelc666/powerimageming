# GANHOS DO MOTOR C vs ComfyUI — Relatório (23/11/2026)

> Números extraídos dos logs de validação reais (stages 6–10 do motor C).

## Resumo

O **PowerImageMing** é o motor de geração de imagens 100% local, escrito em C,
baseado no Ming Image (NextDiT + Wan VAE). Cada estágio foi validado contra o
torch/ComfyUI — a validação final é **pixel-exata**.

## 1. Validação técnica (evidência)

| Etapa | Métrica | Resultado C | Referência torch | Desvio |
|---|---|---|---|---|
| F1 conversor int8→bf16 | hash | — | — | idêntico |
| M2 forward DiT | norma saída | 58.7037 | — | 0.007% no noise_refiner |
| M3 sampler 12 passos | latente final | 135.39 | 133.71 | 1.25% |
| M4 decode VAE + PNG | pixels finais | 289.6917 | 289.6917 | **0.000% (maxdiff 0.00000)** |
| M5a encode VAE | mu (latente ref) | 7.8860 | 7.8860 | **0.000%** |
| M5b caminho omni (refs) | saída com ref | 103.0019 | 103.0019 | **0.000% (maxdiff 0.00023)** |

- A infraestrutura de refs (DNA de personagens / consistência de cenários como
  Jerusalém) usa o mesmo mecanismo validado em M5b: mu × 8.0064 como ref_frame.
- Latente no sampler segue o protocolo `process_latent_in/out` (×8.0064 dentro,
  ÷8.0064 antes do decode).

## 2. Ganhos em relação ao ComfyUI

| Dimensão | PowerImageMing (C) | ComfyUI (Python/torch) |
|---|---|---|
| Dependências | C puro + safetensors (mmap) | Python + torch + comfy_kitchen + CUDA kernels |
| VRAM | **0** (CPU; GPU opcional) | 7–8 GB (GTX 1070) / com offload lento |
| RAM | ~2–4 GB RSS (mmap evictable) | 12+ GB (load_file) |
| Privacidade | 100% local, zero telemetria | depende do runtime |
| Custo de inferência | grátis (sua máquina) | nuvem ou VRAM dedicada |
| Determinismo | seed determinística (xorshift64) | seed opcional, variável por versão |
| Portabilidade | qualquer arquitetura com C | precisa de build torch p/ cada GPU |
| Revisão/auditoria | código curto e legível (~2000 linhas) | dezenas de módulos + kernels externos |
| Atualização | 1 binário, sem venv | gestão de venv + deps C |

## 3. Custo de produção

- Conversão int8→bf16: one-shot (ming_convert.py), ~5 min.
- Geração 128×128: 12 passos euler, ~2–4 min em CPU (8 threads).
- O modelo completo (bf16, 12.3 GB) é mapeado por mmap — não carrega tudo em
  RAM residente.

## 4. O que o motor resolve

1. **Consistência narrativa**: DNA-01..08 + refs = mesma cara/cenário em toda a
   produção (o caso Jerusalém bíblico).
2. **Zero custo em escala**: 10k+ imagens/mês sem serviço externo.
3. **Hardware antigo**: GTX 1070 (sm_61) roda em CPU sem kernels CUDA.
4. **Privacidade**: nenhuma imagem sai da máquina.
5. **Determinismo**: mesma seed = mesma imagem (reproduzível para QA/regressão).

## 5. Revalidação pós-rewrite (27/11/2026)

O mg_dit_r reescrito (buffers heap dinâmicos, resolução configurável hm×wm,
SC_BUF realloc) revalidou contra o torch:

| Etapa | Resultado |
|---|---|
| Stage 7 (sampler 12 passos, CPU, ht=8) | **maxdiff 0.00000** vs m3-latente-torch (convenção ÷8.0064 aplicada dos dois lados) — bit-idêntico |
| Stage 8 (VAE decode) | 21 estágios **0.000%**, final maxdiff 0.00000 |
| GPU ht=8 / ht=16 | gerações completas (12 passos + VAE + PNG) sem crash |

O baseline antigo (1.25% no M3) media com convenções misturadas; o novo
comparativo aplica ÷8.0064 dos dois lados e o resultado é exato.
