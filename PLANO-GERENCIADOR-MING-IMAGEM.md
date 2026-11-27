# PLANO — GERENCIADOR MULTIMODAL DO MING DE IMAGEM

> Estado: **APROVADO pelo dono em 16/11/2026** (requisito verbal, martelo batido).
> Objetivo único: gerenciador que roda o **Ming Image** (difusão) e **aceita
> imagem como entrada** para manter contexto entre interações. **Sem ComfyUI**,
> **sem colibri/Qwen como núcleo**, **sem Python obrigatório** (motor em C, padrão `motor-c`).

---

## 1. Requisito (na íntegra, do dono)

> "Eu pedi a porra de um gerenciador de LLM pro Ming de imagem. Expliquei que ele
> precisa aceitar imagem pra manter contexto."

Interpretação técnica:
1. Carregar e executar o modelo de **imagem** do Ming (diffusion), num servidor próprio;
2. As interações podem **incluir imagem** (input multimodal) — ex.: "esta imagem está escura, gere uma versão melhor"; o sistema mantém **contexto** entre chamadas;
3. Trocar o ComfyUI: nenhuma dependência do ComfyUI (não religar a 8188);
4. Não usar LLM de texto puro (colibri/Qwen) como identidade do Ming.

---

## 2. Estado atual (fatos verificados em 16/11)

| Item | Estado |
|---|---|
| Checkpoint de difusão | `ming_image_0.1_design_int8_convrot.safetensors` (~5,8 GB) — presente em `ComfyUI/models/diffusion_models/` |
| Text encoder | `ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors` (CLIPLoader **type=qwen_image**) |
| VAE | `ming_image_vae_bf16.safetensors` |
| Workflow de referência (ComfyUI, para validar saídas) | UNETLoader + CLIPLoader(qwen_image) + VAE + KSampler (euler/simple, 12 passos, cfg 1.0) + VAEDecode + SaveImage |
| Motor C da casa | `motor-c` (BlueBookStudio): `motor` cataloga `ming-image-4b` (6000 MB RAM) mas **não tem geração de difusão implementada** |
| Hardware | CPU-only (GTX 1070 sm_61 sem kernels; regra da casa). Difusão 4B em CPU: lento (minutos), mas viável (já era o regime do ComfyUI) |
| Backend de texto atual | colibri Qwen3.6 (8095) — **descartado** para o Ming |

---

## 3. Arquitetura alvo

```
                ┌──────────────────────────────────────────────┐
                │   API REST (loopback, ex.: 8790)             │
                │   POST /v1/image   {prompt, imagens[], ...}  │
                │   GET  /v1/context (sessão)                  │
                └──────────────┬───────────────────────────────┘
                               │
               ┌───────────────┴───────────────────────────────┐
               │              ORQUESTRADOR (C)                 │
               │  • sessões multimodais (DNA/contexto)         │
               │  • governador RAM/VRAM/disco (já existe)      │
               └───────┬──────────────────────┬────────────────┘
                       │                      │
        ┌──────────────┴───────────┐  ┌───────┴──────────────────┐
        │  MÓDULO DE DIFUSÃO       │  │  MÓDULO DE CONTEXTO      │
        │  (Ming Image, em C)      │  │  (visão + linguagem)     │
        │  • text encoder qwen_image│  │  • codifica imagens →    │
        │  • UNet diffusion 4B      │  │    tokens de contexto    │
        │  • VAE decode             │  │  • mantém histórico da    │
        │  • sampler euler (12)     │  │    conversa com imagens   │
        └───────────────────────────┘  └───────────────────────────┘
```

Decisões de arquitetura:

- **A. Geração de imagem em C** (padrão `motor-c`): reusar o mesmo tipo de streaming/governador já validado para VoxCPM2/ACE-Step. O Ming é **safetensors** (não GGUF): precisa de loader de safetensors (já existe no motor-c para listar tensores — expandir para carregar/executar).
- **B. Contexto multim** (a parte que o dono exige): precisa de um **encoder de visão** que transforme imagem em representação de contexto. Candidatos a avaliar, em ordem:
  1. O próprio **text encoder qwen_image** do checkpoint (se aceitar patches de imagem — validar; é o caminho mais barato e "da casa");
  2. Um **VL pequeno** já suportado pelo motor-c ou GGUF (ex.: um Qwen3-VL ou similar 2–4B em Q4) para descrever/entender a imagem e manter diálogo;
  3. Fallback leve: um pipeline "imagem → descrição (captioning) → contexto de texto" usando o VL acima.
- **C. API:** padrão OpenAI-ish (`/v1/image` novo), sessões nomeadas (como o `ming-engine` fazia com `/completion`, mas AGORA com imagens no payload).
- **D. Sem ComfyUI, sem colibri/Qwen como núcleo**: compliance com decisão fixa.

---

## 4. Fases (com entregáveis mensuráveis)

| Fase | Entregável | Critério de aceite |
|---|---|---|
| **F 0** | Catálogo + API já existentes no `motor-c` (models/info/stats) | `./motor models` mostra `ming-image-4b` (já OK) |
| **F 1** | **Gerador de imagem mínimo em C**: carregar safetensors do Ming (unet + text encoder qwen_image + VAE) e produzir 1 imagem (1024×768, euler 12, cfg 1.0) | Imagem válida; comparação com output de referência do ComfyUI (mesmos seed/prompt) com similaridade visual aceitável (~SSIM ≥ 0,8 ou juízo do dono) |
| **F 2** | **Contexto multimodal**: o motor aceita `imagens[]` no payload; sessão guarda histórico com imagens codificadas (encoder de visão do item 3B) | Fluxo: enviar imagem → perguntar "o que é?", "clareia" → resposta coerente e imagem editada gerada a partir do contexto |
| **F 3** | Interface de uso (CLI/TUI Rust ou web simples) apontando ao gerenciador | Dono usa o fluxo completo sem ComfyUI |

Estimativa honesta: F 1 é o maior risco (seafetensors diffusion em C puro) — 2–4 semanas de 1 agente C dedicado; F 2 depende do encoder de visão (1–2 semanas); F 3 pequena.

---

## 5. Riscos e decisões abertas

- **Safetensors vs GGUF:** converter os pesos do Ming para GGUF (como já é feito p/ voz/música) pode reusar kernels Q4_K do motor-c, mas exige conversão fiel (risco de qualidade). Decisão: tentar **loader safetensors direto** primeiro (F 1), GGUF como alternativa se o desempenho ficar intratável.
- **Encoder de visão:** é o item mais incerto; validar cedo (F 2 começa com uma prova de conceito de captioning).
- **CPU-only:** tempo de geração alto; aceitar (regime já conhecido) ou planejar futura placa NVIDIA com kernels (fora de escopo agora).
- **Não rejeitar o trabalho do `ming-engine`:** está na lixeira (`lixeira/ming-engine-conversa-20261116`) caso algo útil (sessões, API, DNA) sirva de referência — mas não voltar a usá-lo como base.

---

## 6. Quem executa

- **Agente 1 (C/performance):** F 1 (loader safetensors + sampler) e F 2 (encoder).
- **Este workspace:** F 3 (interface), validação com o dono, registro no arquivo001.
- **Dono:** aceite visual de cada fase (F 1 e F 2).

---

## 7. Referências

- Checkpoints: `/mnt/hd1/dev-projetos 3/BlueBookStudio/ComfyUI/models/` (`diffusion_models/ming_image_0.1_design_int8_convrot.safetensors`, `text_encoders/ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors`, `vae/ming_image_vae_bf16.safetensors`).
- Motor C: `/mnt/hd1/dev-projetos 3/BlueBookStudio/motor-c/` (`DOCUMENTACAO-TECNICA.md`, `ESTADO-ACE-STEP.md`).
- Decisão fixa anti-ComfyUI e requisito multimodal: `/mnt/hd1/arquivo001.md` (16/11).
