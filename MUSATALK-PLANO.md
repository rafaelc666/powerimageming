# Plano — Motor MuseTalk em C (motor-c)

> Dono: construção do motor `musetalk` (lip-sync, MuseTalk V1.5) no `motor-c`.
> Regra da casa: **tudo em C, zero dependência Python no runtime/validação do motor**;
> binário único com governador de recursos (RAM/VRAM/disco) — carga que não cabe é
> recusada, nunca swap/travamento. Uma carga pesada por vez.
> Coordenação: **não conflitar** com trabalho em curso em `acestep.c` e com a fila
> MiniMax Music 3 — MuseTalk evolui em módulo isolado (`src/musetalk.c`) e wiring mínimo.

## 1. Estado atual (levantado)

- **Registro**: `musetalk` já existe em `MOTOR_MODELS` (`src/main.c`), família `lipsync`,
  path `../../dev-projetos 2/lipsync-lab/MuseTalk/models/musetalkV15/unet.pth`.
  `selftest` trata `.pth/.safetensors` como presença `[INFO]`. **Não há** `musetalk.c`
  nem comando/rota de inferência.
- **Assets disponíveis** (`dev-projetos 2/lipsync-lab/MuseTalk/models/`):
  - `musetalkV15/unet.pth` (~3,4 GB, PyTorch zip/store, 690 entradas) + `unet_fp16.pth`
    + `musetalk.json`.
  - `sd-vae/diffusion_pytorch_model.bin` + `config.json` (AutoencoderKL).
  - `whisper/pytorch_model.bin` + `config.json` + `preprocessor_config.json` (whisper-tiny).
  - `dwpose/dw-ll_ucoco_384.pth`, `face-parse-bisent/*.pth`, `syncnet/latentsync_syncnet.pt`.
- **Referência de pipeline**: `musetalk/models/unet.py`, `vae.py`,
  `whisper/audio2feature.py`, `utils/preprocessing.py`, `utils/blending.py`,
  `scripts/inference.py` (repo local).

## 2. Arquitetura do MuseTalk V1.5 (o que o motor precisa reproduzir)

Pipeline por vídeo (face 256×256 em espaço latente):

1. **Entrada**: vídeo (frames) + áudio.
2. **Pré-processamento facial**: detecção/alinhamento de face + landmarks (dwpose/mmpose)
   → bbox por frame (com `bbox_shift`), crop 256×256, coordenadas para composição;
   máscara da região (metade superior usada no latente mascarado).
3. **Áudio → condição**: Whisper-tiny **encoder** (d_model 384, 4 camadas, 6 cabeças,
   ffn 1536, 80 mels) extrai embeddings; fatiamento por frame/fps em janela temporal
   → sequência de áudio 384-dim por frame; `PositionalEncoding` sen/cos (gerável em C).
4. **VAE encode (SD VAE ft-mse, latente 4 canais, 256→32, blocos [128,256,512,512],
   GN 32)**:
   - `ref` half-masked → `masked_latents`
   - `ref` completa → `ref_latents`
   - concat canal → entrada UNet **8 canais** `[1,8,32,32]` (escala `scaling_factor`).
5. **UNet2DConditionModel** (condicionado no áudio por cross-attention, `cross_attention_dim=384`):
   - config v15: `in_channels=8`, `out_channels=4`, `sample_size=64`,
     `block_out_channels=[320,640,1280,1280]`, `layers_per_block=2`,
     `down/up` com CrossAttn, `norm_num_groups=32`, `attention_head_dim=8`.
   - forward por frame (latente mascarado+ref, condição áudio) → latente predito (4 ch).
6. **VAE decode** → imagem 256×256; **blend/paste** de volta no frame original (máscara
   de face/parsing para borda suave) usando bbox/coords.
7. **Mux** áudio original + frames em vídeo final (ffmpeg).

> Nota: o UNet opera em espaço latente “inpainting” condicionado por áudio; o número de
> passos/timestep exato do forward de inferência V1.5 deve ser confirmado no grafo de
> `scripts/inference.py`/`realtime_inference.py` ao implementar (MVP: reproduzir o
> caminho de inferência fiel, não o treino).

## 3. Formato de pesos (decisão de base)

- **Hoje**: `.pth`/`.bin` = arquivos zip do PyTorch (conteúdo pickle + tensores) —
  não legíveis diretamente por `gguf.c`/`safet.c`.
- **Meta**: pesos **mmapáveis** pelo motor, sem Python em runtime.
  - Preferência: **safetensors por componente** (`unet_v15.safetensors`,
    `sd_vae.safetensors`, `whisper_tiny_encoder.safetensors`) com nomes/shapes/dtypes
    preservados; fallback GGUF se facilitar reuso de `deq/matvec` quantizado.
  - `PositionalEncoding` é determinística (sen/cos) → gerar em C, não precisa de peso.
- **Conversão (one-shot, fora do binário)**: os `.pth` exigem desserialização do formato
  PyTorch. Estratégia pragmática: conversor executado uma única vez no ambiente que já
  possui os pesos/stack de leitura (`.venv-muse` do projeto ou equivalente) para emitir
  safetensors; o artefato convertido passa a ser a fonte do motor e o Python não entra
  mais no ciclo de build/run/validação do `motor-c`. (Alternativa futura: utilitário C
  que leia o zip+storage sem pickle completo, se o layout permitir — avaliar em S1.)
- **Ação S1**: inventariar nomes/shapes/dtypes exatos de cada componente e congelar o
  mapa de nomes do safetensors antes de portar kernels.

## 4. Estratégia de implementação (estágios, isolados)

Cada estágio expõe `--stage N` e valida isoladamente; respeita governador (`gov_admit`,
cache LRU, balde de disco) e processa **por frame/chunk** (nunca materializar tudo).

| Estágio | Entrega | Critério de aceite |
|---|---|---|
| **S0 — Spec** | `MUSATALK-PLANO.md` (este), inventário de tensores/ops, grafo de inferência V1.5 | lista de ops, shapes, I/O e dependências fechada |
| **S1 — Pesos** | conversão unet/vae/whisper → safetensors; loader no motor | `./motor tensors <arquivo>`/leitura confere contagens e shapes |
| **S2 — VAE SD** | `AutoencoderKL` em C (conv, ResNet, GN, atenção mid, scale) enc/dec | roundtrip/estatísticas em imagem 256 (ref. offline) |
| **S3 — Whisper encoder** | mel 80 + stem conv + 4 blocos encoder (attn/ffn/LN/GELU) | embeddings 384-dim com shape/energia coerentes vs ref. |
| **S4 — UNet** | UNet2DCond (ResBlock, SpatialTransformer/CrossAttn áudio 384, down/mid/up, in8/out4) | forward único determinístico, saída 4ch finita/estável |
| **S5 — Pré/pós** | slicing de áudio por frame, normalização/máscara, resize/crop/blend | paridade geométrica nos crops/máscaras |
| **S6 — Pipeline e integração** | loop por frame + composição + mux; CLI `musetalk` e job API | vídeo com lipsync gerado, orçamento respeitado |

## 5. Módulos e wiring (sem tocar caminhos críticos alheios)

- **Novo**: `src/musetalk.c` (e header interno se seguir padrão do repo), com funções
  `musetalk_run/musetalk_generate(..., stage)` e helpers (VAE/Whisper/UNet/preproc).
- **Wiring mínimo** (pontos isolados, quando compilar): `motor.h` (protótipos),
  `main.c` (subcomando `musetalk` + rota/job), `Makefile` (objeto). Não alterar lógica
  de `acestep.c`/MiniMax.
- **Reuso**: `gguf.c`/`safet.c` (mmap+parse), `store.c` (cache/LRU), `gov.c`
  (admit/disco), `qkern.c` (dequant, matvec, norm/ativação/softmax) — estender ops de
  visão (conv2d, groupnorm, attention 2D/cross, interpolate) em arquivo próprio ou
  `qkern.c` conforme convenção local, mantendo `maxdiff`/testes onde couber.
- **I/O externo**: leitura/escrita de vídeo/áudio pode orquestrar `ffmpeg` (ferramenta
  do sistema) para demux/mux/PCM; o **núcleo de inferência** permanece em C no binário.

## 6. Dependências de visão (risco principal) — plano faseado

- **dwpose / detecção de face / face-parse-bisent** são redes e/ou detectores próprios.
  - Fase A (MVP ML): validar S3/S4 com entradas pré-processadas fixas (crops/coords/feats
    de referência) → prova o core numérico em C.
  - Fase B: portar os forwards das redes de visão cujos pesos existem (dwpose, bisenet,
    possivelmente S3FD/landmarks conforme pipeline real) para C após conversão de pesos;
    componentes puramente geométricos (bbox, crop, affine, blend gaussiano/poisson simples)
    implementados em C.
- `syncnet` é tipicamente métrica/treino — confirmar se entra na inferência V1.5; se não,
  fora do caminho crítico.

## 7. Validação (sem Python no motor)

- **Numérica offline**: gerar, uma única vez, dumps de referência (tensores
  intermediários/estatísticas) para casos fixos e comparar no motor (erro absoluto/relativo,
  correlação) via `--stage` e arquivos de checagem — comparação feita pelo próprio C
  quando possível.
- **Funcional**: vídeo curto fixo + áudio fixo → saída determinística (seed/config fixa);
  inspeção de sincronização e ausência de artefatos graves.
- **Recursos**: medições de RSS/tempo por frame e recusa correta quando orçamento estoura.

## 8. Riscos e mitigação

| Risco | Mitigação |
|---|---|
| Conversão `.pth` (pickle/nomes HF↔diffusers) inconsistente | inventário de chaves em S1 + mapa congelado + checagem de shapes |
| Lacuna de ops (conv2d, GN, cross-attn 2D, up/downsample SD) | implementar por estágio (S2→S4), testar isolado com `--stage` |
| Pipeline de visão complexo | fasear: core ML primeiro, visão/geom. depois; contratos de I/O claros |
| Custo CPU/memória alto | streaming por frame, cache de pesos quentes, governor + chunking |
| Divergência do forward V1.5 (timestep/scheduler/posenc) | seguir `scripts/inference.py` e configs v15 como fonte de verdade |

## 9. Próximos passos imediatos (ordem segura)

1. **S0 detalhado**: extrair inventário de chaves/shapes de `unet.pth`, `sd-vae`,
   `whisper` e ler `scripts/inference.py`/`realtime_inference.py` para fixar o grafo
   exato de inferência V1.5 (timestep, janelas de áudio, máscara/blend).
2. **S1**: definir e executar conversão one-shot → safetensors; validar com
   `safetensors`/`tensors` no motor.
3. **Esqueleto**: criar `src/musetalk.c` (load + `--stage 0` smoke: abre modelos e
   reporta shapes) e wiring mínimo — só então kernels S2+.

---
*Este plano é o ponto de partida do motor MuseTalk no motor-c; atualizar conforme
achados de S0/S1 (especialmente grafo exato de inferência e mapa de pesos).*
