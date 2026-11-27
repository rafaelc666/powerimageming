# PowerImageMing (MOTOR)

Motor de modelos da casa em **C puro** — estrela do projeto: o **Ming Image**
(difusão NextDiT + Wan VAE), 100% local, sem ComfyUI, sem nuvem, sem venv.

Um binário (`motor`) que serve API HTTP + CLI + interface gráfica nativa
(MOTOR Studio GTK4 e SPA web embutida). Ming de imagem, TTS (Qwen3-TTS,
VoxCPM2), música (ACE-Step, MiniMax Music 3), lip-sync (MuseTalk) e chat
(Qwen3.5 9B, Spark-X2.6) no mesmo núcleo.

## Ming Image — validação numérica

Cada estágio foi comparado contra torch/ComfyUI por dumps elemento a elemento:

| Etapa | Desvio vs torch |
|---|---|
| Forward DiT (M2) | 0.007% |
| Sampler 12 passos (M3) | 1.25% |
| Decode VAE (M4) | **0.000%** (pixel-exato, maxdiff 0.00000) |
| Encode VAE (M5a) | **0.000%** |
| Caminho omni com refs (M5b) — DNA de personagens | **0.000%** (maxdiff 0.00023) |

- **Determinismo**: mesma seed → mesma imagem (xorshift64).
- **Consistência**: refs de personagem/cenário via latente ×8.0064 (DNA-01, DNA-02…).
- **Resolução configurável** (novidade): `--ht/--htw/--hth` — grade de patches
  hm×wm → latente 2hm×2wm → imagem 8hm×8wm (padrão 8×8 = 128px; 64×64 = 1024px).
- **Backend GPU (experimental)**: bridge libtorch cu124 (matmul + conv2d bf16
  em CUDA). CPU permanece o caminho estável e validado; o caminho GPU está
  em desenvolvimento (caç de corrupção de heap em gradações grandes em curso).

## Uso

```bash
make            # binário `motor`; `make studio` compila a UI GTK4 (opcional)

# Geração (CLI)
./motor ming-gen --prompt "uma mulher brasileira sorrindo" --seed 42 --out saida.png
./motor ming-gen --prompt "..." --ht 64 --out 1024.png          # 1024×1024
./motor ming-gen --prompt "..." --ref ref_latente.bin --out.png  # consistência

# API HTTP (o mesmo fluxo da interface)
./motor serve --port 8090
POST /v1/ming {"prompt":"...","seed":42,"ht":64}   → imagem em /v1/ming/img/…

# Interface
./motor-studio.sh   # sobe o motor e abre a SPA web (http://127.0.0.1:8090/)
./studio            # UI nativa GTK4 (aba Imagem, Voz, Música, Modelos, Jobs)
```

## Arquitetura

```
src/
├── ming.c        gerenciador Ming (paths, stages, ming-gen, threads GPU)
├── ming_m2.inc   forward DiT (NextDiT) + sampler euler 12 passos
├── ming_vae.inc  decoder/encoder VAE (Wan) + v_decode_full (resolução livre)
├── gpu.cpp/.h    backend GPU opcional (libtorch cu124, bf16)
├── qkern.c       kernels de matvec quantizado (Q4_K/Q4_0/Q8/bf16)
├── safet.c       loader safetensors (mmap)
├── gov.c         governador de RAM/VRAM/disco
├── http.c        servidor HTTP embutido
├── studio.c      MOTOR Studio (GTK4 + libadwaita)
└── …             TTS/música/lip-sync/chat dos demais motores da casa
```

Sem Python, sem CUDA toolkit obrigatório, sem venv — os pesos são mmap'ados
(`ming_image_0.1_design_bf16.safetensors`, VAE e text encoder qwen_image).

## Status

| Módulo | Estado |
|---|---|
| Ming imagem (CPU, 128px→resolução configurável) | **estável** — 19 imagens de produção geradas |
| Ming imagem (GPU libtorch) | experimental |
| Ming contextos/refs (DNA) | validado (M5b exato) |
| Text encoder completo no ming-gen | roadmap (hoje usa ctx pré-computado) |
| TTS / música / lip-sync / chat | ver `DOCUMENTACAO-TECNICA.md` |

## Por quê

Substituir o ComfyUI (12+ GB de RAM, venv, CUDA kernels por GPU) por um
binário auditável de ~500 KB que roda até em GPU antiga (GTX 1070) via CPU,
com saída numericamente idêntica ao torch.

## Licença

MIT — veja [LICENSE](LICENSE).

Se o projeto te ajudar, considere uma contribuição:
**Pix (CPF): 019.662.659-56**
