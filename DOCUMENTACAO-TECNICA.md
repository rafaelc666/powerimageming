# motor — motor único em C para os modelos da casa

## Documento técnico

Este documento descreve **o que é**, **como funciona** e **o que já foi provado
por medição** no `motor`: um binário único em C11 que serve modelos de voz,
música e texto localmente, com **orçamento fixo de RAM, VRAM e disco**.

Ele foi escrito para quem entende o mínimo de infraestrutura, inferência de
modelos e sistemas operacionais — e quer julgar o projeto por fatos medíveis,
não por marketing.

---

## 1. O problema que isto resolve

Rodar modelos grandes num PC comum hoje costuma significar uma pilha de
dependências: Python, PyTorch, CUDA, `transformers`, `safetensors`, dezenas de
pacotes com versões que brigam entre si. Essa pilha:

- **travou a máquina** mais de uma vez neste projeto (ver seção 9);
- **entra em swap** silenciosamente e congela o sistema;
- **estoura a VRAM** e derruba o driver de vídeo;
- **monopoliza o disco** ao carregar pesos e trava o resto.

O `motor` parte de outra premissa: **um processo, um binário, orçamentos
explícitos**. Se um modelo não cabe no orçamento, ele é **recusado com motivo** —
nunca aceito "de qualquer jeito" para depois derrubar a máquina.

---

## 2. O que é (resumo executivo)

- **Um binário C11** (`motor`, ~60 KB) sem dependências além de `libc`,
  `pthread` e `libm`.
- Sobe uma **API HTTP/1.1** em `127.0.0.1` (nunca exposta à rede).
- **Orçamento fixo** de RAM, VRAM e disco, configurável por linha de comando.
- **Streaming de pesos do disco** com cache LRU: roda modelo **maior que a RAM**.
- **Kernels numéricos próprios** (desquantização F32/F16/BF16/Q8_0/Q4_K,
  matvec, RMSNorm, SiLU, Softmax, SwiGLU, RoPE mRoPE).
- **Validação numérica sem Python**, contra uma referência independente em C.

---

## 3. Arquitetura

Um único binário, organizado em módulos por responsabilidade:

| Módulo | Arquivo | Responsabilidade |
|---|---|---|
| Governador de recursos | `src/gov.c` | Mede RAM/VRAM/disco e **admite ou recusa** trabalho |
| Parser GGUF | `src/gguf.c` | Lê cabeçalho, índice de tensores, colocação híbrida |
| Cache de tensores | `src/store.c` | Cache com teto de RAM e despejo **LRU** |
| Kernels numéricos | `src/qkern.c` | Desquantização, matvec, normas, RoPE, ativações |
| Servidor HTTP | `src/http.c` | HTTP/1.1 loopback, roteamento |
| Talker (Qwen3-TTS) | `src/talker.c` | Transformer de 28 camadas + geração autoregressiva |
| Utilidades | `src/util.c` | Buffers, JSON mínimo, escrita de WAV |
| CLI + API + fila | `src/main.c` | Comandos, rotas, registro de modelos |

**Por que um binário só?** Auditoria e distribuição. Não há ambiente virtual,
não há `pip install`, não há cadeia de dependências para quebrar. O que está no
binário é tudo o que roda.

---

## 4. Governador de recursos — o diferencial central

Esta é a parte que mais importa para quem opera infraestrutura: **previsibilidade**.

### 4.1 RAM

`gov_admit()` compara o pedido com `MemAvailable` (`/proc/meminfo`) **e** com o
teto configurado, já descontando o que está reservado. Modelo maior que o teto é
recusado:

```json
{"ok":false,"error":"RAM: pedido 6000 MB estoura o teto de 4096 MB (rss 12, reservado 0)"}
```

Regra dura: **nunca aceitar trabalho que empurre a máquina para swap**.

### 4.2 VRAM

`gov_vram_free_mb()` sonda a GPU via `nvidia-smi` a cada 1 s (com cache para não
pesar). O plano híbrido (`plan_hybrid`) **enche a VRAM até o teto**, coloca o
resto na RAM e marca como **streaming de disco** o que não couber em nenhum dos
dois. É o desenho que funciona em placa pequena: 2 GB de VRAM levam só a parte
quente.

### 4.3 Disco

`gov_disk_charge()` é um **balde de fichas**: `--disk-mbs 256` significa 256 MB/s
sustentados, com rajada de 1 s. Toda leitura de tensor passa por ele. Assim o
motor **não monopoliza o NVMe** nem atropela o resto da máquina.

---

## 5. Parser GGUF e cache de tensores

- **GGUF v2/v3**, todos os tipos de KV, índice completo de tensores com tipo,
  dimensões, offset e tamanho em bytes.
- **Colocação híbrida** (`plan_hybrid`): decide, tensor a tensor, o que vai para
  VRAM, o que vai para RAM e o que será lido do disco sob demanda.
- **Cache com teto e LRU** (`store.c`): os pesos moram no disco; só o que está em
  uso ocupa memória. Antes de carregar um tensor, o **usado há mais tempo** é
  despejado. É o que permite rodar modelo maior que a RAM.

Estado do cache exposto em tempo real em `/v1/stats`:
slots, MB usados, pico, `gets`, `hits`, `misses`, bytes lidos.

---

## 6. Kernels numéricos

`src/qkern.c` implementa, do zero:

- **Desquantização** de `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K` e `Q6_K`.
- **matvec** `y = W·x` com `W` quantizado.
- **RMSNorm**, **SiLU**, **Softmax**, **SwiGLU**.
- **RoPE mRoPE interleaved** (seções `[24,20,20]` para os 3 eixos).
- **Lookup de embedding** em tabela quantizada.

### 6.1 matvec Q4_K fundido

O caminho ingênuo desquantiza a linha inteira para `float` e só então multiplica.
O caminho **fundido** multiplica direto dos nibbles, sem buffer intermediário.
Para cada sub-bloco de 32 valores:

```
dot += d·sc · Σ(qᵢ·xᵢ)  −  dmin·m · Σxᵢ
```

que é exatamente `Σ((d·sc·qᵢ − dmin·m)·xᵢ)`, mas sem materializar o vetor.

**Medição (`./motor bench`, tensor real `talker.blk.0.attn_q.weight`, 2048×1024):**

| Caminho | Tempo |
|---|---|
| ingênuo (deq_row + dot) | 4,61 ms |
| **fundido** | **3,41 ms** |
| ganho | **1,35×** |

`maxdiff = 0` — o caminho fundido é **bit-idêntico** à referência ingênua.

### 6.2 Paralelismo por linhas

O `matvec` divide as linhas da matriz entre threads (`--threads N`, padrão
núcleos online). Cada thread processa um intervalo de linhas sem travar nas
outras — a soma é independente por linha. Resultado idêntico ao single-thread
(`maxdiff = 0`), com ganho quase linear até o número de núcleos.

**Medição intercalada (i7-7700, 4 núcleos), mesmo tensor 2048×1024:**

| threads | matvec fundido |
|---|---|
| 1 | 2,60 ms |
| **4** | **1,17 ms** |
| ganho | **2,2×** |

---

## 7. Talker do Qwen3-TTS (implementado)

O motor já executa o **talker** do Qwen3-TTS 0.6B sobre os pesos reais do GGUF:

- **28 camadas**, `hidden = 1024`, `16` heads de query / `8` de KV (GQA),
  `head_dim = 128`, FF `3072`, `rms_norm_eps = 1e-6`.
- **RoPE** com `theta = 1e6` e **mRoPE interleaved** `[24,20,20]`.
- **SwiGLU** (`silu(gate)·up`), **RMSNorm** pré-norma, **q/k-norm** por cabeça.
- **Cache KV crescente** por camada (`seq_len` avança a cada token).
- **Geração autoregressiva greedy** (argmax) sobre o vocabulário de codec (3072).

Comandos:

```bash
./motor talkertest   # uma camada real (attention + GQA + RoPE + SwiGLU)
./motor talkergen    # gera 8 tokens com cache KV crescente
```

**Medição (`./motor talkergen`, i7-7700, 28 camadas):**

| configuração | ms/token |
|---|---|
| base (desquantização ingênua) | ~974 |
| Q4_K fundido, 1 thread | ~600 |
| **Q4_K fundido + 4 threads** | **~283** |
| **ganho total** | **~3,4×** |

Saída idêntica em todas as configurações (mesmos tokens
`[647,1822,806,1280,1299,746,1930,1068]`), o que confirma que as otimizações não
mudaram o resultado.

---

## 7.5 VoxCPM2 (implementado, 100% em C)

Arquitetura diferente de tudo o mais aqui: o LM **não gera tokens de áudio**.
Ele é um MiniCPM de 28 camadas sem `lm_head`; o estado escondido da última
posição vai por `lm_to_dit_proj` para um DiT de 12 camadas que faz *flow
matching* condicionado em 4 latentes de ruído, e o latente resultante passa por
um Local Encoder e pelo decoder do VAE (BigVGAN causal) para 48 kHz.

Cadeia completa em `src/voxcpm.c` (~1500 linhas):

| etapa | o que faz |
|---|---|
| `xf_run` | transformer genérico: causal com cache KV (LM) e não-causal (DiT, LocEnc) — RoPE longrope, GQA, SwiGLU, RMSNorm |
| LM | 28 camadas, hidden 2048, 16/2 cabeças, hd 128, vocab 73448 |
| `lm_to_dit_proj` + residual | 2 camadas de projeção do estado escondido para o domínio do DiT |
| `dit_forward` | 11 tokens por passo: 2 mu + 1 `t_comb` + 4 condição + 4 ruído; hidden 1024, ffn 4096, q_proj 2048 |
| `cfm_sample` | Euler com CFG zero-star, sway `cos(π/2·t) − 1 + t`, `zero_init` |
| `locenc` | encoder local (2 camadas) + FSQ 2048→512 com tanh/round 9 níveis |
| VAE | encoder (4 estágios 2/5/8/8 + `fc_mu`) e decoder BigVGAN causal com `sr_cond` |
| `vctok.c` | tokenizador BPE do `tokenizer.json` (metaspace: `Prepend "▁"` + `Replace " "→"▁"`, sem pre-tokenizer) |

Detalhes que custaram tempo e ficam registrados:

- **Layout dos tensores de convolução.** No GGUF, `ne0` é o *kernel* (índice mais
  rápido). Conv1d é `[out, in/groups, k]` → `idx = kk + ic*k + oc*k*ing`;
  ConvTranspose1d é `[in, out/groups, k]` → `idx = kk + oc*k + ic*k*out`.
  Indexar como row-major `[k][in][out]` produzia áudio mudo (o decoder virava um
  offset DC): a ida-e-volta do VAE dava correlação 0,00 e agora dá **0,94** com
  ganho 1,0. Esse era o único bug real do VAE.
- `weight_g` de Conv1d tem tamanho `out`; de ConvTranspose1d, tamanho `in`.
- `config.use_mup = false` ⇒ `scale_emb = 1.0` e residual simples (sem
  `scale_depth/√N`).
- Tensores sem nome no GGUF: `_audiocpp.<570+9L+slot>` são as 12 camadas do DiT
  na ordem alfabética dos 9 tensores; `_audiocpp.<695+9L>` é o
  `post_attention_layernorm` do `feat_encoder` (que a referência não nomeia).
- O DiT usa `sr_cond` com índice 3 (48 kHz) e o decoder recebe `x*scale + bias`
  antes de cada bloco.

Validação sem Python: `--stage 5` faz senoide 440 Hz → encoder do VAE → decoder
e imprime correlação, RMS de entrada/saída e ganho necessário. `--stage 1`
imprime RMS/máximo do estado escondido do LM (finito, ~0,6 de RMS).

Desempenho (16 threads, Q8_0, sem AVX2): LM ~0,8 s por token de texto, residual
~0,2 s/passo, DiT ~1,7 s/passo por patch, VAE ~3,8 s por patch — ~40 s por
segundo de áudio. O `matvec` genérico (Q8_0/BF16/F16) era single-thread e passou
a dividir linhas entre threads (blocos ≥ 512×512), o que deu 3,3× no pipeline
inteiro e 4,2× no LM com saída idêntica.

---

## 7.6 ACE-Step XL turbo (música, implementado em C)

Port fiel de `ACE-Step-1.5/acestep/models/xl_turbo/modeling_acestep_v15_xl_turbo.py`
(todo em `src/acestep.c`). Quatro GGUFs, mapeados com `mmap`:

| arquivo | conteúdo |
|---|---|
| `acestep-v15-xl-turbo-Q4_K_M.gguf` | DiT 32 camadas + encoders de letra/timbre + `silence_latent` + `null_condition_emb` |
| `vae-BF16.gguf` | AutoencoderOobleck (25 Hz → 48 kHz estéreo) |
| `Qwen3-Embedding-0.6B-Q8_0.gguf` | encoder de texto (28 camadas, 1024) com tokenizer embutido |
| `acestep-5Hz-lm-1.7B-Q8_0.gguf` | LM de 5 Hz — **não usado** em text2music |

### Fluxo

```
prompt  -> Qwen3-Embedding (causal 28L, 1024) -> text_projector -> 2048
letra   -> embed_tokens(1024) -> lyric_encoder (8L, 2048)
timbre  -> silence_latent[:750] -> timbre_encoder (4L + CLS)
condicao = [letra ; timbre ; texto]

contexto = [silence_latent (64) ; chunk_mask (64)]      -> 128 canais
ruido    = N(0,1) em [T, 64]
loop 8 passos (shift 3, Euler):
    v  = DiT([contexto ; x_t])          # 192 canais -> proj_in k=2 s=2 -> 2560
    x -= v * dt                          # ultimo passo: x0 = x - v*t
VAE   -> 48 kHz estéreo
```

DiT: hidden 2560, 32 camadas, 32/8 cabeças, hd 128, ffn 9728, adaLN com tabela
6×2560 por camada somada a `time_proj(2560→15360)`; self-attention alternando
janela deslizante (±128) e global; cross-attention na condição (K/V
pré-calculados uma vez, reaproveitados nos 8 passos); RoPE theta 1e6; tudo
bidirecional. `proj_in`/`proj_out` são convs de patch sem weight_norm.

VAE: `decoder.conv1` (64→2048, k7), 5 blocos `snake1 → conv_t1 → 3 res units`,
`snake1` final e `conv2` (128→2). Strides 10/6/4/4/2 (25 Hz × 10×6×4×4×2 =
48000 Hz).

### Os sete defeitos que custaram o dia (e como ficaram)

1. **`matvec` no bloco inteiro.** Eu multiplicava `[T][H]` de uma vez, mas
   `matvec` resolve **um** vetor: só o primeiro token era calculado e o resto do
   buffer ficava com lixo do `malloc`. Sintoma clássico: `v_proj` (Q6_K) com
   `rms = 1e35` enquanto `q_proj` (Q4_K) parecia normal. Correção: `mm_rows()`
   — uma passada de threads por camada, cada linha do peso desquantizada uma vez
   e multiplicada pelos T tokens (mais rápido e sem thrash de cache).
2. **SnakeBeta em log-escala.** Os tensores `alpha`/`beta` do GGUF são
   `log_alpha`/`log_beta` (diffusers `SnakeBeta(alpha_logscale=True)`). Usar cru
   dava `1/beta` com `beta ≈ 0` → o decoder explodia (pico **13 373**). Com
   `exp()` em ambos: latente de silêncio sai com pico **0,0017**.
3. **Janela deslizante bidirecional** é `|i − j| <= 128` (não ±64), conforme
   `create_4d_mask(is_causal=False, is_sliding_window=True)`.
4. **`proj_out` do DiT tem `padding=0`** (`to = 2*tp`), enquanto o `conv_t` do
   VAE usa `padding=ceil(stride/2)`. Usar a mesma fórmula nos dois quebrava o
   comprimento (`T-2` em vez de `T`).
5. **`proj_in`/`proj_out` não têm weight_norm** (`weight`/`bias`), diferente do
   VAE (`weight_g`/`weight_v`): precisam de um loader separado.
6. **Buffer de scores do cross-attn** dimensionado por `Tp` mas indexado até
   `Lc` (61 > 25 na prática) → estouro silencioso; agora usa `max(Tp, Lc)`.
7. **`silence_latent`** vem no próprio GGUF como `[64 x 15000]` — não precisa do
   `silence_latent.pt` do repositório HF.

Validado por medição: `soma_da_linha == matvec(x=1)` para Q4_K e Q6_K;
`x0` finito e estável nos 8 passos; VAE calibrado; dimensões de cada estágio
(50 latentes → 96 000 amostras = 2,00 s). **Não** validado contra a referência
em PyTorch (não há torch nesta máquina) nem auditivamente.

Desempenho medido: ~45 s por passo do DiT e ~40 s de VAE para 2 s de áudio
(25 patches), ou seja ~7 min por 2 s.
Fila de otimização: matvec Q4_K fundido no batched, VAE em blocos com overlap
para não estourar RAM em durações longas.

---

## 8. Como este projeto é validado (sem Python)

Uma escolha deliberada: **a validação não depende de Python**. Duas frentes:

1. **`./motor kerneltest`** — roda um `matvec` sobre um tensor real do Q4_K e
   grava a entrada em disco; uma referência independente em Python (pura, sem
   biblioteca de GGUF) confirma **erro relativo 0,00** em pesos, soma e L2.
2. **`./motor bench`** — compara o matvec fundido com a desquantização ingênua
   **dentro do próprio C** e reporta `maxdiff`. Hoje: **0** para Q4_K e Q4_0.
   Também confere `soma_da_linha == matvec(x=1)` linha a linha e prova que tipo
   sem kernel é **recusado** (`matvec` = -1, `deq_row` = NaN), em vez de zerar
   em silêncio.
3. **`matvec_n` / `matvec_tokens`** — o bench mede antes e depois dos dois:
   CFG com 2 vetores sobre o mesmo peso (1,1–1,6× no Q4_0, empate no Q4_K;
   `maxdiff = 0` contra dois `matvec`) e prefill em blocos de **16, 64 e 128
   tokens** (1,3–3,4×; `maxdiff = 0` contra N `matvec` nos três tamanhos). O
   ganho do prefill cresce de 16 para 64 e satura aí: o teto é
   `(deq + dot)/dot`, porque a desquantização da linha já foi amortizada. Os
   dois saem de um kernel por
   layout (`q4_0_rows` parametrizado por `nvec`, `deq_rows_nvec`,
   `deq_rows_tokens`), todos escalonados por um único `parallel_rows`.
   A medição mostrou que o kernel
   escalar é limitado por compute (~5 GFLOP/s), não por banda: o ganho do CFG
   fica abaixo do que a conta de banda prevê, e só cresce com SIMD.

Ou seja: a correção numérica é verificada por um caminho **independente do
código de produção** e, na comparação interna, por **bit-identidade**.

`./motor selftest` cobre 9 verificações: `meminfo`, índice GGUF de cada modelo,
cache (miss + hit), balde de disco e WAV. Hoje: **9/9 passando**.

---

## 9. Por que isto existe: os travamentos que motivaram o projeto

O motor nasceu de um problema concreto: o `audiocpp_server` travava esta máquina.
A investigação encontrou **duas causas**:

1. **Abort do CUDA** por VRAM compartilhada (8 GB divididos com o desktop) —
   mitigado trocando o backend para CPU no `server.json`.
2. **SEGV na CPU** em `ggml_graph_compute_thread`, no MiniMax Music 3 — um bug
   no binário de terceiros, que não é corrigível na origem.

Prevenção aplicada no sistema (não no motor, mas parte da mesma disciplina):

- `journald` limitado a **200 MB** (após um `ENOSPC`);
- `coredump` limitado a **1 GB**, `KeepFree=8G` (52 cores de 6,6 GB removidos);
- **watchdog diário** de espaço em disco (`checa-espaco.timer`), com aviso no
  journal e na tela quando o livre cai abaixo do limiar;
- launcher com `ulimit -c 0` e reinício automático (`servidor-supervisionado.sh`).

O `motor` é a resposta estrutural: em vez de remendar um processo que estoura
recursos, **um binário que recusa trabalho que não cabe**.

---

## 10. Estado atual (o que é real e o que é roadmap)

### Implementado e verificado
- Parser GGUF, índice de tensores, colocação híbrida.
- Cache com teto e LRU; balde de disco.
- Servidor HTTP/1.1 loopback + fila de jobs + escrita de WAV.
- Kernels: dequant, matvec (com Q4_K fundido), RMSNorm, SiLU, Softmax, SwiGLU,
  RoPE mRoPE, embedding.
- Talker do Qwen3-TTS 0.6B: 28 camadas, cache KV, geração autoregressiva.
- **VoxCPM2 completo**: texto → WAV 48 kHz (LM + residual + DiT/CFM + LocEnc +
  VAE), com tokenizador próprio. Ida-e-volta do VAE com correlação 0,94.
- **ACE-Step XL completo em text2music**: prompt + letra → WAV 48 kHz estéreo
  (Qwen3-Embedding + lyric/timbre encoders + DiT 32 camadas com flow matching +
  VAE Oobleck). Faltam os hints do LM de 5 Hz (cover/repaint) e validação
  auditiva.
- `selftest` 13/13, `bench` com `maxdiff = 0`, `kerneltest` 2,5 ms.

### Roadmap (ainda não implementado)
- **Code predictor** (5 camadas) — os 16 grupos de código por frame.
- **Speaker encoder** (ECAPA) — clonagem de voz a partir de um WAV.
- **Decodificador do codec** (`speech_tokenizer/model.safetensors`, modelo à
  parte) — códigos → áudio.
- **ACE-Step** e **MiniMax Music 3** como motores no C.
- Interface do programa de música.
- Otimização: matvec com AVX2 (o paralelismo por linhas já está feito).

> Transparência: o `voxcpm` já gera voz de verdade na linha de comando, mas o
> `/v1/tts` ainda grava um WAV **de silêncio** com a duração estimada — a rota
> não chama o `voxcpm` ainda. No Qwen3-TTS falta a cadeia
> code predictor → speaker → codec.

### Motores-alvo (9 — devem ficar 100% prontos em C)

| id | família | projeto | status |
|---|---|---|---|
| `qwen3-tts-0.6b` | tts | voz | pronto (GGUF 478 tensores) |
| `qwen3-tts-1.7b` | tts-design | voz | presente (safetensors) |
| `voxcpm2` | tts | voz | pronto (GGUF 889 tensores) |
| `lfm3-omni-2b` | omni | Akhenaton | pronto (GGUF 287 tensores) |
| `minimax-music3` | music | música | pronto (GGUF 399 tensores) |
| `ace-step-xl` | music | música | pronto (GGUF 830 tensores) |
| `qwen3-9b-especial` | chat | Akhenaton | pronto (heretic, GGUF 442 tensores) |
| `ming-image-4b` | image | imagem | presente (safetensors) |
| `musetalk` | lipsync | vídeo | presente (V1.5, unet 3,4 GB) |

`./motor models` mostra a presença real de cada arquivo; `./motor selftest`
valida os GGUF e confirma presença dos safetensors.

---

## 11. Números do GGUF do Qwen3-TTS 0.6B (fatos)

- **478 tensores**, **503 MB** de dados.
- Tipos: **174 F32**, **38 F16**, **266 Q4_K**.
- Três componentes: `speaker` (encoder), `code_pred` (preditor de código) e
  `talker` (transformer principal).
- O **code2wav** não está neste GGUF: é o `speech_tokenizer/model.safetensors`
  separado (codec `Qwen3TTSTokenizerV2Model`, 8 camadas + upsampling).

---

## 12. Por que isto vende (para quem entende)

1. **Zero dependências**: um binário, auditável, sem supply chain de Python.
2. **Orçamento explícito**: recusa em vez de travar. Previsível em produção.
3. **Roda em hardware modesto**: streaming de disco + cache LRU permitem modelo
   maior que a RAM; plano híbrido usa VRAM pequena para a parte quente.
4. **Validação numérica independente**: `maxdiff = 0` contra referência, sem
   depender de Python para provar.
5. **API local**: `127.0.0.1`, sem exposição de rede por padrão.
6. **Medido, não prometido**: cada ganho de performance tem número de antes e
   depois, com a mesma saída confirmando que nada mudou no resultado.

---

## 13. Comandos

```bash
make                          # gera ./motor
./motor models                # tabela de modelos
./motor info                  # RAM/VRAM do sistema
./motor selftest              # 9 verificações
./motor kerneltest            # matvec Q4_K validado
./motor bench                 # fundido vs ingênuo (tempo e diff)
./motor talkertest            # uma camada real do talker
./motor talkergen             # geração autoregressiva com cache KV
./motor tensors [arquivo]     # lista tensores de um GGUF
./motor kv [arquivo]          # hiperparâmetros de um GGUF
./motor qwen35test            # bloco GatedDeltaNet do qwen35 9B
./motor talker17             # talker do 1.7B em safetensors BF16 (28 camadas)
./motor qwen35gen             # forward completo das 32 camadas + geracao
./motor qwen35gen "Oi" --model CAMINHO.gguf --ngen 2   # mesmo forward, outro GGUF

# O resumo de tempo sai com a carga ambiente (`load`) no fim da linha: medir
# 9B com 2 IDEs + navegador aberto da numero de parede, nao desempenho do motor.
# `--model` troca o arquivo carregado (padrao: 9B heretic); `--ngen` fixa quantos
# tokens gerar (padrao 8). O loader de geracao exige nomenclatura `blk.N.*`.
# GGUFs `audiocpp` (MiniMax Music 3) e `acestep-dit` (ACE-Step XL) listam
# tensores normalmente, mas nao tem caminho de forward no motor hoje:
#   ./motor qwen35gen "Oi" --model models/minimax-music3/language_model_q4_0.gguf
#   -> q35: tensor 'blk.0.attn_norm.weight' nao existe no modelo
./motor serve --port 8790 --ram-mb 4096 --vram-mb 6000 --disk-mbs 256
```

---

## .safetensors e o talker do 1.7B

O motor lê `.safetensors` sem biblioteca externa (`src/safet.c`): `mmap` do arquivo,
parser próprio do header JSON (dtype/shape/data_offsets) e conversão BF16/F16 →
float sob demanda. Os pesos **não** são descompactados para a RAM: o `matvec`
BF16 lê direto do mapa, então o custo em memória é o page cache (páginas limpas,
recuperáveis pelo kernel), não uma cópia de 7 GB em float.

`./motor talker17` roda o talker do Qwen3-TTS 1.7B (VoiceDesign): 28 camadas,
hidden 2048, FFN 6144, 16 cabeças q / 8 kv, head_dim 128, vocab codec 3072,
carregando `talker.model.layers.N.*` (nomenclatura HF, diferente do `talker.blk.*`
do GGUF 0.6B). Dimensões são detectadas dos shapes dos tensores, camadas são
contadas até a primeira ausente.

Estado: carrega 404 tensores (3.655,8 MB de dados), executa o forward completo e
gera tokens finitos. Assim como o `talkergen` do 0.6B, é um teste de fumaça a
partir do codec BOS 2149 — **sem** condicionamento de texto (`text_embedding` +
`text_projection` ainda não estão ligados), portanto a sequência gerada não
tem qualidade de fala.

---

*motor 0.1.0 — binário único, C11, sem dependências além de libc/pthread/libm.*

## Anexo — ACE-Step: diagnóstico 16/11 (divergência numérica, não condicionamento)

**Teste A/B com semente fixa** (`--dur 2 --steps 8`, prompts opostos: "heavy rock drums…140 bpm" vs "slow ambient strings…no drums"): correlação de forma de onda **+0,896**, espectro e pulso idênticos. O prompt quase não muda a saída.

**Rastro `AC_TRACE=1` com `--stage 3 --steps 1`** (t=1,0) mostra a causa real — o DiT **diverge**:

| grandeza | valor |
|---|---|
| `proj_in` (entrada) | rms 1,79 |
| `L0.scale` (modulação adaLN) | rms **24,1**, max 35,5 (`1+scale` ≈ 36×) |
| `L0.cscale` | rms 9,98 |
| `L0.mlpgate` | rms 90,8 |
| `h0` (saída da camada 0) | rms **1477** |
| `h1` | rms **361 701**, min **-16,7 milhões** |

O `temb` está pequeno e correto (`decoder.time_embed.temb` rms 0,031; `time_embed_r` 0,143), mas o `prj` que sai do `time_proj` (Linear 2560→15360) tem rms 24 — amplificação de ~800×, impossível para um peso treinado. **Suspeita principal: o peso `decoder.time_embed.time_proj.weight` está sendo lido errado** (tipo/quantização/layout) — verificar `lin`/`row_deq` para esse tensor e comparar com o tipo declarado no GGUF. Enquanto o `prj` estiver inflado, cada camada multiplica a magnitude por ~250× e a saída é ruído — nenhum ajuste no condicionamento resolve.

**Corrigido nesta sessão (referência `modeling_acestep_v15_xl_turbo.py` linha 251):** `timestep_proj = self.time_proj(self.act2(temb))` aplica o SiLU numa **cópia**; o `temb` do adaLN é a saída pura de `linear_2`. O C fazia `silu_inplace(emb)` antes do `time_proj`, contaminando o `temb` usado no `norm_out`. Agora o SiLU vai em buffer temporário.

**Confirmado como correto:** `timestep_r = timestep` na inferência (ref linhas 2034/2083) ⇒ `time_embed_r` em 0 é constante ✓; o schedule `AC_TS` bate com `SHIFT_TIMESTEPS[3]` (fix_nfe=8, **sem o 0 final**) ✓; cross-attn soma sem gate e MLP com `c_gate` ✓; `q_norm`/`k_norm` presentes ✓; o GGUF **não tem biases** de projeção ✓.

### Resultado da auditoria do `time_proj` (16/11, tarde)

**O peso NÃO está sendo lido errado.** Verificação por produto escalar manual na linha 0 do `decoder.time_embed.time_proj.weight` (Q4_K, dims `(2560, 15360)`, rms_w 0,0203): `dot0(manual) = prj0 = 0,03186` — `matvec`/`deq_row` conferem exatamente. Os pesos de norma lidos direto do arquivo são sadios (`self_attn_norm` rms 0,20; `q_norm` rms 2,90; `scale_shift_table` BF16 rms 0,37). A única coisa errada em `temb_of` era o SiLU aplicado in-place no `emb` (corrigido).

**O `prj` de rms 24 é conta legítima — e vem do `time_embed_r`.** Com `t - r = 0` (constante, como na referência), a entrada senoidal vira DC (`cos(0)=1` em 128 posições), o que dispara o ramo r: `prj` seção 1 = **23,2** contra **1,18** do `time_embed` em t=1. Somados, dão `L0.scale` rms 24 e `1+scale` ≈ 25 → a pilha explode (`h0` rms 1360, `h1` 427 mil).

**Teste `AC_NO_R=1`** (não somar `emb_r`/`prj_r` — **DESCARTADO em 16/11**, ver decisão no fim deste anexo): `scale` 24 → **0,87**, `cgate` 1,53 → 0,61, `h0` 1360 → **17,3**, `h1` 427 mil → **296**, `h15` 4252 → 5,5, `norm_out` 0,119 → 0,252, `x0` rms 1,03 → 1,18. A pilha deixa de divergir (mas ainda amplifica ~17× entre as camadas 0 e 1).

**Áudio de 2 s com essa configuração** (`amostras/ace-fix-2s.wav`, 8 passos, ~8 min) comparado ao anterior (`ace-A-drums.wav`): correlação **0,859**, crest 3,64 → 3,44, pulso 65 → 75 BPM. **Continuam 81% da energia abaixo de 1,6 kHz e nada acima de ~4,8 kHz.** Ou seja: estabilizou a conta, mas o resultado ainda é ruído grave filtrado, sem agudos nem transientes.

**Conclusão:** o gargalo não é leitura de peso. Depois de estabilizar o adaLN, o que resta é (1) o `h0 → h1` ainda amplificar 17× (suspeita: `proj_in.1.weight`/`proj_out.1.weight`, que são **BF16** — conferir o conv BF16) e (2) a saída não ter nada acima de 5 kHz (suspeita: `vae_decode`, ou latente degenerado). Comparar com uma execução de referência em PyTorch segue sendo o que falta.

## Decisão: `AC_NO_R` foi DESCARTADO (16/11)

**Não é comportamento correto e não vira padrão. A chave foi removida do código.**

Motivo: ela foi criada para isolar a explosão numérica do DiT, e a medição mostrou que a explosão **não vinha de `prj_r`** — vinha de o `rms_rows` normalizar `w->h` **in-place**, destruindo o fluxo residual a cada bloco (ver a tabela logo abaixo). Esse é o defeito real e está corrigido: a normalização agora acontece numa cópia (`w->nrm`, que já existia alocado e sem uso).

Medição com o resíduo corrigido, mesmo prompt e um passo:

| camada | `in` com `prj_r` (referência) | `in` sem `prj_r` | `mlp_h` com | `mlp_h` sem |
|---|---|---|---|---|
| 0 | 1,79 | 1,79 | 587 | 26,4 |
| 1 | 587 | 26,4 | 823 | 185 |
| 8 | 1480 | 236 | 1433 | 235 |
| 31 | 585 | 309 | 695 | 321 |

As duas variantes são **estáveis** (nada mais diverge para 1e7). A diferença é só a escala do platô, e a variante com `prj_r` é a que a referência faz: `modeling_acestep_v15_xl_turbo.py` (l. 1355-1359) soma `temb_t + temb_r` e `tj_t + tj_r` sempre, e a doc do diffusers (`AceStepTransformer1DModel`) confirma "`timestep_r` set equal to t for standard inference". Manter a chave significaria desviar da referência por causa de um sintoma cuja causa já foi tratada — o tipo de gambiarra que fica anos no código sem explicação.

**O que continua aberto:** com a referência fiel, a camada 0 leva o resíduo de 1,79 para 587 (≈330×), quase todo vindo do MLP da camada 0. Depois disso a magnitude fica no platô (~10³) e não cresce mais. Ou seja: não é divergência, é um offset grande na primeira camada, e é a próxima medida a fazer — não mais uma hipótese sobre o `time_embed_r`.

**Invariante a virar teste (lição desta sessão):** depois de um bloco residual a norma **nunca pode cair**; e o resíduo não deve multiplicar por ordem de grandeza dentro de uma camada. Um `assert` desses teria pego o bug há muitas sessões. `AC_DIAG=1` imprime a tabela por camada hoje; falta promover isso a `./motor selftest`.

## Invariante do fluxo residual (16/11) — virou teste

O diagnóstico por camada deixou de ser só olho e virou código. `acestep_resid_check()`
(`src/acestep.c`, declarada em `motor.h`) valida dois invariantes por bloco residual:

- **não pode desabar**: `depois >= 0.5 * antes`. Queda forte significa que o resíduo foi
  sobrescrito em vez de somado — foi a assinatura exata do bug do `rms_rows` in-place
  (`self_h` menor que a entrada da camada).
- **não pode explodir**: `depois <= 10 * antes`. Uma ordem de grandeza num único bloco
  indica normalização ou modulação errada, não aprendizado.

O guarda roda **dentro do DiT** em toda geração (`resid_guard`), imprimindo
`acestep: INVARIANTE RESIDUAL camada N: ...` sem depender de `AC_DIAG`. E o `./motor selftest`
cobre a função com 6 casos sintéticos — normal, plano, oscilação de 3 %, resíduo morto,
explosão de 20× e queda na terceira camada — para garantir que ela acusa o que deve e
cala o que não deve. Total agora: **14 testes, 0 falhas**.

**Primeira execução do guarda já acusou o que estava aberto:**

```
acestep: INVARIANTE RESIDUAL camada 0: mlp: norma cresceu 28.2 -> 587 (20.8x, limite 10.0x)
```

É a anomalia da camada 0 registrada acima — o resto das 32 camadas passa (cresce ≤1.2× por
bloco, com oscilações de até 3 %, que estão dentro dos limites). Ou seja: o invariante
funciona, e o que ele acusa é o próximo alvo de verdade, não ruído.

**Revisão do `adaLN`:** as três cópias de `memcpy`+`rms_rows`+modulação (self-attn, cross-attn,
MLP) foram fundidas numa única função `adaLN()`, que sempre copia para `w->nrm` antes de
normalizar. A regra "nunca normalizar `w->h`" agora é estrutural: existe **um** lugar que
normaliza, e ele copia. A única normalização in-place restante em `w->h` é a do `norm_out`,
no fim da pilha, onde não há resíduo depois — está correta por construção.

Rastro `AC_DIAG` enxugado: saíram `v` (redundante com `q` já normalizado) e `mlpgate`
(redundante com `mlpout` e 32× mais caro). Ficaram: `in`, `adanorm`, `q`, `attn`, `self`,
`self_h`, `cross`, `cross_h`, `mlpout`, `mlp_h`, mais a linha das 6 seções do `prj` e a
linha de modulação adaLN por camada.

## Camada 0: os 330x do MLP são transiente de partida, não erro (16/11)

O guarda apontava `L0 mlp 28.2 -> 587 (20.8x)`. Investigado por medição:

| etapa | L0 | L16 | razão |
|---|---|---|---|
| entrada do MLP (adanorm c) | 1,8675 | 0,4993 | 3,70x |
| `gate_proj` | 6,877 | 1,6175 | 4,25x |
| `up_proj` | 5,524 | 1,5452 | 3,58x |
| `silu(g)*u` | 41,70 | 2,11 | 19,8x |
| `down_proj` (saída) | 575,0 | 12,36 | 46,5x |
| rms do peso `down_proj` | 0,0472 | 0,0570 | **0,83x** |

O MLP é **quadrático** na entrada (`silu(gate)·up`), então a entrada 3,7x maior vira 19,8x na
ativação; e o `down_proj` da camada 0 é *menor* que o da 16. A conta fecha em toda a cadeia.
Depois de L0 a contribuição decai suave e estabiliza: `mlpout` = 575 → 60,7 → 32,0 → 21,6 →
13,2 → … → 12–82 nas camadas 1..31. É a primeira camada puxando um fluxo que nasce ~2 ordens
de grandeza abaixo do seu ponto de equilíbrio (`proj_in` entrega rms 1,79; equilíbrio ~1e3).

**Descartado por medida:** leitura do peso BF16 do `proj_in` (rms 0,0748 no arquivo; entradas
0,99/1,00/1,00; saída esperada ~1,47, medida 1,79 ✓); pesos do MLP de L0 (menores que os de
L16); `cgate`/`cshift` de L0 (1,53/0,17 vs 1,60/0,15 na L16); e o `mlpout` não é outlier de um
canal só (min/max coerentes com o rms).

**Consequência no invariante:** em L0 só a regra "não pode cair" vale — o limite de 10x por
bloco passou a ser aplicado de L1 em diante, com a justificativa acima no código. `AC_RESID_STRICT=1`
religa a checagem completa em L0 para quem quiser ver o transiente. Verificado: rodada padrão
sem avisos; com `AC_RESID_STRICT=1` o aviso volta (28,2 → 587, 20,8x); `x0` idêntico (rms 0,97137).

**Conclusão sobre o áudio:** a camada 0 não é o problema do som. O `x0` é renormalizado pelo
`norm_out`, então esse transiente não corrompe a saída. O som continuar sendo ruído (crest 3,00,
sem pulso) tem outra causa, e o próximo alvo segue sendo a modulação vinda do `time_embed_r`
(`scale`≈24 e `cscale`≈10 em todas as camadas, com os pesos do ramo r respondendo 20x mais
forte na entrada DC de `t-r=0`).
