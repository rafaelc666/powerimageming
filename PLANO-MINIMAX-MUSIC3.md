# MiniMax Music 3 — gate do SEGV e plano das 5 partes

Estado: **gate fechado, interface LM → códigos fechada (seção 3), decisão de
memória do AR fechada (seção 5: residente — CPU sob `gov_admit` ou GPU; `Store`
com teto está fora), Parte 0 fechada
(kernel Q4_0, `maxdiff = 0`), Parte 1 fechada (condition encoder, 11 verificações
e oráculo em torch), Partes 2–5 sem código.**
Modelo: `models/minimax-music3/` — 5 GGUFs, 8,44 GB, 1012 tensores.

---

## 1. O gate

Pedido: reproduzir o SEGV conhecido na CPU em `ggml_graph_compute_thread` ao
carregar o `language_model_q4_0.gguf` e dizer a causa antes de implementar.

### 1.1 O SEGV não acontece no carregamento do LM

O registro de crash (journald + coredumpctl, PID 1933871, 13/11 22:05) mostra a
pilha real:

```
#0 ggml_graph_compute_thread.isra.0 (audiocpp_server + 0x22941c3)   x6 threads
#1 GOMP_parallel / libgomp
#2 ggml_graph_compute                       (audiocpp_server + 0x2297b6b)
#3 MiniMaxMusic3DepthDecoderRuntime::Impl::generate
#4 MiniMaxMusic3DepthDecoderRuntime::generate
#5 MiniMaxMusic3ArRuntime::Impl::generate_frame_hiddens_into
#6 MiniMaxMusic3ArRuntime::generate_frame_hiddens
#7 MiniMaxMusic3PipelineRuntime::Impl::generate
```

O LM já tinha carregado e rodado. O log da sessão (`/tmp/audiocpp-music.log`)
marca, na mesma sessão:

```
21:58:30 minimax_music3.global_lm.weights.buffer_mb 5325.7
21:58:50 minimax_music3.depth.weights.buffer_mb      681.0
21:59:04 minimax_music3.ar.batched_decode.graph.build_ms 154.4
22:04:49 SEGV
```

Ou seja: o defeito está no **decodificador RVQ de profundidade**, ~5 min depois
de o LM estar carregado — não no load, não nos pesos, não no GGUF.

### 1.2 A instrução exata

Desmontando `audiocpp_server + 0x22941c3` (base do binário `0x55edce926000`):

```
22941b4: mov 0x10(%rbp),%rcx     ; rcx = cgraph->nodes
22941c3: mov (%rcx,%rax,8),%rax  ; <-- FALHA: cgraph->nodes[node_n]
```

`si_code = SEGV_MAPERR`, erro 4 (leitura, página não presente), endereço
`0x7f9124b77d88` — **idêntico nas 6 threads no mesmo instante**. Não é dado
corrompido dentro de um nó; é o vetor de nós do grafo apontando para memória
desmapeada. As threads cooperam no mesmo `node_n`, então todas leem o mesmo slot
e caem juntas.

### 1.3 A mesma assinatura em outro modelo, outro binário

`llama-cli` (build local do llama.cpp, `libggml-cpu.so.0`), duas vezes:

```
14/11 20:57  qwen3-9b-especial.gguf   #0 ggml_cpu_extra_compute_forward+0x30
14/11 21:03  qwen3-9b-especial.gguf   #0 ggml_cpu_extra_compute_forward+0x30
```

Instrução `5faa0: mov 0x48(%rax),%rdi` = leitura de `extra->context` no registro
`ggml_backend_cpu_get_extra_buffer_types()` — de novo **um ponteiro lido de um
vetor compartilhado**, de novo endereço igual em todas as threads
(`0x7fa6a1aa0803` nas 4), de novo `SEGV_MAPERR`.

### 1.4 O que foi descartado por medição

| hipótese | teste | resultado |
|---|---|---|
| GGUF corrompido | parse dos 5 arquivos: 399 + 441 + 4 + 47 + 121 = 1012 tensores, todas as dims batem com os `config/*.json` | **descartado** |
| RAM defeituosa | `tools/memgate.c`, 1500 MB × 3 passadas, escrita/verificação em ordens opostas | **0 divergências**, 4,58 GB/s |
| defeito determinístico de código+caminho de arquivo | mesma linha de comando do crash (`llama-cli -m qwen3-9b-especial.gguf -p "A capital do Brasil é" -n 8 --temp 0 --no-jinja`) sob gdb | **rodou até o fim** (`exited normally`, 0,6 t/s de prompt, 3,8 t/s de geração) |
| AVX/repack do build | o dump mostra `extra_buffer_types` sendo percorrido e nenhuma das duas falhas é em código de kernel de quantização | **descartado** |

### 1.5 A causa

**O crash é uma falha de tempo de vida de memória do ggml que só aparece quando
o conjunto de trabalho não cabe na RAM — não é bug do modelo, do GGUF nem dos
pesos.**

O que sustenta isso, em números medidos nesta máquina:

- 32 GB de RAM; no instante do crash havia **13,3 GB já despejados em zram** e
  **9,4 GB de dados comprimidos residentes dentro do próprio zram**
  (`/sys/block/zram0/mm_stat`: `orig_data 13571575808`, `mem_used 9457942528`);
  `MemAvailable` entre 6,2 e 7,3 GB conforme a hora.
- O orçamento da etapa no audiocpp: **5325,7 MB (LM) + 681,0 MB (depth) = 6007 MB**
  — praticamente todo o disponível.
- `mem_saver: true` (default do vendor) faz o servidor **carregar e liberar
  estágio por estágio**. É a arquitetura que combina com o sintoma: arenas de
  grafo e buffers de um estágio sendo desfeitos enquanto threads de 6 vias
  ainda percorrem o vetor de nós.
- Na mesma janela de pressão, no mesmo minuto, outro processo independente caiu:
  `22:04:05 motor[1955537]: segfault at 1` e `22:04:49 audiocpp_server`.
- O histórico da máquina (272 coredumps em 10 dias: 176 SIGABRT, 66 SIGBUS,
  16 SIGSEGV, 13 SIGTRAP, em zcode, chrome, freebuff, llama-cli e audiocpp) é o
  de um desktop cronicamente no limite, não o de um binário com um bug fixo.

O que **não** consigo provar sem repetir a pressão de memória (e não vou forçar
isso nesta máquina compartilhada): se o desmapeamento vem do buffer de pesos
liberado entre estágios ou da arena de metadados do grafo. As duas leituras
apontam para a mesma família — estrutura de computação lida depois de liberada —
e a decisão de engenharia é a mesma nos dois casos.

### 1.6 Consequência para o motor

Não herdamos esse desenho. Regras que passam a valer para o MiniMax:

1. **Sem `mem_saver`.** Um estágio por vez, carregado, usado, descarregado —
   com peso contábil explícito, nunca reciclando arena entre estágios.
2. **`gov_admit` decide antes de carregar**, contra `gov_mem_available_mb()`:
   pesos contados **1:1** e margem de 1,4× só sobre a parte variável (grafo,
   ativações, KV). O motivo está na seção 5.2 — 1,4× sobre pesos imutáveis nunca
   admitiria o AR. Nada de "tenta e vê".
3. **Nunca swap** (regra da casa): o AR de 6006,7 MB **não** é servido por
   `Store` (cache de disco com teto) — a seção 5 fecha o assunto — e sim como
   alocação residente única, em memória anônima, fora do page cache reciclável.
4. Nenhuma thread de compute sobrevive à estrutura que ela lê: o grafo é
   construído, computado e liberado na mesma função.

---

## 2. O que o modelo é (medido, não suposto)

### Manifesto — os 1012 tensores fecham

| arquivo | tensores | bytes | tipos | residente (log do vendor) |
|---|---|---|---|---|
| `language_model_q4_0.gguf` | 399 | 6,007 GB | 253 Q4_0, 145 BF16, 1 F16 | 5325,7 MB |
| `transformer_q4_0.gguf` | 441 | 1,396 GB | 218 Q4_0, 219 F32, 4 F16 | 1331,7 MB |
| `rvq_depth_decoder_q8_0.gguf` | 47 | 0,714 GB | 36 Q8_0, 9 BF16, 2 F16 | 681,0 MB |
| `vocoder.gguf` | 121 | 0,217 GB | 121 F32 | 206,6 MB |
| `condition_encoder.gguf` | 4 | 0,101 GB | 4 F32 | 96,0 MB |

Contas que fecham, tensor por tensor:

- **LM**: 1 `lm_head` + 1 `embed_tokens` + 36 × 11 + 1 `norm` = **399** ✓
  (Qwen3: q/k/v/o, q_norm, k_norm, 2 layernorms, gate/up/down).
- **Transformer**: 1 `preprocess_conv` + 1 `proj_in` + 1 `proj_out` +
  1 `postprocess_conv` + 1 `time_proj` + 4 `time_embed` + 36 × 12 = **441** ✓
- **Depth decoder**: 1 `audio_embeddings` + 7 `audio_heads` + 4 × 9 +
  `norm` + `pos_embedding` + `projection` = **47** ✓
- **Vocoder**: 4 × 28 blocos + `conv_in` 3 + `conv_out` 3 + `dec_in_proj` 2 +
  `snake_out` 1 = **121** ✓
- **Condition encoder**: `proj.weight` [3,4096,2048] + `proj.bias` [2048] +
  `layer_scale` [1] + `layer_weight_logits` [8] = **4** ✓

### Arquitetura por componente

**LM** (`config/language_model.json`): Qwen3 causal, 36 camadas, hidden 4096,
ffn 12288, 32 cabeças × 128, **8 KV heads (GQA 4:1)**, RoPE theta 1e6, RMS eps
1e-6, vocab 200000, `tie_word_embeddings: false`, tudo full-attention,
max_pos 10240. Sem sliding window.

**Depth decoder** (`config/rvq_depth_decoder.json`): hidden 4096, ffn 6144,
4 camadas, 16 cabeças, `num_codebooks 8` (= 1 semântico do LM + 7 residuais
aqui), audio_vocab 1024, max_pos 16. Autoregressivo em **7 passos** por quadro,
com atenção causal sobre a sequência `[proj(hidden), proj(embed c0), proj(código 1), …]`
— a seção 3.3 tem a entrada exata.

**Condition encoder**: `input_hop_length 960 @ 24000 Hz` = **25 Hz** (o ritmo dos
quadros do AR) → `output_hop_length 512 @ 44100 Hz` = **86,13 Hz** (o ritmo do
flow). Reamostra 3,445×. Entrada **8 × 4096 por quadro** (hidden final do LM +
7 hidden do depth), `layer_weight_logits [8]` faz softmax sobre as 8 fatias,
`layer_scale [1]` escala, e `proj` é **Conv1d 4096→2048 com kernel 3** — o `3` de
`proj.weight [3,4096,2048]` é largura de kernel, não número de fontes. Detalhe
completo na seção 3.4.

**Transformer (flow)** (`config/transformer.json`): 36 camadas, hidden 2048
(32 × 64), ff 8192, `condition_dim 2048`, `in_channels 128`, Fourier 256,
`rotary_dim 32`. Flow matching Euler, 30 passos por chunk (default), CFG 1,7,
`ar_guidance 1.5`, `top_k 50`. Preamble: `preprocess_conv` 1×1 [1,2304,2304] e
`proj_in` [2304,2048] — os 2304 canais de entrada são o latente de 128 mais as
condições.

**Vocoder** (`config/vocoder.json`): latente 128 → `dec_in_proj` 1×1 para 1024 →
`conv_in` k7 para 1536 → 4 blocos de upsample **[8, 8, 4, 2] = 512×** → 44100 Hz
(86,13 × 512 = 44100 exato). 121 tensores, todos F32, `weight_g`/`weight_v`
(weight norm), `snake_out` no fim.

**Ritmo do pipeline**: 25 quadros AR/s; 86,13 quadros de flow/s; 44100 Hz de
áudio. Um pedido de 20 s = 500 quadros AR = 1723 quadros de flow.

---

## 3. A interface LM → códigos (fechada por medição)

O LM tem **200 000** de vocab de texto; o RVQ quer **8 codebooks**. Como os dois
se ligam não estava escrito em lugar nenhum do projeto — foi fechado com a
implementação de referência que existe **neste** repositório
(`ComfyUI/comfy/ldm/minimax_music/ar.py`, `prompt.py`, `dit.py`,
`ComfyUI/comfy/text_encoders/minimax_music.py`) e conferido com três medições
nos GGUFs reais.

### 3.1 O codebook 0 não é 1024 — é 16384, e mora dentro do vocab do LM

Os códigos semânticos são amostrados **do próprio `lm_head`**, numa faixa
reservada do vocab que começa exatamente onde o tokenizer termina.

| constante | valor | origem |
|---|---|---|
| `AUDIO_CODE_OFFSET` | **151675** | `prompt.py` |
| tamanho do tokenizer | **151675** = 151 643 BPE + 32 added | `tokenizer/tokenizer.json` |
| `C0_VOCAB_SIZE` | **16384** | `ar.py` |
| faixa de ids válidos | **[151675, 168059)** | offset + size |
| `<\|audio_end\|>` | 151670 (encerra a música) | `SPECIAL_TOKEN_IDS` |
| `audio_vocab_size` | 1024 | `config/rvq_depth_decoder.json` |
| `num_codebooks` | 8 | idem |
| `embedding_scale` | `8^-0.5 = 0,353553` | `ar.py` |

Ou seja: **codebook 0 = 16384-way, vindo do LM; codebooks 1..7 = 1024-way, vindos
do depth decoder.** Os "8 codebooks" do config contam o semântico; por isso o
GGUF do depth tem `num_codebooks - 1 = 7` `audio_heads`:

```python
self.audio_heads = nn.ModuleList([... for _ in range(num_codebooks - 1)])   # ar.py
self.audio_extra_embedding = Embedding(audio_vocab_size * (num_codebooks - 1), 4096)
```

`1024 × 7 = 7168` = as linhas de `audio_embeddings.weight [4096, 7168]` do GGUF.
A conta fecha no tensor, não no comentário.

Amostragem de `c0` (`_sample_c0`): máscara que libera **só** [151675, 168059) e
o `151670`; o resto do vocab (inclusive os 31 941 ids acima de 168059) recebe
`-inf`. O top-k usa o threshold dos logits **condicionados**, mas amostra sobre
os guiados (`uncond + (cond − uncond) × 1,5`). `audio_end` amostrado encerra o
pedido.

**Medição de confirmação** (rms das linhas do `embed_tokens`, F16, dados a partir
do offset +55 872 da seção de dados):

| faixa de ids | linhas | rms médio | leitura |
|---|---|---|---|
| 0..151675 (texto + especiais) | 151 675 | 0,0159 | treinado |
| **151675..168059 (áudio)** | 16 384 | **0,0290** | treinado, distribuição própria |
| 168059..200000 | 31 941 | 0,0171 | **nível de inicialização: padding morto** |

O degrau é limpo: linha 168058 = 0,0270, linha 168059 = 0,0174, e daí até o fim
nunca sai de 0,0168–0,0176. O vocab de 200 000 é padding de alinhamento; só os
primeiros 168 059 ids existem.

### 3.2 Um passo de LM por quadro de áudio (25 Hz), não por token de texto

Por quadro, o LM recebe **um único embedding** que é a soma dos 8 codebooks
(`_embed_audio_frame`):

```
c0_embed = embed_tokens[c0 + 151675]                      # 4096, linha 151675+c0
extra_k  = audio_extra_embed[código_k + (k-1)·1024]       # k = 1..7
e_frame  = (c0_embed + Σ extra_k) × 8^-0.5                 # 4096
```

O `embedding_scale` existe porque a soma de 8 vetores tem norma √8 maior. É o
esmo desenho do MusicGen/YuE: um token de áudio por passo, decomposto em 8
codebooks, com o primeiro previsto pelo LM e os outros sete pelo depth.

Prompt (`build_prompt`), ordem exata, sem BOS:
`<|im_start|><|caption_start|>` caption limpa `<|caption_end|>`
`<|lyrics_start|>` letras normalizadas (tags `[verse]` em minúsculas, prefixo
`[start]\n`) `<|lyrics_end|><|im_end|><|audio_start|>`.
CFG do AR: batch 2, o não-condicionado é o mesmo prompt com `[1:-2]` trocado por
`<|audio_cfg|>` (151654). `MAX_PROMPT_TOKENS 5000`, `MAX_AUDIO_FRAMES 9000` (360 s),
`top_k 50`, `cfg 1,5`.

### 3.3 Como o hidden chega ao depth decoder

O depth **não** recebe tokens: recebe o hidden do LM projetado. Sequência
(`_depth_codes`), toda causal (`mask = triu(1)`), 4 camadas de 4096:

```
pos 0 : projection(hidden_t)              # 4096 -> 4096
pos 1 : projection(embed_tokens[c0])      # o c0 já amostrado
pos 2+: projection(audio_extra_embed[código_k + (k-1)·1024])   # k = 1..6
saída  : norm(...) -> audio_heads[k-1] -> 1024 logits
```

7 passos autoregressivos (`k = 1..7`). Em cada passo, `out[:1]` — a metade
**condicionada** do batch de CFG — é guardada crua. `pos_embedding [4096,16]`
sobra espaço (16 slots para 8 posições). Escala aqui é **1,0**: o `8^-0.5` vale
só para a realimentação no LM.

### 3.4 O que o condition encoder recebe: 8 × 4096 por quadro

O vetor de contexto por quadro é a concatenação do hidden final do LM com os 7
hidden do depth:

```
contexto_t = [ hidden_final_do_LM (4096) | depth_hidden_1..7 (7 × 4096) ]  = 32768
```

`32768 = 8 × 4096` é o que significam `num_condition_layers: 8` e
`condition_hidden_dim: 4096`, e é também o que o nó do ComfyUI devolve como
condicionamento (`shape[1] / 25` = segundos).

**Correção de leitura do `condition_encoder.gguf`:** ele não é um estágio
independente do LM, são as três peças do DiT (`dit.py`, `MiniMaxMusic3DiT`):

| tensor no GGUF | forma | é na verdade |
|---|---|---|
| `proj.weight` | [3, 4096, 2048] | `latent_conditioners` = **Conv1d 4096→2048, kernel 3**, ou seja torch (2048, 4096, **3**) |
| `proj.bias` | [2048] | bias dessa conv |
| `layer_weight_logits` | [8] | `cond_layer_logits`, softmax sobre as 8 fatias |
| `layer_scale` | [1] | `cond_layer_scale`, escalar |

O `3` **não** são "3 fontes de 4096" — é a largura do kernel temporal. O caminho
real (`aligned_condition`): reshape para (b, 8, 4096, quadros) → softmax dos 8
pesos → soma ponderada → 4096 → conv k=3 → 2048 → `interpolate(nearest)` para
`latent_length = quadros × 44100/24000 × 960/512 = quadros × 3,4453125`
(25 Hz → 86,13 Hz). O DiT processa em janelas de 200 quadros com salto de 100;
sofrendo sobreposição, a saída é dividida pela contagem (`output / count`).

### 3.5 Consequências para o motor

1. **Nada de `audio_head` no LM.** O código semântico sai do `lm_head` já
existente com uma máscara de 200 000 posições — nenhum tensor novo. O único
trabalho extra é `argmax/top-k` restrito a 16 385 ids (16 384 + `audio_end`),
mais `−151675` para virar código.
2. **`embed_tokens` é F16 e é lido por linha** (gather), não multiplicado: 200 000
× 4096 F16 = 1,6 GB no arquivo, mas só 2 linhas por passo. Isso pede um caminho
de "ler N linhas F16" no `qkern`, não um matvec.
3. **`audio_embeddings` do depth é F16 e também gather** (7 linhas por passo).
4. **O LM e o depth não podem viver em estágios separados com recarga**, porque
a realimentação alterna LM→depth→LM a cada quadro. O desenho do vendor
(`mem_saver`) faz exatamente isso e é onde o crash apareceu. Para o motor:
LM e depth residentes juntos = 5325,7 + 681,0 = **6006,7 MB** — a decisão
pendente da seção 5 passa a ser sobre **esta** soma, não sobre os 5325,7 do LM
sozinho.
5. O `condition_encoder.gguf` (96 MB) pertence ao estágio do DiT, não ao do LM:
na ordem de execução ele é carregado junto da Parte 3, mas continua validável
sozinho com contexto sintético 8 × 4096.

---

## 4. Plano das 5 partes

Ordem por **risco crescente e densidade de validação**, não pela ordem do
pipeline. Cada parte é validada sozinha, com entrada sintética de forma correta e
seed fixa — a lição do ACE-Step: enquanto o estágio não fecha isolado, o erro do
seguinte não é diagnosticável.

Pegada residente acumulada: **0,096 → 0,207 → 1,33 → 0,68 → 5,33 GB**. Quatro
das cinco partes fecham abaixo de 1,4 GB; só a última encosta na linha de RAM.

### Parte 0 — o kernel que faltava — **fechado**

`qkern.c` cobria F32, F16, **BF16** (tipo 30), Q8_0, Q4_K e Q6_K. Faltava
**Q4_0** (tipo 2), que são **471 dos 1012 tensores** — todas as projeções
do LM e do transformer de flow, além do `lm_head`.

Armadilha que existia no código e foi corrigida junto: `type_name()` lista
`case 2: "Q4_0"`, mas `deq_row()` cai no `default` e **preenche com zeros em
silêncio**, e `ac_row_bytes()` devolvia **0** para o tipo 2. Hoje `matvec()`
protege (devolve -1 quando `ac_row_bytes == 0`), mas qualquer caminho que
desquantize direto — embedding, pesos de conv, inspeção — leria zeros sem erro
nenhum. É o tipo de defeito que custou um dia no ACE.

Entregue: `deq_q4_0` (blocos de 32 valores em 18 bytes: 1 f16 de escala + 16
bytes de nibbles, nibble baixo na primeira metade), caso 2 em `deq_row`,
`ac_row_bytes` e `embed_row_f32` (bytes por linha saem agora de uma função só,
`row_bytes` foi absorvido), e `q4_0_rows` fundido, com a **mesma ordem de
parcelas e o mesmo arredondamento** da referência (é o que permite exigir
bit-identidade). O divisor de threads também é um só, `parallel_rows`, usado
por todos os kernels.

O `deq_row` default deixou de zerar em silêncio: grita uma vez por tipo em
stderr (`qkern: deq_row: tipo N ... sem caminho`) e preenche a linha com **NaN**,
que contamina a saída de forma visível em vez de virar peso zero.

Medição (`./motor bench`, tensor real `model.layers.0.self_attn.q_proj.weight`,
4096×4096; três execuções, 16 threads — tempos variam com a carga da máquina):

```
Q4_0  maxdiff = 0  sumdiff = 0   7,2-9,8 ms fundido vs 44,4-44,8 ms ingênuo  (4,2-6,2×)
Q4_K  maxdiff = 0  sumdiff = 0   1,8-2,8 ms fundido vs  5,2-6,0 ms ingênuo  (2,1-3,3×)
[PASS] tipo sem kernel: matvec(Q4_1) = -1, deq_row(Q4_1) = NaN
```

`maxdiff = 0` contra a desquantização ingênua e `soma_da_linha == matvec(x=1)`
**exato** nas 4096 linhas. Conferência **independente** (decodificador Python
próprio, lendo o arquivo direto): `y0 = 1,031633939` contra `1,031633850` do
motor (dif 8,9e-8, rel 8,6e-8); com as metades de nibble trocadas daria
`1,010635531`, então o teste **discrimina a ordem** — que é exatamente o erro
que o `maxdiff` sozinho não pegaria, já que `deq_row` e o caminho fundido
compartilham a leitura.

### Parte 0b — CFG em 2 vetores e prefill em bloco de tokens

Dois kernels que o restante do pipeline usa, também na Parte 0:

- **`matvec_n` (CFG 1,5 no AR e 1,7 no flow):** `nvec` vetores sobre o mesmo
  peso, entrelaçados por coluna (`x[c*nvec+v]`, `y[r*nvec+v]`). Especializado
  em 2 ramos com **dois acumuladores em registrador** — a versão genérica com
  `acc[nvec]` indexado por variável derrama para a pilha e mediu **0,70×**, ou
  seja *mais lenta* que dois `matvec`.
- **`matvec_tokens` (prefill):** desquantiza cada linha **uma vez** e a aplica a
  todos os tokens do bloco; o peso é lido 1 vez em vez de `ntok`.

Medição no próprio bench, antes (N chamadas de `matvec`) e depois. Duas
execuções, porque o tempo oscila com a carga da máquina:

| tensor | antes | depois | ganho |
|---|---|---|---|
| Q4_0 `q_proj` 9,4 MB — CFG 2 vetores | 15,4–16,0 ms | 9,9–10,2 ms | **1,51–1,61×** |
| Q4_0 `gate_proj` 28 MB — CFG 2 vetores | 34,0–36,2 ms | 28,8–33,5 ms | 1,08–1,18× |
| Q4_K `attn_q` 2 MB — CFG 2 vetores | 3,3–3,4 ms | 3,2–3,6 ms | **0,95–1,02× (empate)** |

Prefill por tamanho de bloco (16/64/128 tokens; o prompt do LM passa de
centenas, então o bloco pequeno sozinho não respondia a pergunta). Três
execuções, ganho medido em cada ponto:

| tensor | 16 tokens | 64 tokens | 128 tokens |
|---|---|---|---|
| Q4_0 `q_proj` 4096×4096 (9,4 MB) | 1,29–2,10× | 1,66–2,46× | 1,65–2,61× |
| Q4_0 `gate_proj` 12288×4096 (28 MB) | 1,29–1,82× | 1,51–1,65× | 1,45–1,81× |
| Q4_K `attn_q` 2048×1024 (2 MB) | 1,96–2,35× | 2,10–3,11× | 2,06–5,23× |

`maxdiff = 0` nos três tensores, nos dois kernels e nos **três tamanhos de
bloco**: `matvec_n` é **bit-idêntico** a `nvec` chamadas de `matvec` e
`matvec_tokens` a `ntok` chamadas. Esse é o resultado duro; os tempos abaixo
não são, pela razão da última linha.

**O que os blocos maiores mostraram:** o ganho **não cresce com o bloco**. Ele
sobe de 16 para 64 e aí fica no patamar — no `q_proj`, 1,7 → 2,1 → 2,3× (média
das três rodadas); no Q4_K, 2,1 → 2,5 → 2,6×. A conta engana porque supõe que o
peso é o gargalo em todos os tamanhos: `matvec_tokens` paga a desquantização da
linha **uma vez por bloco**, então o custo por token cai para só o produto
interno e o ganho tende ao teto `(deq + dot) / dot` — uma constante, não uma
função de `ntok`. Daí o Q4_K, com desquantização cara em relação ao dot, chegar
a 5×, e o Q4_0 do `gate_proj` a 1,5×: lá o `dot` já domina.

Rodando três vezes apareceu um efeito que só o bloco grande expõe: o
`gate_proj` (28 MB de peso, que não cabe em cache) **recua** em 128 tokens
(1,82× → 1,62× → 1,53× na mesma execução). Com 128 tokens o bloco de entrada e
as duas saídas somam ~14 MB, e o working set passa de 42 MB: aí o custo já não
é ler o peso, é o produto interno sobre linhas que deixaram de caber. Ou seja,
bloco grande demais troca leitura de peso por pressão de cache — o ganho do
prefill satura e, no peso que não cabe, reverte. A variação entre execuções
(~40%, e o mesmo ponto do Q4_K de 2,06× a 5,23×) é barulho da máquina: o kernel
não muda com `ntok`.

**O que a medição corrigiu:** o kernel escalar é limitado por **compute**
(~5 GFLOP/s), não por banda de peso — por isso o CFG em 2 vetores rende
1,1–1,6× no Q4_0 e **empata no Q4_K**, em vez dos ~2× que a conta de banda
sugere. O peso só vira gargalo quando o matvec for rápido o bastante para
consumir a RAM; é aí que SIMD deixa de ser opcional. O prefill ganha pelo motivo
certo (a desquantização da linha é amortizada pelos tokens do bloco) e é o que
compra de fato: **1,4–2,5×** em 16 tokens.

Consequência prática: `matvec_tokens` entra no prefill de qualquer tipo;
`matvec_n` vale para o Q4_0 do LM e do flow, e no Q4_K é indiferente.

**Revisão dos laços (mesma entrega):** os três laços do Q4_0 — 1 vetor, 2
vetores e o `nvec` genérico — viraram **um kernel só**, `q4_0_rows`, com o número
de vetores escolhido **antes** do laço de linhas. O ramo `nvec = 2` continua
especializado porque o laço único com `acc[v]` indexado por variável derrama para
a pilha: medido ~2× mais lento (15,0 ms contra 7,6 ms no `q_proj` 4096×4096) e o
CFG caindo de 1,58× para 1,35×. O caminho `nvec` 3..8 do Q4_0 foi **removido**:
nunca era exercitado (CFG é sempre 2) e qualquer outro valor cai no caminho que
desquantiza a linha — correto, só mais lento. `nvec_range` e `gemm_range` viraram
`deq_rows_nvec` e `deq_rows_tokens` sobre um `DeqCtx` só, e o bloco de threads
duplicado dentro do `matvec` genérico passou a usar `parallel_rows` com o mesmo
limiar (`rows*cols < 262144`, agora `min_rows = ceil(262144/cols)`).
Depois da troca: `maxdiff = 0`, `sumdiff = 0`, `maxdiff` do CFG e do prefill
também 0 e `y0` idêntico ao de antes (1,03163385 no `q_proj`).

Com isso, as partes 1 a 5 passam a ser mensuráveis.

### Parte 1 — condition encoder (101 MB, 96 MB residente) — **fechada (18/11)**

**Por que primeiro**: 4 tensores, F32 puro, sem atenção, sem RNG. É o menor
risco de código do modelo inteiro e a semântica agora está fechada (seção 3.4).
Entrada: **8 × 4096 por quadro de 25 Hz** — `[hidden final do LM | 7 hidden do
depth]` — sintética primeiro (norma unitária, one-hot por fatia).
Saída: 2048 por quadro de flow, reamostrado 3,4453125× por `interpolate(nearest)`.

Entregue em **`src/minimax.c`** (comando `./motor minicond`), com oráculo em
**`tools/cond_ref.py`**. Lê os 4 tensores F32 do `condition_encoder.gguf` por
`mmap` (sem cópia), faz `softmax(layer_weight_logits)`, aplica `layer_scale`
**antes** da conv, a Conv1d 4096→2048 k=3 padding=1 (lendo os 3 taps contíguos,
que é como `[k][ic][oc]` mora no GGUF) e o `nearest` com
`src = floor(i·in/out)` em inteiro.

Validação — 11 verificações, todas passando:

| verificação | medida |
|---|---|
| (a) ordem dos taps | impulso em `mix[10][7]`: t=9 → tap 2, t=10 → tap 1, t=11 → tap 0, `maxdiff = 0` |
| (a) padding nas bordas | impulso no quadro 0: erros 0 / 0 / 0 em t=0/t=1/t=2 |
| (a) contra a definição | 5 quadros × 2048 canais somados em outra ordem: `maxdiff = 1,44e-05` |
| (b) bias | mix nulo → saída **igual** a `proj.bias`, bit a bit |
| (b) softmax e escala | soma 1,000000021; `layer_scale = 0,068515`; `mix(3s) == 3·mix(s)` exato |
| (c) determinismo | mesma entrada → `memcmp == 0` em 221 × 2048 floats |
| (c) contraste | dois contextos → `cos = 0,0179`, rms 0,2337 / 0,2314, ambos finitos |
| (d) reamostragem | 500 → 1723 (ceil) e 1722 (int); 200 → 690/689; 25 → 87/86; 9000 → 31008/31007; mapeamento exato em todos |
| (2) oráculo torch fp32 | `maxdiff = 9,18e-06`, `rms(dif) = 5,1e-07`, `cos = 1,000000` |
| (2) oráculo torch fp64 | `maxdiff = 3,7e-06`, `rms(dif) = 2,63e-07`, `cos = 1,000000` |

Custo para 500 quadros (20 s de música, 8 threads): mix **10 ms** + conv
**1963 ms** + nearest **2 ms** = **1975 ms**; RSS 186 MB (o peso de 96 MB fica
em `mmap` e não entra no RSS).

O que a medição decidiu:

- **A fatia do LM domina: 90,61% do peso** (`w[0] = 0,906125`; as 7 do depth
  ficam entre 0,0126 e 0,0142). Na prática esta parte é uma projeção do hidden
  do LM com um corretivo pequeno das 7 fatias do depth — não são 8 fontes
  equivalentes.
- **1722 ≠ 1723.** `latent_length()` do `dit.py` é
  `int(frames · 44100/24000 · 960/512)`, que **trunca**: 500 quadros dão
  **1722**. 1723 é `ceil`, o número que este plano e a Parte 2 usam
  (`1723 × 512 = 882 176` amostras). O comando adota `ceil` por padrão e
  `--latent-len` fixa qualquer tamanho; o teste imprime os dois. Não muda o
  desenho, porque o DiT da referência faz `pad/crop` da condição até o tamanho
  de `x` — mas ficava fácil de redescobrir isso como se fosse bug.
- **fp32 contra fp64**: a diferença cai de 9,18e-06 para 3,7e-06, então o
  resíduo é ordem de soma em fp32, não erro sistemático — o mesmo tipo de prova
  que o `maxdiff = 0` deu no Q4_0.

Limites honestos: o contexto é **sintético** (cada fatia normalizada a RMS 1 —
a forma da seção 3.4, não a distribuição real do LM/depth), então o RMS real da
condição só será conhecido quando a Parte 5 rodar; a conv é CPU (~2 s por 20 s
de música, 1,0× o tempo real) e ainda não há caminho GPU; e nada foi ouvido,
porque esta parte não gera áudio.

Próximo por valor: **Parte 2 (vocoder)** para o primeiro som, ou **Parte 4
(depth)** para alimentar esta entrada com as 7 fatias reais.

### Parte 2 — vocoder (217 MB, 206,6 MB residente)

**Por que segundo**: puramente feed-forward, determinístico, sem atenção, sem
RNG, sem autoregressão. Se erra, erra visivelmente.
Entregas: conv1d k7, conv_transpose1d com stride [8,8,4,2], 3 res units por bloco,
SnakeBeta em log-escala (armadilha já documentada no ACE: `alpha`/`beta` são
`log_alpha`/`log_beta`), weight norm `weight_g`/`weight_v` → `weight` (caminho de
carga separado, como no `proj_in` do ACE).
Validação: (a) latente de zeros e latente PRNG fixo → 44100 Hz, amostras finitas,
pico < 1; (b) taxa exata: 1723 quadros de flow → 882 176 amostras; (c) forma de
onda de um tom sintético no latente sobrevive ao upsample (checa ordem dos
strides); (d) `tools/audio_check.py` para flatness/centroide/modulação.
Limite honesto: **não existe wav de referência do MiniMax nesta máquina** (a
sessão de 18:03 gravou em socket que falhou). A validação é estrutural e
espectral, não auditiva contra o vendor.

### Parte 3 — transformer de flow (1,396 GB, 1331,7 MB residente)

**Por que terceiro**: grande, mas determinístico dado seed e sem autoregressão —
o erro não se acumula entre passos de forma imprevisível.
Entregas: 36 blocos (self-attn 32×64 com RoPE `rotary_dim 32`, cross-attn na
condição 2048, ff 8192), `preprocess_conv` 1×1 2304→2304, `proj_in` 2304→2048,
`proj_out` 2048→128, `postprocess_conv` 1×1 128→128, `time_proj` [1,128] +
`time_embed` 256→2048→2048, Euler com 30 passos e CFG 1,7.
Validação: (a) `x0` finito e estável nos 30 passos; (b) mesma seed → mesmo
latente bit a bit; (c) K/V da condição calculados uma vez e reusados (como no
ACE) devem dar o mesmo resultado do recálculo por passo; (d) energia/espectro do
latente por faixa; (e) duas condições diferentes → latentes diferentes.
Risco conhecido: o layout do RNG. O vendor avisa no log
(`using default Torch RNG layout policy ... backend is not CUDA`) — a réplica
exata de números aleatórios do Torch não é o alvo; o alvo é estabilidade e
plausibilidade, com seed nossa.

### Parte 4 — RVQ depth decoder (714 MB, 681 MB residente)

**Por que quarto**: é **o local do crash original** e o estágio mais lento
(332 s de um pedido de 2194 s). Autoregressivo em 7 codebooks por quadro, com
sequência causal — o erro de um símbolo contamina os seguintes.
Entregas: 4 camadas (4096, ff 6144, 16 cabeças), `pos_embedding` [4096,16],
`projection` [4096,4096], `audio_embeddings` F16 [4096,7168] (7 × 1024),
7 `audio_heads` [4096,1024] → codebook 1024. Entrada conforme a seção 3.3:
pos 0 = `projection(hidden do LM)`, pos 1 = `projection(embed[c0])`,
pos 2+ = `projection(audio_extra_embed[código + (k−1)·1024])`, escala 1,0.
Validação: (a) teacher forcing com sequência de códigos conhecida reproduz os
mesmos logits; (b) free-run de um estado de quadro fixo reproduz a mesma
sequência de códigos (determinismo); (c) head k−1 → codebook k, **sem ablação**:
é o que o GGUF diz (`audio_heads.0..6`) e o que a referência faz, então o teste é
verificar que o índice do head nunca anda de 7; (d) 8 posições usadas, 17 deve
recusar, não estourar buffer; (e) CFG 1,5 no batch duplo e o `out[:1]` guardado é
a metade condicionada.
Guardrail herdado do gate: nada de arena compartilhada com o estágio anterior.

### Parte 5 — LM (6,007 GB, 5325,7 MB residente)

**Por que último**: é a única parte que **não cabe com folga** nesta máquina.
Em 17/11 o `MemAvailable` oscilou entre 6,2 e 7,3 GB; o AR inteiro (LM 5325,7 +
depth 681,0) soma 6006,7 MB, e o KV cache acrescenta **672 MB em Q8_0** para
9000 quadros (144 KiB/token; 1265 MB se ficar em F16) — a "margem de ~1 GB"
antes citada é consumida só pelo KV. Foi exatamente essa etapa que apareceu no
crash.
Entregas: Qwen3 36 camadas, GQA 8 KV heads, RoPE theta 1e6, RMS eps 1e-6,
vocab 200000, `lm_head` **não** amarrado ao embedding (tie=false), cache KV,
tokenizer de `tokenizer/tokenizer.json`.
Além do Qwen3 puro, a interface da seção 3: máscara de amostragem restrita a
[151675, 168059) + `audio_end` 151670, código = id − 151675, gather de 1 linha
F16 do `embed_tokens` por passo e realimentação `(c0 + Σ 7 extras) × 8^-0.5`.
Validação: (a) tokens a temp 0 determinísticos para um prompt fixo; (b) as
primeiras linhas: o hidden **final** do LM (1 × 4096 por quadro) comparado quadro a quadro
contra um dump de referência;
(c) `gov_admit` recusa quando pesos + 1,4×(KV+grafo) não cabem, com motivo
escrito (regra da seção 5.2: 1,4× só sobre a parte variável);
(d) carga por `gov_admit` + **alocação residente única** de 6006,7 MB em memória
anônima, com KV Q8_0, sem `Store`, sem swap, e recusa com motivo escrito quando
não couber — medindo o tempo por quadro como no `--threads 6` do vendor (152 s
de `lm_decode` para um pedido); (e) a máscara: nenhum id fora de [151675,168059)
nem `audio_end` pode ser amostrado, e o padding de 31 941 linhas nunca é lido.
Risco: RAM. Decisão fechada na seção 5.

---

## 5. Decisão: o AR é residente — na CPU ou na GPU

**`Store` com teto não é uma opção mais lenta para esta etapa: é impossível.**
O AR não é passagem única, são **9000 passagens sobre o mesmo peso**, e o que não
estiver residente é relido a cada quadro. Com teto abaixo da pegada não existe
"mais lento" — existe dezenas de TB de leitura por música.

Sobram duas saídas, e são de arquitetura, não de ajuste: **residente na CPU**
(RAM, sob `gov_admit`) ou **residente na GPU** (VRAM). A Parte 5 vai pela CPU; a
GPU fica registrada como a alternativa que muda o patamar de tempo, não como
plano B de memória.

A etapa é LM + depth alternando **por quadro** (LM → c0 → 7 códigos → embedding
de volta no LM), como a seção 3.5 fixou. Os dois conjuntos de peso precisam estar
residentes ao mesmo tempo, o tempo todo.

### 5.1 A conta que mata o `Store`

- **Só o LM:** 9000 quadros × 5,3 GB ≈ **47,7 TB por música**. O depth soma 681 MB
  em cada um dos 7 passos → **9,9 GB por quadro**, ~**87 TB** no total de 360 s.
- **Não é "I/O lento", é outra ordem de grandeza.** A 1,5 GB/s de NVMe, 47,7 TB
  dão **~8,8 h** só de leitura do LM; com o depth, ~16 h. E o balde de disco do
  motor é 512 MB/s por padrão.
- **Page cache não salva — e é justamente o problema.** Para a leitura ser
  rápida, o que foi despejado teria de continuar em page cache: a **mesma**
  memória escassa, e **fora** do `gov_admit`. O orçamento passa a mentir sobre o
  que ocupa a máquina, e o estado escondido é o do crash de 13/11 — 13,3 GB já em
  zram, 9,4 GB comprimidos residentes.
- **O despejo é o desenho do crash.** Buffer de estágio liberado enquanto threads
  ainda o percorrem é a família de falha da seção 1.5; peso que nunca é despejado
  é o que separa este desenho do `mem_saver` do vendor.

`Store` continua sendo o caminho certo para estágio de **passagem única** e maior
que a RAM (o uso atual, no ACE-Step). Um laço autoregressivo de 9000 passos não é
esse caso: com teto igual à pegada o `Store` deixa de ser Store e vira residência;
abaixo dela, é a conta acima.

### 5.2 O orçamento, com o KV cache contado

Pesos **1:1**, parte variável (KV + grafo) com margem **1,4×**. O KV cache é de
144 KiB/token (36 camadas × 8 KV heads × 128 × K,V) e **não estava contado**:

| parcela | fp16 | Q8_0 |
|---|---|---|
| LM `language_model_q4_0.gguf` | 5325,7 | 5325,7 |
| depth `rvq_depth_decoder_q8_0.gguf` | 681,0 | 681,0 |
| KV cache, 9000 quadros | 1265,6 | 672,4 |
| grafo + ativações (hidden 4096, ff 12288) | ~120 | ~120 |
| **total residente** | **7392** | **6799** |
| **piso para admitir** (1,4× no variável) | **7946** | **7116** |

Contra `MemAvailable` de 6349–7475 MB nesta máquina: **Q8_0 admite só no topo da
faixa; fp16 não admite nunca**. Por isso o KV em Q8_0 é decisão, não otimização.

A margem de 1,4× existe para absorver **pico desconhecido**. Peso não tem pico:
é alocação fixa, tocada por inteiro, nunca realocada. Aplicar 1,4× sobre os
6006,7 MB daria 8410 MB e recusaria sempre (máximo observado 7475 MB) — uma
regra que nunca admite não protege nada.

### 5.3 Ramo CPU: `gov_admit` puro

- **Alocação anônima, não `mmap` do arquivo:** página de arquivo é reciclável sob
  pressão; anônima com swap desligado não sai. É o que faz o `MemAvailable`
  medido no `gov_admit` continuar verdadeiro 9000 quadros depois.
- **Reserva da pegada inteira** (`gov_reserve`) antes do primeiro byte: nenhum
  outro estágio do motor é admitido durante o AR.
- **Recusa com o número na mão,** sem degradar: `RAM: pedido 7116 MB, disponivel
  6349 MB` e fim. Sem cair para streaming, sem encurtar a música por conta
  própria, sem swap. Com o desktop carregado a resposta é "não" — é a decisão,
  não um defeito.

Uma alavanca já medida baixa o piso para ~6796 MB: descartar as 31 941 linhas
mortas do vocabulário (−320 MB). Ela não muda a decisão, só alarga a faixa em que
o ramo CPU admite.

### 5.4 Ramo GPU: a outra saída, não um ajuste

A 1070 tem 8 GB — cabe o AR inteiro (6,0 GB de pesos + KV). Isso tira os 6,0 GB
das costas da RAM **e** ataca o gargalo real: a etapa é limitada por banda de
peso, e VRAM dá ~8× a banda de RAM. O piso de ~36 min por música que o vendor
mediu (2194 s) é consequência dos 47,7 TB, não do código dele — sair desse
patamar exige mudar de memória, não de kernel.

Critério para virar a chave: se o ramo CPU não admitir com o desktop aberto
depois do repack, ou se a meta for tempo abaixo do vendor. Ainda não implementado;
o kernel, a máscara e a ordem dos estágios são os mesmos — muda só onde os pesos
moram.

---

## 6. Ordem de execução

```
Interface  LM → códigos (§3) ......... fixado: ids 151675..168059, c0 + 7 residuais
Parte 0  kernel Q4_0 (471 tensores) ........... fechado: maxdiff = 0, 4,2-6,2× no Q4_0
Parte 1  condition encoder (96 MB) ............ 8 × 4096 → 2048, validável sozinho
Parte 2  vocoder (207 MB) ..................... primeiro áudio audível
Parte 3  transformer de flow (1,33 GB) ........ determinístico, seed fixa
Parte 4  RVQ depth decoder (681 MB) ........... o local do crash
Parte 5  LM (5,33 GB) ......................... o muro de RAM (LM + depth + KV = 7,1 GB)
```

Depois: wire na aba Música do `web/` (`/v1/music` passa a chamar o motor) e o
wrapper Tauri — os dois itens que faltam da fila do `README.md`.

---

## 7. MiniMax no estúdio (audiocpp :8081) — ligado e com áudio utilizável (18/11)

O `studio.c` ganhou seletor de motor no inspetor ("Motor"), que troca o caminho
de geração: ACE-Step continua em `POST /synth` + polling `/job`; MiniMax vai em
`POST /v1/audio/speech` no audiocpp da 8081, e a resposta **é** o WAV (não há fila).

Forma do pedido (extraída do bundle da UI do próprio vendor e confirmada por
medição):

```json
{"model":"minimax_music3_q4_0","input":"<estilo>","seed":2026,
 "response_format":"wav",
 "options":{"lyrics":"...","duration_sec":6,"num_inference_steps":8,
            "guidance_scale":1.7,"ar_guidance_scale":1.5,"top_k":50}}
```

Duas armadilhas de contrato: `model` é obrigatório (sem ele, 500 `missing
required json key: model`) e `lyrics` só é aceito **dentro de `options`** — no
topo, o servidor responde 500 `MiniMax Music 3 requires lyrics` mesmo com a
chave presente. Com `response_format:"wav"` o corpo é RIFF cru; sem ele vem
JSON com base64 (o cliente do estúdio aceita os dois).

Subida: o estúdio sobe o binário sozinho se a 8081 estiver vazia, com
`LD_LIBRARY_PATH=.../cuda-libs`, porque o binário linka `libcublas` mesmo no
backend CPU.

Nada disso fica cravado no binário: `--mm-bin`, `--mm-cfg`, `--mm-lib`,
`--mm-model` e `--mm-port` (ou `MOTOR_MM_BIN/CFG/LIB/MODEL/PORT`) sobrescrevem
os padrões desta máquina, e a flag vence o ambiente. `./studio --help` imprime
os valores em uso, sem abrir janela.

Medido nesta máquina (CPU, `--threads 6`):

| pedido | tempo | saída |
|---|---|---|
| 0,5 s / 1 passo | 173 s | 84 KB |
| 3 s / 4 passos | 162 s | 528 KB |
| 4 s / 10 passos | 350 s (AR ~102 s + flow/vocoder 250 s) | 705 KB |
| 8 s / 8 passos | 633 s (cliente abortado no meio; o servidor terminou) | — |
| 6 s / 8 passos (3 faixas) | 484–507 s cada (AR 154–158 s + flow/vocoder 320–332 s) | 1 056 812 B cada |
| 20 s / 8 passos | AR 423 s, depois flow **reinicia** (402 s, 418 s, 458 s…) e não fecha | — |

**Correção da conclusão anterior.** Esta seção afirmava que, nesta build, o
caminho CPU do vendor "decodifica ruído". Está errado. O que havia era um
pedido curto: com **6 s e 8 passos** as três faixas saíram com estrutura —
flatness 0,09–0,17, centroide 2,3–5,7 kHz e **0–1% de silêncio**, contra
flatness 0,23–0,27, 67–71% acima de 8 kHz e ~1,1 s de silêncio nos pedidos de
3 s e 4 s. O espectrograma mostra frases, ataques e fades em vez de sopro
uniforme. A hipótese mais provável é que os primeiros segundos do AR/vocoder não
tenham contexto suficiente em 3–4 s; não está provado — o que está medido é que
a duração muda o resultado e que o vocoder não é inerentemente ruidoso.

| faixa (6 s / 8 passos) | flatness | centroide | >8 kHz | silêncio |
|---|---|---|---|---|
| Ave Maria | 0,092 | 2 272 Hz | 8,8% | 0% |
| Sertanejo | 0,170 | 3 565 Hz | 10,5% | 0% |
| Samba | 0,174 | 5 660 Hz | 32,3% | 1% |

O samba é o caso mais fraco (32% acima de 8 kHz e um trecho em 1–2 s em que o
conteúdo some); a sacra é a mais tonal, coerente com o prompt. Mas **não há
texto**: na transcrição com Whisper local (small e medium, pt) o MiniMax devolve
vocalização — *"A pém-maria cheia de sessões"*, *"TGIAIAIAIAIAIAIAIAIAIAI"*,
*"Que isso… Que isso…"* — com similaridade de 0,13–0,22 contra a letra enviada,
enquanto o ACE-Step, com a mesma letra, entrega 0,65 (sertanejo) e 0,91 (samba).

**Custo real**: ~82× o tempo real (18 s de áudio em 1 482 s). O ACE-Step, no
mesmo teste e na mesma máquina, faz 20 s em 18 s (~1×). Para 20 s o MiniMax não
conclui: o stage de flow volta a rodar em vez de avançar para o vocoder, e o
pedido ficou >50 min sem produzir WAV. Isso precisa ser investigado antes de
oferecer durações maiores que ~10 s no estúdio.

O servidor carrega os cinco pesos certos (LM 5325,7 + depth 681,0 + flow 1331,7
+ vocoder 206,6 + condition 96,0 MB) e a condição roda em 63–100 ms.

Artefatos: `amostras/minimax-3s.wav`, `amostras/minimax-4s.wav`,
`amostras/mm-01-ave-maria.wav`, `amostras/mm-02-sertanejo.wav`,
`amostras/mm-03-samba.wav`, `minimax-4s.png` e `comparacao-motores.png`.
