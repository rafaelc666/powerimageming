# ACE-Step XL Turbo no motor C — estado em 16/11/2026

Documento de retomada. Tudo aqui foi **medido**, não suposto. Se algo conflitar com
leitura de código, refaça a medida antes de agir.

## Veredito

**O motor está correto.** O DiT do motor C reproduz o `AceStepTransformer1DModel`
do diffusers com `corr(v) = 0,9681` usando as mesmas entradas (o resto da diferença
é a quantização Q4_K_M contra fp32). A "anomalia" que motivou 12 h de investigação
— `corr(v,x) ≈ 0,48` em t=1 onde se esperava ~1,0 — **não é bug**: a própria
referência mede `corr(v_ref, x1) = 0,4989`, e o xadrez par/ímpar do `x0` também
existe no diffusers (0,745 vs 0,781 de viés por canal). Métrica errada, motor certo.

## Medidas que sustentam o veredito

Oráculo externo (diffusers, CPU fp32, mesmas entradas: nosso `x1`, nossa `cond`,
nosso contexto, t=1):

| | motor C (Q4_K_M) | diffusers (fp32) |
|---|---|---|
| `rms(v)` | 0,9108 | 0,9260 |
| `corr(v, x1)` | +0,4762 | **+0,4989** |
| `corr(v_C, v_ref)` | **+0,9681** (regressão 0,952) | — |
| mediana por canal | +0,974 (55/64 canais > 0,9) | — |
| viés par/ímpar do `x0` | 0,7814 / 61,5% | 0,7449 / 62,2% |

Oráculo interno em dupla precisão por bloco (`AC_ORACLE=<camada>`), L0 e L17,
13 estágios comparados: erro ≤ 1e-4 relativo em todos (adaLN, q/k/v + norms +
RoPE, self-attn com janela, cross-attn, MLP com gate). Verificado também: RoPE
`θ = 1e6` rotate-half (igual ao `_ace_step_rotary_freqs`), janela alternada
par/ímpar (`layer_types` do config), GQA 32/8, timestep senoidal
(`flip_sin_to_cos`, escala 1000, denominador 128), `timestep_r = t` → ramo r
avaliado em 0 (constante), `rope.freq_base = 1e6` no metadado do gguf.

Ablações medidas (2 s, 1 passo, t=1, prompt "heavy death metal drums"):

| ablação | efeito em `corr(v,x)` | conclusão |
|---|---|---|
| `AC_NOR=1` (sem ramo r) | 0,4762 → **0,0152** | ramo r é o canal que acopla ao ruído; presente e necessário |
| `AC_ABL=rope` | → 0,4984 | RoPE não é o problema |
| `AC_ABL=mask` (2 s, Tp=25) | idêntico | janela 128 é inerte com 25 tokens |
| `AC_ABL=mask` (11 s, Tp=137) | 0,4217 → 0,4218 | mesmo com janela ativa, efeito nulo |
| `AC_CTX=nosil` | → 0,4993 | contexto não domina |
| `AC_CTX=nomask` | → 0,4941 | idem |
| `AC_CTX=zero` (128 canais) | → 0,5468 | idem; `corr(v_abl,v_base) = 0,926` |
| `AC_CTX=swap` (silence↔mask) | → 0,5094 | ordem não é o problema |
| `AC_ORDER=xsm` / `xms` | 0,0053 / **−0,2887** | **ordem atual `[silence|mask|x]` está certa** |

Contexto por quadro: `rms(silence) = 0,9896`, `rms(mask) = 1,0000`, `rms(x) = 1,0023`.

Outros fatos medidos: `silence_latent` real tem rms 0,9843 (escala de entrada certa;
não há `scaling_factor` no gguf) e **quase nenhuma alternância par/ímpar** (0,0154),
ou seja o xadrez do nosso `x0` é produzido pelo modelo/diffusers igualmente, não é
bug de tap. Taps de `proj_in`/`proj_out` conferidos contra os dims do arquivo
(`[2,192,2560]`, `[2,64,2560]`): `out[2i] ← tap 0`, `out[2i+1] ← tap 1`. Condição
de texto viva: `corr(x0)` entre prompts opostos = 0,68.

Metadado do gguf confirma a configuração: `is_turbo=1`, `in_channels=192`,
`patch_size=2`, `sliding_window=128`, `embedding=2560`, 32 camadas, 32/8 heads,
head_dim 128 — tudo igual às constantes do motor.

## VAE decodificado — velocidade (17/11)

O decode de 2 s de áudio (latente 50×64) era o gargalo do fim de linha. Três
mudanças, todas no caminho do VAE, **sem tocar em conta**:

| estágio | 2 s de áudio |
|---|---|
| antes (1 thread, peso em layout do GGUF) | **213 s** |
| peso relayoutado `[out][k][in]` (1 thread) | 168 s |
| + 8 threads (`AC_THREADS=8`) | **52 s** |

- **Weight layout:** as convs liam `w[ic*k*out]` no `conv_t`, ou seja 128 linhas
de cache por saída. O peso passa a ser guardado `[out][k][in]` (transposto no
`cw_load`/`cw_load_plain`), e o laço interno virou contíguo em `ic`.
- **Paralelismo por canal de saída:** canais são independentes nas duas convs e
dentro do canal a ordem das parcelas `(i, kk)` é a serial. Resultado: **bit a bit
idêntico** com 1, 8 ou 16 threads (`cmp` nos 768 000 bytes de L‖R float32).
- **`AC_VAE_IN` agora pula o DiT:** decodificar um latente pronto não roda mais
os minutos de amostragem; é o que torna o teste de VAE de segundos, não minutos.

`AC_THREADS=N` controla o número de threads do VAE (padrão: núcleos online, teto
16). O DiT continua usando `--threads`/`matvec_set_threads`.

### Primeira faixa de ponta a ponta (17/11)

```
AC_THREADS=8 ./motor acestep --dur 3 --steps 3 --stage 4 \
    -t "heavy metal drums and bass, driving riff" --lang en \
    -o amostras/ace-3s.wav
# 151 s -> amostras/ace-3s.wav  (3,04 s, 48 kHz estéreo)
```

`tools/audio_check.py`: `rms=0,2312 pico=1,000 clip=0,023%`, **flatness=0,0207**
(tonal — 0,25 seria sinal embaralhado), centroide 1013 Hz, modulação 3,5 dB,
silêncio 0%, energia em `300-1k` 37%, `1-4k` 26%, `<300` 32%. Ou seja: som
estruturado, não ruído nem silêncio, com 3 passos de Euler (o plano fala em 8).

Custo por trecho: ~50× o tempo real (151 s para 3 s, 3 passos, 8 threads). 30 s
com 8 passos pela mesma régua são ~25 min; encurtar o VAE já foi feito, o próximo
ganho teria de vir do DiT (Q4_K_M em CPU).

**Armadilha que custou umas rodadas:** `--stage` tem default **3**, que para
*antes* do VAE — o processo sai com `rc=0`, imprime as auditorias do DiT e não
escreve wav nenhum. Para ouvir algo, `--stage 4` é obrigatório (o item já estava
na lista de armadilhas, mas o sintoma parece travamento, não etapa pulada).

## Pendente (ordem de valor)

1. **Decoder do VAE — falta o oráculo, não a velocidade.** Os **183 tensores
   nunca lidos são o `encoder.*`** (160,8 MB): decodificar não os usa, então a
   auditoria está certa e o número não é sintoma de decoder incompleto. O que
   falta é comparar tensor a tensor contra `tools/vae_ref.py`: o controle já
   medido é `AutoencoderOobleck` (48 kHz, 2 canais, `decoder_input_channels=64`)
decodificando `silence_latent[:50]` → 96.000 amostras com `rms = 0,001135`
   (quase-silêncio ✓, `/tmp/ref_silence50.f32`, formato L‖R float32).
2. **`cond` contra o `AceStepConditionEncoder` da referência.** O oráculo do DiT
   provou "dado a nossa cond, o DiT bate"; **não** provou que a nossa cond é a que
   a referência produziria. Falta comparar tensor a tensor: `Lc`, template do
   prompt (`DEFAULT_DIT_INSTRUCTION` + `# Caption` + `# Metas`), tokenizer,
   encoder de letra e a janela de timbre (`timbre_fix_frame = 750` no config;
   a referência usa `silence_latent[:, :750]`, e nós usamos outro comprimento).
3. **Trajetória de 8 passos.** Só t=1 foi comparado. Referência:
   `FlowMatchEulerDiscreteScheduler` com `num_train_timesteps=1`, `shift=1`,
   sigmas de `_get_timestep_schedule(num_steps, shift)` (transformação
   `t ← shift·t/(1+(shift−1)·t)`) + 0 terminal; é contra isso que `AC_TS` deve ser
   conferida, e o passo Euler é `x += (σ_next − σ)·v`.
4. Q4_K_M vs F16 (custo da quantização no áudio final); convenções de
   sample rate/fps/stereo; baselines objetivos de áudio (flatness espectral:
   0,25 = garbled, 0,07–0,10 = bom, conforme issue #1259).

## Venv com GPU para sm_61 (criado em 16/11)

`dev-projetos 3/BlueBookStudio/.venv-cu124` — Python 3.11, **torch 2.6.0+cu124**
(`archs` inclui sm_50/sm_60, e sm_61 roda por compatibilidade de major), diffusers
0.43.0, numpy, safetensors, huggingface_hub. Verificado: `cuda True`,
`NVIDIA GeForce GTX 1070`, matmul na GPU com erro ~5e-4 contra a CPU, e
`diffusers.utils.is_torch_available() == True` (o 0.43 exige torch>=2.6 — por isso
não serviu o 2.5.1+cu121 que tem sm_61 explícito).

Uso: `.venv-cu124/bin/python tools/oracle_ref.py ...`. Não mexe no Python do
sistema (3.15.2), que continua sem kernel para a 1070.

**Por que 2.6.0+cu124 e não 2.5.1+cu121:** o 2.5.1+cu121 é o último build que
traz `sm_61` explícito, mas o **diffusers 0.43 exige `torch>=2.6`** e, abaixo disso,
*desabilita* o torch (`is_torch_available() == False`) — os oráculos nem importam.
O 2.6.0+cu124 continua carregando `sm_60` no `arch_list`, e sm_61 roda por
compatibilidade dentro do major. Confirmar sempre com
`diffusers.utils.is_torch_available()`, não só com `torch.cuda.is_available()`.

### Recriar o venv do zero (comando exato)

```bash
cd "/mnt/hd1/dev-projetos 3/BlueBookStudio"
uv venv --python 3.11 .venv-cu124
VIRTUAL_ENV=.venv-cu124 uv pip install torch==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
VIRTUAL_ENV=.venv-cu124 uv pip install diffusers numpy safetensors huggingface_hub
```

Verificação (as quatro linhas precisam sair assim):

```bash
.venv-cu124/bin/python -c "import torch, diffusers; print(torch.__version__,
 torch.cuda.is_available(), diffusers.utils.is_torch_available())"
# 2.6.0+cu124 True True
```

**Não use `--no-deps`** nesta receita. Foi exatamente o que produziu a cascata de
dependências faltando (`packaging`, depois `httpx2`, depois `urllib3`, depois
transitive de `requests`), porque `diffusers`/`safetensors`/`requests` ficaram sem
suas deps. Se precisar instalar algo pontual sem deps, instale em seguida a
biblioteca *com* deps para o resolver fechar o grafo (`uv pip install --reinstall
requests diffusers safetensors`).

O Python **precisa ser 3.11**: o sistema está em 3.15.2 e não existe wheel de torch
para ela. Usar `python3.11 -m venv` também serve, mas o `uv` é o que resolve mais
rápido.

### Oráculo em GPU: medido, e a lição

`oracle_ref.py` agora tem `ORACLE_DEV=cpu|cuda`, `ORACLE_DTYPE=fp32|fp16|bf16|auto`,
`ORACLE_CACHE=1` (pesos residentes) e `ORACLE_PIN=0` (desliga staging fixado; ligado
por padrão em cuda). Um forward do DiT XL, 50 latentes:

| config | fetch | compute | total | corr vs CPU |
|---|---|---|---|---|
| CPU fp32 ocioso | 0,6 s | 33,7 s | **34,3 s** | — |
| CPU fp32 carregado | 0,6 s | 112,7 s | 113,3 s | 1,000000 |
| CUDA fp32 paginável | 69,8 s | 0,87 s | 70,7 s | 1,000000 |
| **CUDA fp32 fixado** | 24,8 s | 0,87 s | **32,8 s** | 1,000000 |
| CUDA fp16 | 20,8 s | ~0,8 s | 21,6 s | **NaN** |

Conclusões: (1) o compute acelera **40x** (contra CPU ociosa) a **130x** (contra CPU
carregada), e o resultado é idêntico bit a bit em fp32; (2) o forward continua
**limitado por I/O** — materializar os pesos a cada chamada custa mais que tudo; o
staging fixado com drenagem a cada 16 módulos cortou o fetch de 69,8 s para 24,8 s
(2,2x dinheiro); (3) **fp16 é o caminho do ganho real** (metade do tráfego, 5 GB
cabem na VRAM) mas hoje dá NaN em `layers.0` — não é RoPE (que já é calculado em
fp32 e convertido depois); (4) `ORACLE_CACHE=1` com fp32 estoura a VRAM (pesos >
8 GB); com fp16 resolveria.

**fp16 investigado a fundo (16/11):** NaN confirmado, e não é RoPE nem módulo —
os filhos de `layers.0` saem finitos e o **pai** sai NaN, com hooks em todos os
sub-módulos. Autocast (`ORACLE_DTYPE=auto`, matmul fp16 + residual fp32) também
produz NaN, o que aponta para **overflow em `q·k`** (128 dims em fp16 passam de
65504 com ativações grandes). Só um passe por op com magnitude máxima resolve.

**Leitura por mmap: REPROVADA (61 s e 110 s de fetch** contra 24,8 s do
`safetensors` + staging fixado). O mmap não segura 4,7 GB de page cache com a
máquina carregada e volta a ler do disco; copiar do view para numpy então dobra o
tráfego. `ORACLE_MMAP=1` fica disponível, default 0.

**Aviso de medição:** com o musetalk e outros agentes rodando, o mesmo forward já
variou de 34 s a 113 s. Comparar configurações só com as duas rodadas na mesma
janela, e usar o split fetch/compute impresso pelo script, não o total.

Armadilha que custou duas rodadas: hook de `forward_hook` registrado como
`register_forward_hook(post)` não recebe o prefixo do módulo — `drop()` deve ser
chamado com o `pre` correto via lambda, senão NADA é liberado e a VRAM enche até
OOM (6,5 GB).

## Ferramentas criadas

- `tools/oracle_ref.py` — roda o `AceStepTransformer1DModel` do diffusers em CPU
  com as mesmas entradas do motor. Carrega em `meta` e materializa cada submódulo
  do mmap do safetensors (pico ~130 MB de RAM, sem swap). 28 s/forward.
  Uso: `python3 tools/oracle_ref.py <dir_hf> <x1.f32> <cond.f32> <silence.f32> <saida.f32>`
- `tools/vae_ref.py` — decodifica latente com o `AutoencoderOobleck` da referência
  e grava L‖R float32. Uso: `python3 tools/vae_ref.py <dir_vae> <latente.f32> <saida.f32>`
- Env vars do motor (todas gated, default intacto):
  `AC_ORACLE=<camada>`, `AC_ABL=rope,mask`, `AC_CTX=zero|nosil|nomask|swap`,
  `AC_ORDER=xsm|xms`, `AC_NOR=<n≠0>`, `AC_TSER=1`, `AC_VSTATS=1`, `AC_DUMP=<base>`
  (grava latente, `.x1`, `.cond`, `.v` e `.s1`..`.s8`), `AC_VAE_IN=<f32>`,
  `AC_WAVF32=<f32>`, `AC_AUDIT=1`, `AC_DIAG=1`, `AC_TRACE=1`, `AC_RPROBE=<t>|grid`.

## Armadilhas (custaram rodadas)

- **O Makefile não rastreia `src/acestep_oracle.inc`**: editar o `.inc` e rodar
  `make` recompila nada. Sempre `rm src/acestep.o` antes.
- **`make | tail` mascara `$?`**: usar `make >log 2>&1; echo rc=$?`.
- **`--stage 3` não escreve wav** (o wav vem no stage 4 com o VAE); para comparar
  latentes use `AC_DUMP`.
- **torch 2.15+cu132 não tem kernel para `sm_61`** (GTX 1070; o build cobre sm75+).
  GPU exige venv com build cu121 — isso tornaria todos os oráculos de minutos para
  segundos e é a maior alavancagem para retomar.
- `*/` dentro de comentário C e `$?` engolido por pipe já quebraram builds aqui.

## Artefatos em disco

- `ace-step-studio-data/models/xl-turbo-hf` — safetensors fp32 do XL turbo (19,95 GB)
- `ace-step-studio-data/models/ace15-vae/vae` — VAE da referência (0,34 GB)
- `ace-step-studio-data/models/acestep-v15-xl-turbo-Q4_K_M.gguf` (3,0 GB) + `vae-BF16.gguf`
- Dumps: `/tmp/k_base` (x0), `/tmp/k_base.x1`, `/tmp/k_base.v`, `/tmp/k_base.cond`,
  `/tmp/silence50.f32`, `/tmp/v_ref.f32`, `/tmp/ref_silence50.f32`, `/tmp/ref_k_base.f32`

## Cuidado ao retomar

Não volte a usar `corr(v,x)` em t=1 como critério: vale ~0,5 **por desenho**, e a
referência confirma. O critério correto é comparação contra o diffusers (ou seja,
`tools/oracle_ref.py`), e para áudio, flatness espectral + estrutura temporal com
limiar definido *antes* de medir.
