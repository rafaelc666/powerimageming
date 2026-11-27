# Mapa do engine ACE-Step (HOT-Step 1.5.2) — engenharia reversa

Levantado em 18/11/2026 na instalação
`/mnt/hd1/dev-projetos 8/hot-step-1.5.2` (build `vulkan`, `VERSION` 1.5.238,
`/props` reporta `version cdef1b0d (2026-11-14)`), com modelos GGUF em
`/mnt/hd1/dev-projetos 8/hot-step-data/models-proto`.

Método: `strings`/`nm`/`readelf` no `engine/ace-server` (não é stripado),
leitura dos plugins Lua em `engine/plugins/{solvers,schedulers,guidance}`,
leitura do servidor do estúdio em `server/server.mjs`, e sondagem das rotas
vivas com `curl`.

---

## 1. O que existe no pacote

| binário | tamanho | papel (pelo símbolo/`--help`) |
|---|---|---|
| `engine/ace-server` | 7,5 MB | servidor HTTP do engine: DiT + LM + VAE, jobs assíncronos |
| `engine/ace-caption` | 328 KB | gerador/expansor de caption (texto → descrição musical) |
| `engine/ace-midi` | 1,4 MB | MIDI (leitura/escrita, provável transcrição) |
| `engine/ace-train` | 8,5 MB | treino de adapters/LoRA |
| `engine/mastering` | 261 KB | cadeia de masterização (EQ/comp/limitador) |
| `engine/neural-codec` | 243 KB | codec neural (encode/decode de áudio ↔ latents) |
| `engine/mp3-codec` | 128 KB | decode/encode MP3 |
| `engine/quantize` | 45 KB | quantização de pesos GGUF |
| `engine/vst-host` | 530 KB | hospedeiro de VST (cadeia de plugins externos) |
| `server/server.mjs` | 7,1 MB | **o estúdio completo** (Node) que usa o engine |

O `ace-server` carrega backends **do diretório do próprio executável**
(`load_backend: .../libggml-vulkan.so`). Rodar o ELF por um interpretador
alternativo (`/lib64/ld-linux-...`) deixa o registry vazio e o `/synth`
responde `No synth models in registry`. Use o binário direto.

Backends registrados na build `vulkan`: `Vulkan0` (device principal),
`CPU` (variantes `haswell`, `zen4`, `sapphirerapids`…), self-test 62 ms.

---

## 2. Rotas do `ace-server`

### 2.1 Núcleo ACE 1.5
| rota | função |
|---|---|
| `GET /health` | `{"status":"ok"}` |
| `GET /props` | versão, modelos residentes, `adapters`, `lm_adapters`, `default` (76 chaves), `presets` (`turbo`, `sft`) |
| `GET /plugins` | catálogo Lua: solvers, schedulers, guidance, postprocess |
| `POST /synth` | enfileira geração → `{"id":"..."}` |
| `GET /job?id=` | `status`, `phase`, `phase_step`, `phase_total`, `adapter_progress`, `songs_done` |
| `GET /job?id=&result=1` | WAV/MP3 do job |
| `GET /jobs` | lista de jobs da sessão |
| `GET /logs` | log do servidor |
| `GET /vram`, `GET /vae`, `GET /sdc` | VRAM, estado do VAE, self-describing codes |
| `GET /models/loaded`, `POST /models/unload`, `/models/restore-policy` | gestão de modelos residentes |
| `POST /codes-decode`, `/spectral-lifter`, `/pp-vae-reencode` | utilitários de latent (decode de codes, realce espectral, reencode pelo pós-VAE) |
| `POST /vae` **multipart** | `audio` (arquivo) → job de **encode**; `src_latents` → decode de volta para áudio. Erro do engine: *"provide exactly one of 'audio' (encode) or 'src_latents' (decode)"* |
| `POST /worker-drain` | drenar workers |

**`/synth` também aceita multipart.** Além do JSON puro, o engine monta o pedido
em `multipart/form-data` com a parte **`request`** (o JSON de sempre) e a parte
**`audio`** (o arquivo de referência). É assim que se faz `lego`, `extract`,
`cover` e `repaint` sem calcular `audio_codes` na mão: o próprio engine encoda a
base (`[Encode-Src]`, `VAE encode skipped` quando já vem latent). Testado:
lego em `drums` e `bass` sobre um WAV de 6 s → job `done` em ~6 s, saída PCM
16-bit estéreo 48 kHz.

### 2.2 Separação de faixas (stems)
`/supersep`, `/supersep/separate`, `/supersep/progress`, `/supersep/result`,
`/supersep/recombine`, `/supersep/release`, `/supersep/serve`.
**Estado nesta máquina:** `/supersep` responde vazio — faltam os pesos do
separador em `models-proto`; a rota existe e é o caminho para gerar stems.

### 2.3 Outros modelos (não instalados aqui, rotas completas)
- **SA3** (Stable Audio 3): `/sa3/props|synth|refine`, `/sa3-adapters`, `/sa3-latents`, `/onnx/sa3` — `available:false`.
- **MiniMax-Music3**: `/mm3/props|synth|synth-e2e|refine|lm-plan|dit-forward|cond-encode|voc-decode|flow-sample|depth-frame|stream|take|job|warm|unload|select-model|imatrix|tokenize-check` — `available:false` (build sem TensorRT).
- **Yue2**: `/yue2/props|synth|align|warm|unload|select-model|imatrix|tokenize-check` — `available:false`; presets de plano em `presets/yue2-plan-play/`.
- **HeartMula**: `/heartmula/props|synth|cover|encode|warm|unload|select-model|imatrix|job`.

---

## 3. Superfície completa do `/synth` (76 parâmetros)

`/props → default`. A coluna **UI** diz se o protótipo nativo já expõe o campo.

### Identidade e condicionamento
| parâmetro | default | UI |
|---|---|---|
| `caption` | `""` | ✔ Estilo |
| `lyrics` | `""` | ✔ Letra (multilinha) |
| `negative_prompt` | `""` | ✔ |
| `duration` | `0.0` | ✔ (4–240 s) |
| `bpm` | `0` | ✔ (0 = automático) |
| `keyscale` | `""` | ✔ |
| `timesignature` | `""` | ✔ (—, 2, 3, 4, 6) |
| `vocal_language` | `""` | ✔ |
| `audio_codes` | `""` | — (precisa upload) |
| `task_type` | `text2music` | ✔ |
| `track` | `""` | ✔ (12 stems) |
| `seed` | `-1` | ✔ |
| `output_format` | `mp3` | ✔ (`mp3/wav16/wav24/wav32`) |
| `mp3_bitrate` | `128` | — (do `/props.cli`) |

### Amostragem / DiT
| parâmetro | default | UI |
|---|---|---|
| `inference_steps` | `0` | ✔ |
| `guidance_scale` | `0.0` | ✔ |
| `shift` | `0.0` | ✔ |
| `solver` | `euler` | ✔ (50 opções) |
| `scheduler` | *(implícito)* | ✔ (18 opções) |
| `guidance_mode` | *(implícito `apg`)* | ✔ (18 opções) |
| `stork_substeps` | `10` | ✔ |
| `custom_timesteps` | `""` | ✔ |
| `cfg_interval_start` / `cfg_interval_end` | `0.0` / `1.0` | ✔ |
| `dit_sliding_window` | `-1` | — |
| `synth_batch_size` | `1` | — (máx. 1 nesta config) |
| `retake_seed`, `retake_variance` | `-1`, `0.0` | — |

### Planejador (LM 5 Hz)
| parâmetro | default | UI |
|---|---|---|
| `lm_mode` | `generate` | — (`generate` / `plan`?) |
| `lm_temperature` | `0.85` | ✔ |
| `lm_cfg_scale` | `2.0` | ✔ |
| `lm_cfg_cutoff_ratio` | `1.0` | — |
| `lm_rep_penalty`, `lm_rep_window`, `lm_rep_mode` | `1.0`, `64`, `presence` | ✔ penalty |
| `lm_dry_base`, `lm_dry_min_len` | `1.75`, `3` | — |
| `lm_top_p`, `lm_min_p`, `lm_top_k` | `0.9`, `0.0`, `0` | ✔ |
| `lm_cfg_min_p`, `lm_cfg_logprob`, `lm_cfg_rescale` | `0.0`, `false`, `0.0` | — |
| `lm_negative_prompt` | `""` | — |
| `lm_seed` | `-1` | — |
| `lm_batch_size` | `1` | — |
| `use_cot_caption` | `true` | — (fixo `true`) |

### Edição (cover / repaint / lego / extract)
| parâmetro | default | UI |
|---|---|---|
| `audio_cover_strength` | `1.0` | ✔ |
| `cover_noise_strength`, `cover_noise_method` | `0.0`, `""` | — |
| `repainting_start`, `repainting_end` | `0.0`, `-1.0` | ✔ |
| `seed_b`, `seed_blend`, `seed_blend_end` | `-1`, `0.0`, `-1.0` | — |
| `timbre_reference_window`, `timbre_reference_strength` | `false`, `1.0` | — |

### Adapters e modelos
| parâmetro | default | UI |
|---|---|---|
| `adapter`, `adapter_scale` | `""`, `1.0` | — (sem adapters instalados) |
| `adapters[]`, `adapter_sections[]` | `[]`, `[]` | — |
| `lm_adapter`, `lm_adapter_scale` | `""`, `1.0` | — |
| `synth_model`, `lm_model`, `vae` | `""` | — (registry fixo) |

### Refino e pós
| parâmetro | default | UI |
|---|---|---|
| `dcw_scaler`, `dcw_high_scaler`, `dcw_mode` | `0.0`, `0.0`, `low` | ✔ scaler/mode |
| `latent_shift`, `latent_rescale` | `0.0`, `1.0` | ✔ |
| `lss_strength`, `lss_var_thresh`, `lss_dc_remove` | `0.0`, `0.15`, `true` | ✔ strength |
| `postprocess_plugin` | `""` | ✔ (3 plugins `md_audio_tiled`) |
| `pp_vae_reencode` | `false` | ✔ |
| `get_lrc` | `false` | ✔ |
| `peak_clip` | `10` | ✔ |

Presets do engine: `turbo` = 8 passos / guidance 1.0 / shift 3.0;
`sft` = 50 passos / 1.0 / 1.0. (Aqui só existe o DiT XL **turbo**.)

---

## 4. `task_type` e as 12 faixas

`task_type ∈ {text2music, cover, cover-nofsq, repaint, lego, extract}`.

`track` (de `STEM_TRACK_NAMES` no servidor do estúdio e nas strings do engine):
`vocals, backing_vocals, drums, bass, guitar, keyboard, percussion, strings,
synth, fx, brass, woodwinds`.

- **Lego**: gera **uma** faixa (ex.: `drums`) sobre uma base existente — é o
  modo "por faixa de instrumento" do estúdio, e é repetível faixa a faixa.
- **Extract**: tira uma faixa da mixagem.
- Ambos (e `cover`/`repaint`) precisam de `audio_codes` da base. Teste feito:
  `task_type:"lego"` sem `audio_codes` é aceito e o job termina
  `status:"failed"` — falta o áudio de referência, não o parâmetro.

---

## 5. Plugins (lidos de `engine/plugins/*.lua`)

- **50 solvers**: `euler`, `heun`, `rk4`, `rk5`, `dopri5`, `dop853`, `gl2s`,
  `unipc`, `unipc_p`, `rfsolver`, `sde`, `stork2`, `stork4`, `storm`,
  `jkass_fast`, `jkass_quality`, `dpm2m`, `dpm2m_ada`, `dpm3m`, `aflops`,
  `aflops2` e a família `md_*` (confluence v3–v5, eigenflow, hamiltonian,
  wasserstein, vortex, pingpong, trajectory_anchor, omni_relational,
  padic, levy_flight, granular_collider, fractional, storm, tlie, latent_eq).
- **18 schedulers**: `linear`, `sgm_uniform`, `ddim_uniform`, `cosine`,
  `power`, `beta57`, `bong_tangent`, `linear_quadratic`, `md_causal`,
  `md_hap`, `md_ht_scheduler V3`/`v5.1`, `md_noise_decay V2`,
  `md_psychoacoustic`, `md_qrd_scatter`, `md_plan_*_yue2`.
- **18 guidance**: `apg`, `adg`, `cfg_mp`, `cfg_pp`, `cfg_zero_star`,
  `smc_cfg`, `dynamic_cfg`, `rescaled_cfg`, `md_adg`, `md_apg V4`, `md_apt`,
  `md_bucket_brigade`, `md_clarity_v1`, `md_custom_noise V3`,
  `md_firefly_ringdown V2`, `md_liquid_pro`, `md_phase_inversion`,
  `md_storm_guidance`.
- **3 postprocess**: `md_audio_tiled`, `md_audio_tiled V2`, `V2.1`
  (decoder de áudio em tiles, mais leve em VRAM).

Cada `.lua` declara `name`, `display`, `description`, `nfe`, `order`,
`stateful`, `stochastic` e, quando aplicável, parâmetros extras
(ex.: `apg` → `momentum`, `norm_threshold`).

---

## 6. O estúdio do pacote (`server/server.mjs`)

É o "studio completo" que o usuário citou. Rotas HTTP que ele serve:

`/api/{health,capabilities,backends,models,model-manager,adapters,plugins,settings,
preferences,profiles,songs,generate,generate/status/*,generate/cancel/*,
upload,audio,audio-queue,stream-sessions,stem-studio,supersep,cover-art,analyze,
inspire,assistant,compare,seeds,workflows,builder,daw,midi-studio,mastering,
vst,training,training/datasets/*,training/jobs/*,training/worker,yue2-cover,
export-import,download,logs,maintenance,updates,workers,shutdown,auth}`.

Ou seja: separação de stems, DAW, MIDI, masterização, VST, treino de adapters,
cover-art, biblioteca de músicas, perfis e assistente. Ele usa o mesmo
`ace-server` e as rotas da seção 2 — é a referência de UX e de payloads.

---

## 7. Estado do protótipo nativo (`src/studio.c`)

Coberto: geração `text2music` completa ponta a ponta (POST → poll → WAV),
progresso real por `phase`/`phase_step`, player GStreamer, páginas Jobs e
Modelos, e **40 dos 76** parâmetros do `/synth`, com
solvers/schedulers/guidance/postprocess lidos do próprio engine em tempo de
execução.

**Upload de áudio: feito.** O grupo "Tarefa / edição" tem a linha *Áudio de
referência* com `GtkFileDialog`; com arquivo escolhido o `POST /synth` sai como
multipart (`request` + `audio`), o que habilita `lego`, `extract`, `cover` e
`repaint`. Sem arquivo, a UI bloqueia essas tarefas antes de criar um job que o
engine recusaria.

Pendências, por ordem de valor:
1. **Stems** (`/supersep/*`): implementado no engine, precisa dos pesos do
   separador em `models-proto`.
2. Enviar a **última geração como referência** com um clique (hoje é só pelo
   seletor de arquivo).
3. `lm_mode`, `lm_batch_size`, `lm_negative_prompt`, `dit_sliding_window`,
   `cover_noise_*`, `seed_b`/`seed_blend`, `timbre_reference_*`,
   `adapters[]`, `synth_batch_size`, `retake_*` — parâmetros que faltam na UI.
4. `ace-caption` (auto-caption de referência) e `mastering` como etapas finais.
