# PLANO V2 — TEXT ENCODER DO MING (marco v2, 27/11/2026)

> Objetivo: o PROMPT condicionar a geração — fim do "textura abstrata".
> Prova arqueológica (27/11): oraculo-ctx.bin = `torch.randn(1,32,2560)*0.5`
> (ming_oracle.py:83) — ctx SEMPRE foi ruído sintético. Fotos reais das lojas
> = substituições Gemini/Imagen por outros agentes.

## Arquitetura do TE (mapeada de ming_image_0.1_ling_mini_2.0 + comfy/text_encoders/ming_image.py)

| Componente | Espec | Estado C |
|---|---|---|
| Tokenizer | BPE 157.184 vocab, **embutido** (tokenizer_json U8 12,2 MB no safetensors) | F2b — novo (tok.c lê GGUF; converter/parsear JSON) |
| Thinker (BailingMoeV2) | 20 camadas, hidden 2048, 16 cabeças GQA (4 KV, dim 128), **MoE 256 experts / top-8** (inter 512, n_group 8, topk_group 4, scaling 2.5), RoPE θ=600k dim 64, eps 1e-6 | F2c — kernels dense existem; router MoE novo |
| Query tokens | 256×2048 aprendidos, prepend ao texto | F2e |
| Connector | 28 camadas densas, hidden 1536, 12 cabeças GQA (2 KV), qkv_bias, RoPE θ=1M | F2d — mecanismo da casa cobre |
| Saída | fatia thinker → proj_in → connector → **proj_out: 1536→2560** = ctx [N][2560] → cap_embedder (JÁ implementado no motor) | F2e |
| Pesos | int8_convrot + scale F32 → **F2a: converter p/ bf16** (ming_convert.py, mesmo esquema do DiT) — saída ~39 GB | F2a em curso |

## Fases
- **F2a** — conversão int8→bf16 do TE (ming_convert.py; mixed dtypes passam: BF16/U8/F32). EM CURSO 27/11.
- **F2b** — tokenizer: parsear tokenizer_json → vocab+merges em formato tok.c; validar round-trip com 20 prompts.
- **F2c** — thinker MoE em C: embed → 20×(rms→qkv GQA→rope→attn→rms→router 256→top8→experts silu→scaling) → norm. Validar por normas vs trace torch (método oracle leve, componente a componente).
- **F2d** — connector 28 camadas (GQA 12/2, qkv_bias, rope 1M) + proj_out.
- **F2e** — integração no ming-gen: prompt → ids → thinker → fatia → connector → ctx [N][2560] → cap_embedder → DiT (o N pode ser >32: conferir como o ComfyUI fatia/limita p/ NCAP=32 — capture_layers e o caminho "direct"/proj_directvlm 3840 ainda a mapear fininho).
- **F2f** — validação: ctx C vs ctx torch (desvio ≤ M2 0.007% norma) → primeira imagem REAL guiada por prompt → SSIM/olho do dono.

## Réguas
- NUNCA torch >2 GB com ZCode vivo (conversão = safe_open lazy por tensor ✓).
- mmap do TE bf16 (~39 GB) = evictable, ok (DiT 12 GB já é).
- 12 passos não corta. GPU first (prova 27/11), CPU fallback.
- Validar SEMPRE componente a componente vs torch antes de somar o próximo.

## F2c — ESPEC COMPLETA DO THINKER (descoberta 28/11, fonte: comfy/text_encoders/ming_image.py 349L)

### Fluxo texto-only (o do V2)
1. ids = tokenizer(prompt) [N] (F2b ✓ 20/20)
2. x = [query_tokens 256×2048 ; embed_tokens[ids] N×2048] — seq = 256+N
3. blocks (M-RoPE) = [(0,1,256), (256,1,N)] — texto: posições sequenciais (shift=0, h=w=t)
4. freqs: inv_freq = 600000^(−2i/64), i∈[0,32); freqs = t·inv_freq [seq][32]; para texto h=w=t (interleave h/w nas 24 primeiras não muda nada); cos = cat(freqs,freqs) [seq][64], sin = freqs.sin(), **−sin = freqs.sin() negado**
5. máscara: **CAUSAL** (triu(1) com neg) + padding — é um LLM!
6. 20 camadas: x += attn(rms(input_ln)); h = rms(post_ln); x += mlp(h)
   - camada 0: MLP densa (gate/up 5120, silu, down 2048)
   - camadas 1-19: MoE — router: **sigmoid(proj(x.f32))** (f32!), routing = scores + expert_bias (bias SÓ na seleção), grupos 8×32: top2/grupo → soma → **top4 grupos** → top8 experts fora dos grupos descartados; weights = gather(scores SEM bias) / (soma+1e-20) **× 2.5**; experts: gate_up [1024=512×2] swiglu → down; **+ shared_experts (512) somados direto**; image_gate ignorado (texto)
   - attention: qkv [3072=2048+512+512] → 16Q/4KV×128 → **q_norm/k_norm RMS por cabeça (128)** → rope PARCIAL (só dims 0-63 de 128) → attn causal GQA → dense [2048]
7. capture_layers = (5, 12): capturar x ANTES das camadas 5 e 12 + norm(x) final → 3 capturas
8. caps = proj_in(hidden[256:]) → connector 28L (hidden 1536, 12Q/2KV×128, qkv_bias TRUE, rope θ=1M FULL 128 dims, convenção **NeoX split-half com −sin no 2º half** — apply_rope do llama.py/comfy_kitchen) → norm → proj_out 1536→**2560** = caps [N][2560]
9. direct = cat(capt5[:, :255], capt12[:, :255], final[:, :255], dim=-1) [255][6144] → RMSNorm(6144) → **proj_directvlm Linear(6144→3840)** → [255][3840]
10. **CTX DO DiT = cat(cap_embedder(caps) [N][3840], direct [255][3840]) = [(N+255)][3840]** (lumina model.py:769 cap_extra=direct_context, embed_cap:662) — o MG_NCAP=32 fixo vira dinâmico (N+255)!

### Ordem de implementação C — STATUS 28/11
- F2c ✓ IMPLEMENTADO: src/ming_think.c (embed+20 camadas+MoE+captures, tokenizer F2b)
- F2d ✓ IMPLEMENTADO: connector 28L + proj_in/out + proj_directvlm no mesmo arquivo
- F2e ✓ IMPLEMENTADO: ming_te_ctx(prompt) com cache por prompt em tools/te-cache/
  + ming.c ming_gen_run usa o ctx real (oraculo-ctx.bin aposentado)
  + ming_m2.inc mg_dit_r DINÂMICO (caps/ncap/direct/ndirect — wrapper M2-M5 mantido)
- F2f EM CURSO: validação think-check vs trace (normas x0 32.2157 ✓ vs 32.2158 — bate
  no último dígito; comparação completa elemento a elemento via compara-mt.py)
- BUG ACHADO E MORTO: TK_TPL tinha "\x84AI" — 'A' é dígito hex → gcc juntou \x84A
  (hex escape out of range, truncou p/ 'J') → tokenização divergia 2 ids → ctx errado.
  Fix: concat de literais. LIÇÃO: \xNN nunca colado em [0-9a-fA-F] no C.

### Régua do trace (tools/ming_te_trace.py, 1:1 com ming_image.py):
- seq=294 (37 texto + 256 queries + 1 tail) | x0 32.2158 | L0 220.0029 | L1 15746.90
- cap5 15798.41 / cap12 21114.59 | L19 23699.32 | fin 1003.7665
- connector: cn-in 2360.45 | cn27 58099.40 | caps 21733.10 | direct [36][3840] 365.32
- ctx do DiT = [292][3840] = 256 caps + 36 direct (start-1)
- DUMPS: tools/mtk-*.bin (torch f32) × /tmp/mtc-*.bin (C) — compara-mt.py elemento a elemento
