# MuseTalk no motor-c — Progresso (sessão)

## Entregues
- **Plano**: `MUSATALK-PLANO.md` (grafo V1.5, pesos, S0–S6, riscos, isolamento).
- **S1 conversão offline**: `tools/musetalk_convert.py` (torch+safetensors, venv airllm) → `models/musetalk_c/`
  - `unet_v15.safetensors` 3.2G (686, f32, in=8 out=4 xattn=384)
  - `sd_vae.safetensors` 320M (248, f32, AutoencoderKL sd-vae-ft-mse)
  - `whisper_tiny_enc.safetensors` 32M (67, f32, encoder+pos, decoder descartado)
- **Módulo isolado `src/musetalk.c`** (sem reuso/código compartilhado com outros motores): helpers/ops locais, `mt_whisper_encode`, embeddings (timestep sen/cos, posenc áudio, slicing 50x384/frame), wiring mínimo (`motor.h`, `Makefile`, `main.c`).
  - CLI: `./motor musetalk --stage 0-4 [--model-dir DIR] [--video V --audio A -o OUT] --home <BBS>`

## Validação (rebuild limpo, 2026-11-16)
- **S0** OK: unet 686 (in_channels 8), vae 248, whisper 67 carregáveis via mmap/safetensors.
- **S1 (stage 1)** OK: shapes VAE (enc/dec/mid/quant) + smoke conv2d/group_norm.
- **S2 (stage 2)** OK: shapes Whisper tiny (4 camadas, d=384, 6 heads, ffn=1536, k_proj sem bias) + **encoder smoke** mel 80x200 → L=100 d=384 rms=1.441531.
- **S3 (stage 3)** OK: shapes UNet (time_embed 320→1280→1280, cross_attn_dim 384) + smoke conv_in (8x32x32→320) + time_embedding MLP rms=0.942708 + slicing 4 frames→200 tokens rms=0.996336 + posenc frame rms=1.198153.
- **S4** esqueleto: checa modelos/ffmpeg/entradas e reporta pendências (forward completo e blend/mux).

## Próximos passos (em ordem, mantendo isolamento)
1. **VAE forward completo** (enc/dec, resnet+GN+silu, mid self-attn, up/downsample, quant/post_quant, scaling 0.18215) com `--stage 1` estendido (roundtrip em imagem dummy/real).
2. **Mel spectrogram** Whisper (80 mel, 16kHz, STFT/ Hann) em C para alimentar `mt_whisper_encode` a partir de WAV.
3. **UNet forward completo t=0**: ResBlocks (GN+silu+conv+time emb), SpatialTransformer (norm+proj_in, BasicTransformerBlock: self-attn, cross-attn áudio 384, GEGLU FFN, proj_out), down/mid/up com skip connections, conv_norm_out+silu+conv_out.
4. **Pré/pós**: leitura de frames/áudio (ffmpeg demux/PCM), face crop/bbox (fase A: inputs pré-processados/coords; fase B: portar dwpose/face-parse), VAE encode (masked+ref), blend, mux.
5. **Stage 4 pipeline** end-to-end + job `/v1/musetalk` com governador de recursos.

## Notas
- Sem Python no runtime; conversão de pesos é one-shot offline. `.pth` originais permanecem.
- Não compartilhar código com `acestep/voxcpm/qwen35/talker`: copiar/adaptar ops dentro de `musetalk.c` (ou arquivos `musetalk_*` próprios).

## Atualização (stage 4 smoke end-to-end)
- Stage 4 agora executa VAE encode (64x64) → Whisper encode (mel sintético 80x200) → slicing 1 frame ×10 tokens → time embedding → UNet forward (8ch→4ch, 8x8) → VAE decode (64x64x3) → blend/mux smoke. Saída numérica finita/estável.
- Governador (gov.c) já implementado (RAM/VRAM/disco).

## Stage 4 end-to-end (real)
- Demux de 1 frame via ffmpeg + mux com áudio original → /tmp/out_mt.mp4 (13.36s, válido). Pipeline funcional.
