# PowerImageMing

Motor C 100% local de geração de imagens — baseado no Ming Image (NextDiT + Wan VAE).
Sem ComfyUI, sem nuvem, sem VRAM obrigatória.

## Validação

Todas as etapas foram comparadas com o torch/ComfyUI:

| Etapa | Desvio vs torch |
|---|---|
| Forward DiT (M2) | 0.007% |
| Sampler 12 passos (M3) | 1.25% |
| Decode VAE (M4) | **0.000%** (pixel-exato) |
| Encode VAE (M5a) | **0.000%** |
| Caminho com refs/DNA (M5b) | **0.000%** |

## Uso

```bash
# Compilar
make

# Geração simples
./motor ming-gen --prompt "uma mulher brasileira sorrindo" --seed 42 --out saida.png

# Com consistência (ref = latente .bin 16x16x16 floats, já ×8.0064)
./motor ming-gen --prompt "..." --ref ref_latente.bin --out saida.png

# Stages de validação
./motor ming --stage 8   # decode VAE (pixel-exato)
./motor ming --stage 10  # caminho omni com refs
```

## Algumas coisas

- 12 passos de sampler (qualidade máxima — não reduzir).
- Latente segue o protocolo ×8.0064 (dentro) / ÷8.0064 (antes do decode).
- Determinismo: mesma seed → mesma imagem (xorshift64).

## Colaboração

Se o projeto te ajuda, considere uma contribuição.

**Pix (CPF): 019.662.659-56**

## Licença

MIT
