#!/usr/bin/env python3
"""
Conversão one-shot dos pesos MuseTalk V1.5 (PyTorch .pth/.bin, zip) para
safetensors mmapáveis pelo motor-c. Fora do runtime do binário C.

Uso (ambiente com torch+safetensors, ex. venv airllm):
  python3 tools/musetalk_convert.py \
    --src "/mnt/hd1/dev-projetos 2/lipsync-lab/MuseTalk/models" \
    --dst "/mnt/hd1/dev-projetos 2/lipsync-lab/MuseTalk/models/musetalk_c"

Gera:
  unet_v15.safetensors         (686 tensores, UNet)
  sd_vae.safetensors           (248 tensores, AutoencoderKL)
  whisper_tiny_enc.safetensors (encoder + embed_positions; decoder descartado)
"""
import argparse
import os
import sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="pasta models/ do MuseTalk")
    ap.add_argument("--dst", required=True, help="pasta de saída dos safetensors")
    ap.add_argument("--fp16", action="store_true", help="salvar em float16 (default: float32)")
    args = ap.parse_args()

    try:
        import torch
        from safetensors.torch import save_file
    except Exception as e:
        print("ERRO: requer torch e safetensors no ambiente atual:", e, file=sys.stderr)
        return 2

    os.makedirs(args.dst, exist_ok=True)
    dtype = torch.float16 if args.fp16 else torch.float32

    def save(name, tensors):
        out = os.path.join(args.dst, name)
        # garante contiguidade e dtype; remove compartilhamento de memória
        clean = {}
        for k, v in tensors.items():
            if not isinstance(v, torch.Tensor):
                continue
            t = v.detach()
            if t.dtype in (torch.float32, torch.float16, torch.bfloat16):
                t = t.to(dtype=dtype)
            t = t.contiguous().cpu()
            clean[k] = t
        save_file(clean, out)
        mb = os.path.getsize(out) / (1024 * 1024)
        print(f"[OK] {out}  ({len(clean)} tensores, {mb:.1f} MB, {dtype})")

    # 1) UNet v15
    unet_p = os.path.join(args.src, "musetalkV15/unet.pth")
    print("carregando UNet:", unet_p)
    u = torch.load(unet_p, map_location="cpu")
    if not isinstance(u, dict):
        print("ERRO: unet.pth não é dict", file=sys.stderr); return 1
    save("unet_v15.safetensors", u)

    # 2) VAE sd-vae-ft-mse
    vae_p = os.path.join(args.src, "sd-vae/diffusion_pytorch_model.bin")
    print("carregando VAE:", vae_p)
    v = torch.load(vae_p, map_location="cpu")
    if not isinstance(v, dict):
        print("ERRO: vae .bin não é dict", file=sys.stderr); return 1
    save("sd_vae.safetensors", v)

    # 3) Whisper tiny — encoder + embed_positions (descarta decoder/proj)
    wh_p = os.path.join(args.src, "whisper/pytorch_model.bin")
    print("carregando Whisper:", wh_p)
    w = torch.load(wh_p, map_location="cpu")
    if not isinstance(w, dict):
        print("ERRO: whisper .bin não é dict", file=sys.stderr); return 1
    keep = {}
    for k, val in w.items():
        if k.startswith("model.encoder.") or k == "model.encoder.embed_positions.weight":
            keep[k] = val
    if not keep:
        print("ERRO: nenhuma chave model.encoder.* encontrada", file=sys.stderr); return 1
    print(f"whisper: mantendo {len(keep)} tensores de encoder de {len(w)} totais")
    save("whisper_tiny_enc.safetensors", keep)

    print("\nConversão concluída. Valide com:")
    print(f"  ./motor musetalk --stage 0 --home \"/mnt/hd1/dev-projetos 3/BlueBookStudio\"")
    return 0

if __name__ == "__main__":
    sys.exit(main())
