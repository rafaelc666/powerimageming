#!/usr/bin/env python3
"""Gera a MESMA frase com o VoxCPM2 de referencia (pacote voxcpm) para comparar
com o motor C. Usa os pesos locais completos (model.safetensors) e roda na GPU.

Uso: voxcpm_ref.py <dir_modelo> <texto> <saida.wav> [device]
"""
import sys
import inspect
import numpy as np
import soundfile as sf
from voxcpm import VoxCPM

dir_modelo, texto, saida = sys.argv[1:4]
device = sys.argv[4] if len(sys.argv) > 4 else "cuda"

print("from_pretrained:", inspect.signature(VoxCPM.from_pretrained))
try:
    modelo = VoxCPM.from_pretrained(dir_modelo, device=device)
except TypeError:
    modelo = VoxCPM.from_pretrained(dir_modelo)

wav = modelo.generate(text=texto, cfg_value=2.0, inference_timesteps=10)
wav = np.asarray(wav, dtype=np.float32).reshape(-1)
sr = int(getattr(modelo, "sample_rate", 16000) or 16000)
sf.write(saida, wav, sr)
print("ref: %d amostras (%.3f s) @ %d Hz  rms=%.4f  pico=%.3f -> %s"
      % (wav.size, wav.size / sr, sr, np.sqrt((wav ** 2).mean()),
         float(np.abs(wav).max()), saida))
