#!/usr/bin/env python3
"""Decodifica latentes com o AutoencoderOobleck do diffusers (48 kHz, stereo) e
grava L||R em float32, para comparacao amostra a amostra com o motor C.

Uso: python3 vae_ref.py <dir_vae> <latente.f32> <saida.f32> [rotulo]
     (latente em [T, 64] float32, como o AC_DUMP grava)
"""
import sys
import numpy as np
import torch
from diffusers import AutoencoderOobleck

torch.set_grad_enabled(False)
dir_vae, f_z, f_out = sys.argv[1:4]

vae = AutoencoderOobleck.from_pretrained(dir_vae)
vae.eval()

z = np.fromfile(f_z, "<f4")
T = z.size // 64
z = z.reshape(T, 64).T[None]            # [1, 64, T]
with torch.no_grad():
    a = vae.decode(torch.from_numpy(z.astype(np.float32))).sample.numpy()
L = a[0, 0].astype(np.float32)
R = a[0, 1].astype(np.float32)
np.concatenate([L, R]).tofile(f_out)
print("ref: %d amostras (%.3f s)  rmsL=%.6f  picoL=%.6f -> %s"
      % (L.size, L.size / 48000.0, np.sqrt((L ** 2).mean()), np.abs(L).max(), f_out))
