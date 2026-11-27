#!/usr/bin/env python3
"""Metricas objetivas de um wav para julgar se ha fala plausivel.

Uso: python3 audio_check.py <arquivo.wav> [rotulo]

Imprime duracao, rms, pico, flatness espectral media e por faixa, centroide
espectral (media/desvio), modulacao de envelope e taxa de silencio. Nao julga
inteligibilidade: julga se o sinal tem a *forma* de fala (energia modulada,
espectro nao plano, centroide variavel) em vez de ruido ou tom constante.
"""
import sys
import wave
import numpy as np

path = sys.argv[1]
rotulo = sys.argv[2] if len(sys.argv) > 2 else path

with wave.open(path, "rb") as w:
    sr, nch, sw, n = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
    raw = w.readframes(n)
if sw == 2:
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
elif sw == 4:
    x = np.frombuffer(raw, "<i4").astype(np.float32) / 2147483648.0
else:
    raise SystemExit("sample width nao suportado: %d" % sw)
if nch > 1:
    x = x.reshape(-1, nch).mean(axis=1)

dur = x.size / sr
rms = float(np.sqrt((x ** 2).mean()))
peak = float(np.abs(x).max())
clip = float((np.abs(x) > 0.999).mean())

# quadros de 25 ms, salto 10 ms
fl, hop = int(0.025 * sr), int(0.010 * sr)
nf = 1 + (x.size - fl) // hop if x.size > fl else 0
if nf < 4:
    print("%-22s %.3f s  amostras insuficientes" % (rotulo, dur))
    raise SystemExit(0)

win = np.hanning(fl)
fr = np.lib.stride_tricks.sliding_window_view(x, fl)[::hop][:nf] * win
mag = np.abs(np.fft.rfft(fr, axis=1)) + 1e-12
freqs = np.fft.rfftfreq(fl, 1.0 / sr)

flat = float(np.exp(np.log(mag).mean(axis=1)).mean() / mag.mean(axis=1).mean() if False else
             np.mean(np.exp(np.log(mag).mean(axis=1)) / mag.mean(axis=1)))
cent = (mag * freqs).sum(axis=1) / mag.sum(axis=1)
env = np.sqrt((fr ** 2).mean(axis=1))
env_db = 20 * np.log10(env + 1e-9)
ativo = env_db > (env_db.max() - 40)
sil = 1.0 - float(ativo.mean())
mod = float(np.std(env_db[ativo])) if ativo.any() else 0.0

# faixas: proporcao de energia por banda
tot = mag.sum()
bands = [(0, 300), (300, 1000), (1000, 4000), (4000, 8000), (8000, sr / 2)]
prop = []
for lo, hi in bands:
    m = (freqs >= lo) & (freqs < hi)
    prop.append(100.0 * mag[:, m].sum() / tot)

print("%-22s sr=%d ch=%d dur=%.3f s rms=%.4f pico=%.3f clip=%.1e%%" %
      (rotulo, sr, nch, dur, rms, peak, 100 * clip))
print("  flatness=%.4f (1=ruido, <0.2 tonal/fala)  centroide=%.0f+-%.0f Hz  "
      "modulacao=%.1f dB  silencio=%.0f%%" % (flat, cent.mean(), cent.std(), mod, 100 * sil))
print("  energia por banda: <300 %.1f%% | 300-1k %.1f%% | 1-4k %.1f%% | 4-8k %.1f%% | >8k %.1f%%"
      % tuple(prop))
