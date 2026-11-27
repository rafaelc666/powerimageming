#!/usr/bin/env python3
"""Oraculo da TRAJETORIA do ACE-Step: roda o DiT do diffusers nos 8 passos do
schedule turbo (shift=3) com as MESMAS entradas do motor C (x1, cond, silence
dumpados), e compara o x de cada passo contra os .s1..s8 do motor.

Objetivo: isolar o bug. O DiT ja' bate com o motor em t=1 (corr 0.968); aqui
verificamos se bate em TODOS os t do schedule. Se a trajetoria da referencia
casar com a do motor (passo a passo) -> o DiT e o Euler do motor estao certos, e
o "audio sem ritmo" vem da COND (encoders C) ou do VAE. Se divergir em algum
passo -> o bug e' no DiT (t!=1) ou no Euler do motor.

Uso: ORACLE_DEV=cpu python3 oracle_traj.py <dir_hf> <x1.f32> <cond.f32> <silence.f32> <motor_s_base> <out_base>
       dir_hf          = .../xl-turbo-hf (tem config.json + .index.json)
       x1.f32 cond.f32 silence.f32 = dumps do motor (AC_DUMP)
       motor_s_base    = base dos .sN do motor (ex.: /tmp/acedump -> .s1..s8)
       out_base        = onde gravar /tmp/acediag/ref.s1..s8, ref.x0
"""
import os, sys, json, inspect, collections, time
import numpy as np
import torch
from safetensors import safe_open
from diffusers import AceStepTransformer1DModel

torch.set_grad_enabled(False)
torch.set_num_threads(6)
DEV = torch.device(os.environ.get("ORACLE_DEV", "cpu"))
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
      "auto": torch.float32}[os.environ.get("ORACLE_DTYPE", "fp32")]
LAT, C, CTX = 50, 64, 64
print("trajetoria: %s | %s" % (DEV, str(DT).replace("torch.", "")))

mdir, f_x1, f_cond, f_sil, s_base, out_base = sys.argv[1:7]

# ---- 1. modelo em meta (copia do oracle_ref.py) ----
raw = json.load(open(f"{mdir}/config.json"))
ok = set(inspect.signature(AceStepTransformer1DModel.__init__).parameters)
cfg = {k: v for k, v in raw.items() if k in ok}
with torch.device("meta"):
    model = AceStepTransformer1DModel(**cfg)
model.eval()

SUB = ((".self_attn.q_proj.", ".self_attn.to_q."), (".self_attn.k_proj.", ".self_attn.to_k."),
       (".self_attn.v_proj.", ".self_attn.to_v."), (".self_attn.o_proj.", ".self_attn.to_out.0."),
       (".self_attn.q_norm.", ".self_attn.norm_q."), (".self_attn.k_norm.", ".self_attn.norm_k."),
       (".cross_attn.q_proj.", ".cross_attn.to_q."), (".cross_attn.k_proj.", ".cross_attn.to_k."),
       (".cross_attn.v_proj.", ".cross_attn.to_v."), (".cross_attn.o_proj.", ".cross_attn.to_out.0."),
       (".cross_attn.q_norm.", ".cross_attn.norm_q."), (".cross_attn.k_norm.", ".cross_attn.norm_k."))

def to_hf(k):
    if k == "decoder.scale_shift_table": return "scale_shift_table"
    if k.startswith("decoder.time_embed_r."): return "time_embed_r." + k[len("decoder.time_embed_r."):]
    if k.startswith("decoder.time_embed."): return "time_embed." + k[len("decoder.time_embed."):]
    if k.startswith("decoder.proj_in.1."): return "proj_in_conv." + k[len("decoder.proj_in.1."):]
    if k.startswith("decoder.proj_out.1."): return "proj_out_conv." + k[len("decoder.proj_out.1."):]
    if k.startswith("decoder.norm_out."): return "norm_out." + k[len("decoder.norm_out."):]
    if k.startswith("decoder.condition_embedder."): return "condition_embedder." + k[len("decoder.condition_embedder."):]
    if k.startswith("decoder.layers."):
        k2 = k[len("decoder."):]
        for a, b in SUB: k2 = k2.replace(a, b)
        return k2
    return None

idx = json.load(open(f"{mdir}/model.safetensors.index.json"))
wmap = idx["weight_map"]
shards = {n: safe_open(f"{mdir}/{n}", framework="pt") for n in set(wmap.values())}

def read_tensor(ck): return shards[wmap[ck]].get_tensor(ck)

sd = model.state_dict()
by_mod = collections.defaultdict(list)
unmapped = []
for ck in wmap:
    hk = to_hf(ck)
    if hk is None or hk not in sd: unmapped.append(ck); continue
    prefix, pname = (hk.rsplit(".", 1) if "." in hk else ("", hk))
    by_mod[prefix].append((pname, ck))
print("mapeadas: %d/%d  sem destino: %d" % (sum(len(v) for v in by_mod.values()), len(wmap), len(unmapped)))

STAT = {"fetch": 0.0, "n": 0}
def to_dev(t): return t.to(DT).contiguous().to(DEV)
def fetch(prefix):
    t0 = time.time()
    mod = model.get_submodule(prefix) if prefix else model
    for pname, ck in by_mod[prefix]:
        setattr(mod, pname, torch.nn.Parameter(to_dev(read_tensor(ck)), requires_grad=False))
    STAT["fetch"] += time.time() - t0; STAT["n"] += 1
def drop(prefix):
    mod = model.get_submodule(prefix) if prefix else model
    for pname, _ in by_mod[prefix]:
        setattr(mod, pname, torch.nn.Parameter(torch.empty(0, device="meta"), requires_grad=False))
for p in by_mod:
    m = model.get_submodule(p) if p else model
    m.register_forward_pre_hook(lambda mod, a, pre=p: fetch(pre))
    m.register_forward_hook(lambda mod, a, o, pre=p: drop(pre))

# ---- 2. entradas identicas as do motor ----
x1 = np.fromfile(f_x1, "<f4").reshape(1, LAT, C).astype(np.float32)
sil = np.fromfile(f_sil, "<f4").reshape(-1, C)[:LAT].astype(np.float32)
ctx = np.concatenate([sil, np.ones((LAT, CTX), np.float32)], axis=1)[None]
cond = np.fromfile(f_cond, "<f4")
E = cfg["hidden_size"] if "encoder_hidden_size" not in cfg else cfg["encoder_hidden_size"]
Lc = cond.size // E
cond = cond.reshape(1, Lc, E).astype(np.float32)
print("entradas: x1=%s cond=%s ctx=%s (E=%d, Lc=%d)" % (x1.shape, cond.shape, ctx.shape, E, Lc))

def k(x): return torch.from_numpy(x).to(DEV, DT)

# ---- 3. schedule turbo shift=3 (igual ao motor: AC_TS + terminal 0) ----
TS = [1.0, 0.9545454545454546, 0.9, 0.8333333333333334, 0.75,
      0.6428571428571429, 0.5, 0.3, 0.0]
print("schedule (shift=3, 8 passos):", ["%.4f" % t for t in TS])

os.makedirs(os.path.dirname(out_base), exist_ok=True) if os.path.dirname(out_base) else None
x = k(x1)
ref_steps = []
t0 = time.time()
with torch.no_grad():
    for i in range(8):
        ti, tn = TS[i], TS[i + 1]
        tt = torch.tensor([ti], dtype=DT, device=DEV)
        out = model(hidden_states=x, timestep=tt, timestep_r=tt,
                    encoder_hidden_states=k(cond), context_latents=k(ctx),
                    return_dict=False)
        v = out[0]                                   # velocidade prevista (1,50,64)
        x = x + (tn - ti) * v                        # Euler: x_{t-dt} = x + (t_next-t)*v
        xn = x.float().cpu().numpy().reshape(LAT, C)
        ref_steps.append(xn)
        xn.astype(np.float32).tofile(out_base + ".s%d" % (i + 1))
        print("  passo %d/8  t=%.4f->%.4f  rms(x)=%.4f  rms(v)=%.4f" %
              (i + 1, ti, tn, np.sqrt((xn * xn).mean()),
               float(np.sqrt((v.float().cpu().numpy() ** 2).mean()))))
dt = time.time() - t0
x0 = ref_steps[-1]
x0.astype(np.float32).tofile(out_base + ".x0")
print("trajetoria: %.1f s (fetch %.1f s, %d modulos)" % (dt, STAT["fetch"], STAT["n"]))

# ---- 4. comparacao passo a passo com o motor ----
def corr(a, b):
    a = a.ravel(); b = b.ravel()
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0

def ac1(m):  # autocorrelacao temporal lag-1 por canal, media (estrutura ritmica)
    # m: (LAT=50, C=64); para cada canal, corr(m[:,c], shift 1)
    s = 0.0
    for c in range(m.shape[1]):
        s += corr(m[:-1, c], m[1:, c])
    return s / m.shape[1]

print("\n=== comparacao referencia(diffusers) vs motor(C) por passo ===")
print("passo | rms_ref  rms_motor |  corr(x_ref,x_motor) | ac1_ref ac1_motor")
for i in range(8):
    ref = ref_steps[i]
    mot = np.fromfile("%s.s%d" % (s_base, i + 1), "<f4").reshape(LAT, C)
    print("  %d   | %.4f   %.4f   | %++.4f              | %+.3f   %+.3f" %
          (i + 1, np.sqrt((ref * ref).mean()), np.sqrt((mot * mot).mean()),
           corr(ref, mot), ac1(ref), ac1(mot)))

# x0 final
mot_x0 = np.fromfile(s_base, "<f4").reshape(LAT, C)  # latente final do motor
print("\nx0 final:  ref rms=%.4f ac1=%+.3f | motor rms=%.4f ac1=%+.3f | corr=%+.4f" %
      (np.sqrt((x0 * x0).mean()), ac1(x0),
       np.sqrt((mot_x0 * mot_x0).mean()), ac1(mot_x0), corr(x0, mot_x0)))
print("(ac1 alto = estrutura temporal/pulso; ac1~0 = ruido)")
