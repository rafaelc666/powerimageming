#!/usr/bin/env python3
"""Oraculo externo do DiT do ACE-Step: roda o AceStepTransformer1DModel do
diffusers UMA vez com as mesmas entradas do motor C (x1, cond, contexto, t=1) e
grava o v previsto, para comparacao elemento a elemento.

Dispositivo: ORACLE_DEV=cpu|cuda (default cpu) e ORACLE_DTYPE=fp32|fp16|bf16
(default fp32). Em cuda com fp16 usa o venv .venv-cu124 (torch 2.6+cu124 tem
kernel para sm_61/GTX 1070); o torch do sistema nao tem. Os pesos sao fp32 no
safetensors mas so ocupam a VRAM durante o forward do seu modulo (o modelo vive
em `meta`), entao 10 GB de pesos passam por 8 GB de VRAM sem estourar.

Medido (DiT XL turbo, 50 latentes, 1 forward; sm_61/GTX 1070):
  CPU fp32 ocioso      fetch 0,6 s  compute 33,7 s  total 34,3 s
  CPU fp32 carregado   fetch 0,6 s  compute 112,7 s total 113,3 s
  CUDA fp32 paginavel  fetch 69,8 s compute 0,87 s  total 70,7 s  corr 1.000000
  CUDA fp32 fixado     fetch 24,8 s compute 0,87 s  total 32,8 s  corr 1.000000
  CUDA fp16            fetch 20,8 s compute ~0,8 s  total 21,6 s  rms NaN
O compute acelera 40-130x, mas o forward continua limitado por I/O: os pesos sao
lidos/materializados a cada forward. fp16 (metade do trafego) quebra com NaN em
`layers.0`; fp32 nao cabe residente na VRAM (8 GB).

Uso: python3 oracle_ref.py <dir_hf> <x1.f32> <cond.f32> <silence.f32> <saida.f32>
"""
import os
import sys, json, inspect, collections, time
import numpy as np
import torch
from safetensors import safe_open
from diffusers import AceStepTransformer1DModel

torch.set_grad_enabled(False)
torch.set_num_threads(6)
DEV = torch.device(os.environ.get("ORACLE_DEV", "cpu"))
DT = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16,
      "auto": torch.float32}[os.environ.get("ORACLE_DTYPE", "fp32")]
if DT is torch.bfloat16 and DEV.type == "cuda" and \
        torch.cuda.get_device_capability()[0] < 8:
    print("aviso: bf16 em sm_61 nao tem tensor core; use fp16")
LAT, C, CTX = 50, 64, 64
print("dispositivo: %s | dtype: %s" % (DEV, str(DT).replace("torch.", "")))

mdir, f_x1, f_cond, f_sil, f_out = sys.argv[1:6]

# ---- 1. modelo em meta (sem memoria) ----
raw = json.load(open(f"{mdir}/config.json"))
ok = set(inspect.signature(AceStepTransformer1DModel.__init__).parameters)
cfg = {k: v for k, v in raw.items() if k in ok}
with torch.device("meta"):
    model = AceStepTransformer1DModel(**cfg)
model.eval()

# ---- 2. mapa nome do checkpoint -> nome do diffusers ----
SUB = ((".self_attn.q_proj.", ".self_attn.to_q."),
       (".self_attn.k_proj.", ".self_attn.to_k."),
       (".self_attn.v_proj.", ".self_attn.to_v."),
       (".self_attn.o_proj.", ".self_attn.to_out.0."),
       (".self_attn.q_norm.", ".self_attn.norm_q."),
       (".self_attn.k_norm.", ".self_attn.norm_k."),
       (".cross_attn.q_proj.", ".cross_attn.to_q."),
       (".cross_attn.k_proj.", ".cross_attn.to_k."),
       (".cross_attn.v_proj.", ".cross_attn.to_v."),
       (".cross_attn.o_proj.", ".cross_attn.to_out.0."),
       (".cross_attn.q_norm.", ".cross_attn.norm_q."),
       (".cross_attn.k_norm.", ".cross_attn.norm_k."))


def to_hf(k):
    if k == "decoder.scale_shift_table":
        return "scale_shift_table"
    if k.startswith("decoder.time_embed_r."):
        return "time_embed_r." + k[len("decoder.time_embed_r."):]
    if k.startswith("decoder.time_embed."):
        return "time_embed." + k[len("decoder.time_embed."):]
    if k.startswith("decoder.proj_in.1."):
        return "proj_in_conv." + k[len("decoder.proj_in.1."):]
    if k.startswith("decoder.proj_out.1."):
        return "proj_out_conv." + k[len("decoder.proj_out.1."):]
    if k.startswith("decoder.norm_out."):
        return "norm_out." + k[len("decoder.norm_out."):]
    if k.startswith("decoder.condition_embedder."):
        return "condition_embedder." + k[len("decoder.condition_embedder."):]
    if k.startswith("decoder.layers."):
        k2 = k[len("decoder."):]
        for a, b in SUB:
            k2 = k2.replace(a, b)
        return k2
    return None


idx = json.load(open(f"{mdir}/model.safetensors.index.json"))
wmap = idx["weight_map"]
shards = {n: safe_open(f"{mdir}/{n}", framework="pt") for n in set(wmap.values())}

# ORACLE_MMAP=1 le por mmap+numpy em vez de safetensors.get_tensor: medido
# 4,7 GB em ~190 MB/s pelo get_tensor, contra GB/s no mmap sequencial.
# Medido e REPROVADO como caminho padrao (61 s e 110 s de fetch, contra 24,8 s do
# get_tensor + staging fixado): o mmap nao segura 4,7 GB de page cache com a
# maquina carregada e acaba relendo do disco. Fica disponivel para experimento.
USE_MMAP = os.environ.get("ORACLE_MMAP", "0") not in ("", "0")
_NP = {"F32": np.float32, "F16": np.float16, "BF16": None, "F64": np.float64,
       "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
       "U8": np.uint8, "BOOL": np.bool_}
_views = {}
if USE_MMAP:
    import mmap as _mm
    for n in set(wmap.values()):
        f = open(f"{mdir}/{n}", "rb")
        mm = _mm.mmap(f.fileno(), 0, access=_mm.ACCESS_READ)
        hlen = int.from_bytes(mm[:8], "little")
        hdr = json.loads(mm[8:8 + hlen])
        _views[n] = (mm, hdr, 8 + hlen)


def read_tensor(ck):
    if not USE_MMAP:
        return shards[wmap[ck]].get_tensor(ck)
    n = wmap[ck]
    mm, hdr, base = _views[n]
    meta = hdr[ck]
    dt = _NP[meta["dtype"]]
    if dt is None:                      # bf16 nao existe em numpy
        return shards[n].get_tensor(ck)
    o0, o1 = meta["data_offsets"]
    a = np.frombuffer(mm, dtype=dt, count=(o1 - o0) // np.dtype(dt).itemsize,
                      offset=base + o0).reshape(meta["shape"])
    # view direta (sem copia): o page cache do mmap alimenta o H2D. Copiar antes
    # aqui dobrava o trafego e foi medido como pior (61 s contra 25 do get_tensor).
    if a.flags.writeable:
        return torch.from_numpy(a)
    try:
        return torch.from_numpy(a)
    except ValueError:
        return torch.from_numpy(np.array(a, copy=True))
sd = model.state_dict()

by_mod = collections.defaultdict(list)   # prefixo do modulo -> [(param, chave_ckpt)]
unmapped, badshape = [], []
for ck in wmap:
    hk = to_hf(ck)
    if hk is None:
        unmapped.append(ck)
        continue
    if hk not in sd:
        unmapped.append(ck)
        continue
    prefix, pname = (hk.rsplit(".", 1) if ("." in hk) else ("", hk))
    by_mod[prefix].append((pname, ck))
    want = tuple(sd[hk].shape)
    got = tuple(shards[wmap[ck]].get_slice(ck).get_shape())
    if want != got:
        badshape.append((ck, got, want))
print("mapeadas: %d/%d  sem destino: %d  forma errada: %d"
      % (sum(len(v) for v in by_mod.values()), len(wmap), len(unmapped), len(badshape)))
if unmapped:
    print("  ex:", unmapped[:3])
if badshape:
    print("  ex:", badshape[:3])
assert not badshape
mods = dict(model.named_modules())
assert all(p in mods for p in by_mod), [p for p in by_mod if p not in mods][:3]


STAT = {"fetch": 0.0, "n": 0}
# ORACLE_PIN=0 desliga o staging fixado (default: ligado em cuda). Medido: fetch
# 24,8 s contra 39,4-69,8 s com copia paginavel; corr 1.000000 nos dois. A drenagem
# periodica (a cada 16 modulos) e obrigatoria, senao a CPU adianta a GPU e a VRAM
# enche (OOM com 6,5 GB).
PINNED = os.environ.get("ORACLE_PIN", "1") not in ("", "0") and DEV.type == "cuda"


def to_dev(t):
    """H2D por staging fixado: pagina comum copia a ~120 MB/s, fixada a GB/s."""
    src = t.to(DT).contiguous()
    if not PINNED:
        return src.to(DEV)
    p = torch.empty_like(src, pin_memory=True)
    p.copy_(src)
    return p.to(DEV, non_blocking=True)


def fetch(prefix):
    t0 = time.time()
    mod = model.get_submodule(prefix) if prefix else model
    for pname, ck in by_mod[prefix]:
        t = to_dev(read_tensor(ck))
        setattr(mod, pname, torch.nn.Parameter(t, requires_grad=False))
    if DEV.type == "cuda" and (not PINNED or STAT["n"] % 16 == 0):
        # copia assincrona precisa de drenagem periodica, senao a CPU adianta e
        # os modulos ficam vivos na VRAM (medido: OOM com 6,5 GB).
        torch.cuda.synchronize()
    STAT["fetch"] += time.time() - t0
    STAT["n"] += 1


CACHE = os.environ.get("ORACLE_CACHE", "0") not in ("", "0")


def drop(prefix):
    if CACHE:            # pesos ficam residentes no dispositivo (precisa caber)
        return
    mod = model.get_submodule(prefix) if prefix else model
    for pname, _ in by_mod[prefix]:
        setattr(mod, pname, torch.nn.Parameter(torch.empty(0, device="meta"),
                                               requires_grad=False))


NAK = {"done": False}


def _finite(v):
    return not (torch.is_tensor(v) and v.is_floating_point()
                and not torch.isfinite(v).all())


def post(mod, args, out, pre=None):
    if os.environ.get("ORACLE_NANDBG") and not NAK["done"]:
        vals = out if isinstance(out, (tuple, list)) else (out,)
        for v in vals:
            if not _finite(v):
                print("primeiro NaN/inf em: %r  dtype=%s" % (pre, v.dtype))
                NAK["done"] = True
                break
    drop(pre)


def nan_hook(name):
    """Checa saida E entradas de todo modulo (inclusive os sem peso), para
    localizar NaN que nasce em op elementwise e nao no modulo em si."""
    def h(mod, args, out):
        if NAK["done"]:
            return
        for a in args:
            if isinstance(a, (tuple, list)):
                a = a[0] if a else None
            if a is not None and not _finite(a):
                print("entrada NaN/inf em: %r  dtype=%s" % (name, a.dtype))
                NAK["done"] = True
                return
        vals = out if isinstance(out, (tuple, list)) else (out,)
        for v in vals:
            if v is not None and not _finite(v):
                print("saida NaN/inf em: %r  tipo=%s dtype=%s" %
                      (name, type(mod).__name__, getattr(v, "dtype", "?")))
                NAK["done"] = True
                return
    return h


for p in by_mod:
    m = model.get_submodule(p) if p else model
    m.register_forward_pre_hook(lambda mod, a, pre=p: fetch(pre))
    m.register_forward_hook(lambda mod, a, o, pre=p: post(mod, a, o, pre))

if os.environ.get("ORACLE_NANDBG"):
    for _n, _m in model.named_modules():
        _m.register_forward_hook(nan_hook(_n))

# ---- 3. entradas identicas as do motor ----
x1 = np.fromfile(f_x1, "<f4").reshape(1, LAT, C).astype(np.float32)
sil = np.fromfile(f_sil, "<f4").reshape(-1, C)[:LAT].astype(np.float32)
ctx = np.concatenate([sil, np.ones((LAT, CTX), np.float32)], axis=1)[None]
cond = np.fromfile(f_cond, "<f4")
E = cfg["hidden_size"] if "encoder_hidden_size" not in cfg else cfg["encoder_hidden_size"]
Lc = cond.size // E
cond = cond.reshape(1, Lc, E).astype(np.float32)
print("entradas: x1=%s cond=%s ctx=%s" % (x1.shape, cond.shape, ctx.shape))

def k(x):
    return torch.from_numpy(x).to(DEV, DT)


t = torch.tensor([1.0], dtype=DT, device=DEV)
AMP = os.environ.get("ORACLE_DTYPE", "") == "auto"
if DEV.type == "cuda":
    torch.cuda.synchronize()
t0 = time.time()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
    out = model(hidden_states=k(x1), timestep=t, timestep_r=t,
                encoder_hidden_states=k(cond),
                context_latents=k(ctx), return_dict=False)
if DEV.type == "cuda":
    torch.cuda.synchronize()
dt = time.time() - t0
v = out[0].float().cpu().numpy().reshape(LAT, C)
v.astype(np.float32).tofile(f_out)
if DEV.type == "cuda":
    print("vram no pico: %.0f MB | pesos residentes: %s"
          % (torch.cuda.max_memory_allocated() / 1e6, "sim" if CACHE else "nao"))
print("v_ref: rms=%.4f | forward %.3f s (fetch %.1f s em %d modulos) -> %s"
      % (np.sqrt((v * v).mean()), dt, STAT["fetch"], STAT["n"], f_out))
