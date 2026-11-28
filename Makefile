CC      ?= cc
CFLAGS  ?= -O2 -std=c11 -Wall -Wextra -Isrc
LDFLAGS ?=
LDLIBS  ?= -lm -pthread

SRC := src/gov.c src/gguf.c src/store.c src/qkern.c src/http.c src/util.c src/safet.c src/talker.c src/talker17.c src/qwen35.c src/qwen35gen.c src/tok.c src/vctok.c src/voxcpm.c src/acestep.c src/minimax.c src/musetalk.c src/ming.c src/ming_tok.c src/ming_think.c src/spark.c src/main.c

OBJ := $(SRC:.c=.o)
# GPU (libtorch) — o OBJ += precisa vir ANTES do alvo motor (prereqs expandem na leitura)
TORCHROOT := /home/rafael/IA/venvs/qwen3-tts/lib/python3.12/site-packages/torch
ifneq ($(wildcard $(TORCHROOT)/lib/libtorch.so),)
OBJ += src/gpu.o
endif

motor: $(OBJ)
	$(CC) $(LDFLAGS) -o $@ $(OBJ) $(LDLIBS)

src/%.o: src/%.c src/motor.h $(wildcard src/*.inc)
	$(CC) $(CFLAGS) -pthread -c -o $@ $<

clean:
	rm -f $(OBJ) motor studio

.PHONY: clean

# Interface nativa (GTK4 + libadwaita). Fala com ./motor serve por HTTP.
GUI_PKGS := gtk4 libadwaita-1 libsoup-3.0 json-glib-1.0 gstreamer-1.0
GUI_CFLAGS := $(shell pkg-config --cflags $(GUI_PKGS))
GUI_LIBS   := $(shell pkg-config --libs $(GUI_PKGS))

studio: src/studio.c
	$(CC) -O2 -std=c11 -Wall -Wextra $(GUI_CFLAGS) -o $@ src/studio.c $(GUI_LIBS) -lm

.PHONY: studio

# CUDA
NVCC ?= /opt/cuda/bin/nvcc
CUDAFLAGS ?= -O2 -arch=sm_60
cu: src/cuda_conv.cu
	$(NVCC) $(CUDAFLAGS) -c src/cuda_conv.cu -o src/cuda_conv.o

TORCH=/home/rafael/.local/share/mise/installs/python/3.15.2/lib/python3.15/site-packages/torch
torchbridge: src/torch_bridge.cpp
	clang++ -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -I$(TORCH)/include -I$(TORCH)/include/torch/csrc/api/include src/torch_bridge.cpp -L$(TORCH)/lib -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -o src/torch_bridge_test -Wl,-rpath,$(TORCH)/lib

# ---- Backend GPU (libtorch cu124, GTX 1070) — opcional, fallback CPU ----
TORCHROOT := /home/rafael/IA/venvs/qwen3-tts/lib/python3.12/site-packages/torch
ifneq ($(wildcard $(TORCHROOT)/lib/libtorch.so),)
GPU_CFLAGS := -DHAVE_GPU -I/opt/cuda/include -I$(TORCHROOT)/include -I$(TORCHROOT)/include/torch/csrc/api/include
GPU_LDLIBS := $(TORCHROOT)/lib/libtorch.so $(TORCHROOT)/lib/libtorch_cpu.so $(TORCHROOT)/lib/libtorch_cuda.so $(TORCHROOT)/lib/libc10.so $(TORCHROOT)/lib/libc10_cuda.so -Wl,-rpath,$(TORCHROOT)/lib
LDLIBS += $(GPU_LDLIBS) -lstdc++
src/gpu.o: src/gpu.cpp src/gpu.h
	g++ -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 $(GPU_CFLAGS) -c -o $@ $<
endif
