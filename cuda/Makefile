# make            build every program with nvcc            (needs the CUDA toolkit)
# make emu        build them with g++ for the CPU emulator (needs no GPU and no toolkit)
# make check / make emu-check    build, run and verify
NVCC ?= nvcc
CXX  ?= g++
ARCH ?= native
PROGS := vadd matmul reduce transpose softmax histogram streams
GPU   := $(addprefix build/,$(PROGS)) build/gpujob
EMU   := $(addprefix build/emu/,$(PROGS)) build/emu/gpujob
NVFLAGS  := -O3 -std=c++17 -arch=$(ARCH) -lineinfo
EMUFLAGS := -O2 -std=c++17 -DCUDA_EMU -Wall -Wno-unknown-pragmas -Iemu

all: $(GPU)
emu: $(EMU)

build/gpujob: job/gpujob.cu common.h | build
	$(NVCC) $(NVFLAGS) $< -o $@
build/matmul: matmul.cu common.h | build
	$(NVCC) $(NVFLAGS) -DWITH_CUBLAS $< -o $@ -lcublas
build/%: %.cu common.h | build
	$(NVCC) $(NVFLAGS) $< -o $@
build/emu/gpujob: job/gpujob.cu common.h emu/cuda_runtime.h | build/emu
	$(CXX) $(EMUFLAGS) -x c++ $< -o $@
build/emu/%: %.cu common.h emu/cuda_runtime.h | build/emu
	$(CXX) $(EMUFLAGS) -x c++ $< -o $@
build build/emu:
	mkdir -p $@

check: all
	@set -e; for p in $(PROGS); do echo "== $$p"; ./build/$$p; done
emu-check: emu
	@set -e; for a in "vadd 5000" "matmul 100" "reduce 20000" "transpose 100" "softmax 4 700" "histogram 20000" "streams 10000 3"; do \
	  set -- $$a; p=$$1; shift; echo "== $$p"; ./build/emu/$$p "$$@"; done
clean:
	rm -rf build
.PHONY: all emu check emu-check clean
