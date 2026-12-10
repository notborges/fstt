# fstt: fast on-device speech-to-text for Apple Silicon Macs.
#
#   make              library, command-line tools and model converter
#   make cohere-nano  download Cohere Transcribe 2 Nano (14 languages) and convert it to models/cohere-nano.q8.fstt
#   make parakeet-110m, make parakeet-v3
#                     download NVIDIA Parakeet TDT 110M (English) or 0.6B v3 (25 languages) and convert it
#   make s1-mini      download S1-mini by Superwhisper (transcript cleanup) and convert it to models/s1-mini.q8.fstt
#   make test         kernel tests, then the checks of every model already converted
#   make test-cohere, make test-parakeet, make test-s1-mini
#                     the checks of one model family
#   make bench        latency, CPU and memory table on the reference clips (BENCH_ARGS="--quick --save")
#   make SME=0        build without SME2 code (run `make clean` first)

CC      ?= cc
CFLAGS  ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers
CFLAGS  += -ffp-contract=off -DACCELERATE_NEW_LAPACK -Isrc/include -Isrc/core -Isrc/stt
LDLIBS  := -framework Accelerate -lpthread -lm
SME     ?= 1
ifeq ($(SME),0)
CFLAGS  += -DFSTT_NO_SME
endif

LIB_SRC := $(wildcard src/core/*.c src/stt/*.c src/stt/*/*.c src/llm/*.c)
LIB_OBJ := $(LIB_SRC:src/%.c=build/obj/%.o)
HDRS    := $(wildcard src/include/*.h src/core/*.h src/stt/*.h src/stt/*/*.h src/llm/*.h)
COHERE  := models/cohere-nano.q8.fstt
PK_110M := models/parakeet-110m.q8.fstt
PK_V3   := models/parakeet-v3.q8.fstt
S1_MINI := models/s1-mini.q8.fstt
CLIPS   := models/cohere-nano/tests/samples.json

.PHONY: all lib cohere-nano parakeet-110m parakeet-v3 s1-mini test-clips test test-kernels test-cohere test-parakeet \
	test-s1-mini bench examples clean

all: build/libfstt.a build/fstt build/fstt-llm build/fstt-convert

lib: build/libfstt.a

build/obj/%.o: src/%.c $(HDRS)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

build/libfstt.a: $(LIB_OBJ)
	rm -f $@ && ar rcs $@ $^

build/fstt: cli/fstt.c build/libfstt.a
	$(CC) $(CFLAGS) -o $@ $< build/libfstt.a $(LDLIBS)

build/fstt-llm: cli/fstt_llm.c build/libfstt.a
	$(CC) $(CFLAGS) -o $@ $< build/libfstt.a $(LDLIBS)

build/fstt-convert: $(wildcard tools/convert/*.c tools/convert/*.h) src/core/format.h
	@mkdir -p build
	$(CC) -O2 -std=gnu11 -Wall -Isrc/core -o $@ $(wildcard tools/convert/*.c) -lm

build/test_gemm: tests/test_gemm.c build/obj/core/kernels.o build/obj/core/kernels_sme.o
	$(CC) $(CFLAGS) -o $@ $^ -lm

build/minimal: examples/minimal.c build/libfstt.a
	$(CC) $(CFLAGS) -o $@ $< build/libfstt.a $(LDLIBS)

examples: build/minimal

cohere-nano: $(COHERE)
$(COHERE): | build/fstt-convert
	scripts/download-cohere.sh models/cohere-nano
	build/fstt-convert models/cohere-nano $@

parakeet-110m: $(PK_110M)
$(PK_110M): | build/fstt-convert
	scripts/download-parakeet.sh 110m models/parakeet-110m
	build/fstt-convert models/parakeet-110m/parakeet-tdt_ctc-110m.nemo $@

parakeet-v3: $(PK_V3)
$(PK_V3): | build/fstt-convert
	scripts/download-parakeet.sh v3 models/parakeet-v3
	build/fstt-convert models/parakeet-v3/parakeet-tdt-0.6b-v3.nemo $@

s1-mini: $(S1_MINI)
$(S1_MINI): | build/fstt-convert
	scripts/download-s1-mini.sh models/s1-mini
	build/fstt-convert models/s1-mini $@

# 28 reference clips (15 MB) shipped with Cohere Transcribe; the speech tests of every model use them
test-clips: $(CLIPS)
$(CLIPS):
	scripts/download-cohere.sh models/cohere-nano --clips-only

test-kernels: build/test_gemm
	build/test_gemm

test: test-kernels
	@ran=0; \
	if [ -f $(COHERE) ]; then $(MAKE) --no-print-directory test-cohere || exit 1; ran=1; fi; \
	if [ -f $(PK_110M) -o -f $(PK_V3) ]; then $(MAKE) --no-print-directory test-parakeet || exit 1; ran=1; fi; \
	if [ -f $(S1_MINI) ]; then $(MAKE) --no-print-directory test-s1-mini || exit 1; ran=1; fi; \
	[ $$ran = 1 ] || echo "no converted model in models/: only the kernel tests ran"

test-cohere: build/fstt $(CLIPS)
	@test -f $(COHERE) || { echo "$(COHERE) not found: run 'make cohere-nano' first"; exit 1; }
	python3 tests/regress.py $(COHERE) 1
	python3 tests/regress.py $(COHERE) 8
	python3 tests/long_audio.py $(COHERE)
	python3 tests/vocab.py $(COHERE)

test-parakeet: build/fstt $(CLIPS)
	@test -f $(PK_110M) -o -f $(PK_V3) || { echo "no Parakeet model: run 'make parakeet-110m' or 'make parakeet-v3'"; exit 1; }
	@for m in parakeet-110m parakeet-v3; do \
		if [ -f models/$$m.q8.fstt ]; then \
			for t in 1 8; do python3 tests/parakeet_regress.py models/$$m.q8.fstt $$m $$t || exit 1; done; \
			python3 tests/long_audio.py models/$$m.q8.fstt || exit 1; \
			python3 tests/vocab.py models/$$m.q8.fstt || exit 1; \
		fi; \
	done

test-s1-mini: build/fstt-llm
	@test -f $(S1_MINI) || { echo "$(S1_MINI) not found: run 'make s1-mini' first"; exit 1; }
	FSTT_LLM_BIN=build/fstt-llm FSTT_LLM_MODEL=$(S1_MINI) python3 tests/llm_regress.py

bench: build/fstt $(CLIPS)
	python3 bench/bench.py $(BENCH_ARGS)

clean:
	rm -rf build
