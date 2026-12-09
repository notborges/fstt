# fstt: fast on-device speech-to-text for Apple Silicon Macs.
#
#   make              library, command-line tools and model converter
#   make model        download Cohere Transcribe 2 Nano and convert it to models/cohere-nano.q8.fstt
#   make llm-model    download S1-mini by Superwhisper and convert it to models/s1-mini.q8.fstt
#   make parakeet-110m / make parakeet-v3
#                     download NVIDIA Parakeet TDT 110M (English) or 0.6B v3 (25 languages) and convert it
#   make test         kernel tests, then the transcripts of all 28 reference clips
#   make test-parakeet  Parakeet transcripts against the reference, for each converted Parakeet model
#   make test-llm     tokenizer and cleanup output checks
#   make bench        latency, CPU and memory table (BENCH_ARGS="--quick --save")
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
MODEL   := models/cohere-nano.q8.fstt
LLM_MODEL := models/s1-mini.q8.fstt
PK_110M := models/parakeet-110m.q8.fstt
PK_V3   := models/parakeet-v3.q8.fstt

.PHONY: all lib model llm-model parakeet-110m parakeet-v3 test test-kernels test-llm test-parakeet bench examples clean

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

model: $(MODEL)
$(MODEL): | build/fstt-convert
	scripts/download-model.sh models/cohere-nano
	build/fstt-convert models/cohere-nano $@

llm-model: $(LLM_MODEL)
$(LLM_MODEL): | build/fstt-convert
	scripts/download-s1-mini.sh models/s1-mini
	build/fstt-convert models/s1-mini $@

parakeet-110m: $(PK_110M)
$(PK_110M): | build/fstt-convert
	scripts/download-parakeet.sh 110m models/parakeet-110m
	build/fstt-convert models/parakeet-110m/parakeet-tdt_ctc-110m.nemo $@

parakeet-v3: $(PK_V3)
$(PK_V3): | build/fstt-convert
	scripts/download-parakeet.sh v3 models/parakeet-v3
	build/fstt-convert models/parakeet-v3/parakeet-tdt-0.6b-v3.nemo $@

test-kernels: build/test_gemm
	build/test_gemm

test: test-kernels build/fstt
	@test -f $(MODEL) || { echo "$(MODEL) not found: run 'make model' first"; exit 1; }
	python3 tests/regress.py $(MODEL) 1
	python3 tests/regress.py $(MODEL) 8

test-llm: build/fstt-llm
	@test -f $(LLM_MODEL) || { echo "$(LLM_MODEL) not found: run 'make llm-model' first"; exit 1; }
	FSTT_LLM_BIN=build/fstt-llm FSTT_LLM_MODEL=$(LLM_MODEL) python3 tests/llm_regress.py

test-parakeet: build/fstt
	@test -d models/cohere-nano/tests/audio || { echo "the test clips come with 'make model'"; exit 1; }
	@test -f $(PK_110M) -o -f $(PK_V3) || { echo "no Parakeet model: run 'make parakeet-110m' or 'make parakeet-v3'"; exit 1; }
	@for m in parakeet-110m parakeet-v3; do \
		if [ -f models/$$m.q8.fstt ]; then for t in 1 8; do python3 tests/parakeet_regress.py models/$$m.q8.fstt $$m $$t || exit 1; done; fi; \
	done

bench: build/fstt
	python3 bench/bench.py $(BENCH_ARGS)

clean:
	rm -rf build
