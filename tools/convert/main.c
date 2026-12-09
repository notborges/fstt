/* fstt-convert: turn a Hugging Face checkpoint directory or a NeMo .nemo file into a .fstt model file.
 * Supports Cohere Transcribe 2 (cohere_asr_v2), NVIDIA Parakeet TDT and Qwen3 language models such as S1-mini. */
#include <stdio.h>
#include <string.h>

#include "convert.h"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s <model> <out.fstt> [--f32]\n"
                "  model      Hugging Face checkpoint directory with config.json and model.safetensors,\n"
                "             or a Parakeet TDT .nemo file\n"
                "  --f32      keep weights in float32 instead of int8 (reference builds)\n",
                argv[0]);
        return 1;
    }
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--f32")) as_f32 = 1;
        else die("unknown option %s", argv[i]);
    }
    const size_t n = strlen(argv[1]);
    if (n > 5 && !strcmp(argv[1] + n - 5, ".nemo")) return convert_parakeet(argv[1], argv[2]);
    jval *cfg = load_json(argv[1], "config.json");
    const char *type = json_str(json_get(cfg, "model_type"));
    if (type && !strcmp(type, "qwen3")) return convert_qwen3(argv[1], argv[2], cfg);
    if (type && !strcmp(type, "cohere_asr_v2")) return convert_cohere(argv[1], argv[2], cfg);
    die("unsupported model_type %s", type ? type : "(none)");
}
