/* fstt-convert: turn a Hugging Face checkpoint directory into a .fstt model file.
 * Supports Cohere Transcribe 2 (cohere_asr_v2) and Qwen3 language models such as S1-mini. */
#include <stdio.h>
#include <string.h>

#include "convert.h"

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr,
                "usage: %s <model_dir> <out.fstt> [--f32]\n"
                "  model_dir  Hugging Face checkpoint with config.json and model.safetensors\n"
                "  --f32      keep weights in float32 instead of int8 (reference builds)\n",
                argv[0]);
        return 1;
    }
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "--f32")) as_f32 = 1;
        else die("unknown option %s", argv[i]);
    }
    jval *cfg = load_json(argv[1], "config.json");
    const char *type = json_str(json_get(cfg, "model_type"));
    if (type && !strcmp(type, "qwen3")) return convert_qwen3(argv[1], argv[2], cfg);
    if (type && !strcmp(type, "cohere_asr_v2")) return convert_cohere(argv[1], argv[2], cfg);
    die("unsupported model_type %s", type ? type : "(none)");
}
