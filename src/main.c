/*
 * main.c - TinyLlama Inference Benchmark
 *
 * Entry point for running inference with Serial, OpenMP, and CUDA attention.
 * Supports single-mode runs and full benchmark comparison.
 *
 * Usage:
 *   ./tinyllama -m <model.bin> -t <tokenizer.bin> -p <prompt> [options]
 *
 * Options:
 *   -m <path>     Path to model.bin (required)
 *   -t <path>     Path to tokenizer.bin (required)
 *   -p <prompt>   Input prompt (default: "Once upon a time")
 *   -n <int>      Number of tokens to generate (default: 128)
 *   -a <mode>     Attention mode: serial, openmp, cuda, benchmark (default: benchmark)
 *   -T <float>    Temperature for sampling (default: 1.0, 0.0 = greedy)
 *   -P <float>    Top-p nucleus sampling (default: 0.9)
 *   -s <int>      Random seed (default: 0 = time-based)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "model.h"
#include "tokenizer.h"
#include "transformer.h"
#include "attention.h"
#include "utils.h"

/* ---- Attention function dispatch ---- */

attention_fn get_attention_fn(AttentionMode mode) {
    switch (mode) {
        case ATTENTION_SERIAL: return attention_serial;
#ifdef USE_OPENMP
        case ATTENTION_OPENMP: return attention_openmp;
#endif
#ifdef USE_CUDA
        case ATTENTION_CUDA:   return attention_cuda;
#endif
        default:
            fprintf(stderr, "Error: Invalid attention mode %d\n", mode);
            exit(EXIT_FAILURE);
    }
}

/* ---- Inference Runner ---- */

typedef struct {
    double total_time_ms;
    double attention_time_ms;
    double tokens_per_sec;
    int tokens_generated;
} BenchmarkResult;

/*
 * run_attention_stress_test
 *
 * Micro-benchmark to isolate the attention layer and measure raw throughput
 * at high sequence lengths. Circumvents the matmul bottleneck.
 */
static void run_attention_stress_test(Transformer *transformer) {
    Config *p = &transformer->config;
    RunState *s = &transformer->state;
    
    int pos = p->max_seq_len - 10;
    if (pos < 0) pos = 0;
    int iterations = 1000;
    int layer = 0;

    printf("=== ATTENTION STRESS TEST ===\n");
    printf("Simulating sequence length (pos) = %d\n", pos);
    printf("Iterations per method = %d\n\n", iterations);

    /* Initialize buffers with random values to prevent optimizations */
    int dim = p->dim;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    for (int i = 0; i < dim; i++) {
        s->q[i] = (float)rand() / RAND_MAX;
    }
    
    long loff = (long)layer * p->max_seq_len * kv_dim;
    for (int t = 0; t <= pos; t++) {
        for (int i = 0; i < kv_dim; i++) {
            s->key_cache[loff + t * kv_dim + i] = (float)rand() / RAND_MAX;
            s->value_cache[loff + t * kv_dim + i] = (float)rand() / RAND_MAX;
        }
    }

    /* Arrays to store results */
    double avg_times[10];
    char method_names[10][64];
    int num_methods = 0;

#ifdef USE_CUDA
    attention_cuda_init(p);
#endif

    /* 1. Serial */
    printf("Running Serial...\n");
    snprintf(method_names[num_methods], 64, "Serial");
    double start = get_time_ms();
    for (int i = 0; i < iterations; i++) {
        attention_serial(s, p, layer, pos);
    }
    avg_times[num_methods] = (get_time_ms() - start) / iterations;
    num_methods++;

#ifdef USE_OPENMP
    int thread_counts[] = {1, 2, 4, 8, 12};
    int num_tcs = sizeof(thread_counts) / sizeof(thread_counts[0]);
    for (int t = 0; t < num_tcs; t++) {
        int tc = thread_counts[t];
        printf("Running OpenMP (%dT)...\n", tc);
        attention_openmp_set_threads(tc);
        start = get_time_ms();
        for (int i = 0; i < iterations; i++) {
            attention_openmp(s, p, layer, pos);
        }
        snprintf(method_names[num_methods], 64, "OpenMP (%dT)", tc);
        avg_times[num_methods] = (get_time_ms() - start) / iterations;
        num_methods++;
    }
#endif

#ifdef USE_CUDA
    printf("Running CUDA...\n");
    start = get_time_ms();
    for (int i = 0; i < iterations; i++) {
        attention_cuda(s, p, layer, pos);
    }
    snprintf(method_names[num_methods], 64, "CUDA");
    avg_times[num_methods] = (get_time_ms() - start) / iterations;
    num_methods++;
#endif

    /* Print Table */
    printf("\n╔══════════════════════════════════════════════════════╗\n");
    printf("║           ATTENTION STRESS TEST RESULTS              ║\n");
    printf("╠════════════════╦════════════════╦════════════════════╣\n");
    printf("║ Method         ║ Avg Time/Call  ║ Speedup            ║\n");
    printf("╠════════════════╬════════════════╬════════════════════╣\n");

    double baseline = avg_times[0];
    for (int i = 0; i < num_methods; i++) {
        double speedup = baseline / avg_times[i];
        printf("║ %-14s ║ %9.3f ms   ║ %9.2fx         ║\n", 
               method_names[i], avg_times[i], speedup);
    }
    printf("╚════════════════╩════════════════╩════════════════════╝\n\n");

#ifdef USE_CUDA
    attention_cuda_free();
#endif
}

/*
 * run_inference - Generate tokens and measure performance
 *
 * Generates text from the prompt, optionally printing output,
 * and records timing statistics.
 */
static BenchmarkResult run_inference(
    Transformer *transformer,
    Tokenizer *tokenizer,
    const char *prompt,
    int steps,
    float temperature,
    float topp,
    unsigned long long rng_seed,
    AttentionMode mode,
    int print_output
) {
    BenchmarkResult result = {0};
    Config *config = &transformer->config;

    /* Encode the prompt */
    int *prompt_tokens = (int *)malloc((strlen(prompt) + 128) * sizeof(int));
    int num_prompt_tokens = 0;
    encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);

    if (num_prompt_tokens < 1) {
        fprintf(stderr, "Error: Failed to encode prompt\n");
        free(prompt_tokens);
        result.total_time_ms = -1;
        return result;
    }

    /* Reset KV cache (zero out) */
    {
        int kv_dim = (config->dim * config->n_kv_heads) / config->n_heads;
        size_t cache_size = (size_t)config->n_layers * config->max_seq_len * kv_dim * sizeof(float);
        memset(transformer->state.key_cache, 0, cache_size);
        memset(transformer->state.value_cache, 0, cache_size);
    }

    /* Get attention function */
    attention_fn attn_fn = get_attention_fn(mode);

    /* Generation loop */
    int token = prompt_tokens[0];
    int pos = 0;
    int next;
    g_attention_time_ms = 0.0; /* Reset attention timer */
    double start_time = get_time_ms();
    unsigned long long rng_state = rng_seed;

    if (print_output) {
        printf("\n--- Generated Text ---\n");
    }

    while (pos < steps) {
        /* Forward pass */
        float *logits = transformer_forward(transformer, token, pos, attn_fn);

        /* Determine next token */
        if (pos < num_prompt_tokens - 1) {
            /* Still processing prompt tokens */
            next = prompt_tokens[pos + 1];
        } else {
            /* Generate: sample from logits */
            if (temperature == 0.0f) {
                /* Greedy: argmax */
                next = argmax(logits, config->vocab_size);
            } else {
                /* Apply temperature */
                int q;
                for (q = 0; q < config->vocab_size; q++) {
                    logits[q] /= temperature;
                }
                softmax(logits, config->vocab_size);

                /* Sample */
                if (topp <= 0 || topp >= 1) {
                    next = sample(logits, config->vocab_size);
                } else {
                    next = sample_topp(logits, config->vocab_size, topp, &rng_state);
                }
            }
        }
        pos++;

        /* Print the generated token */
        if (print_output && pos > num_prompt_tokens - 1) {
            const char *piece = decode(tokenizer, token, next);
            if (piece) {
                /* Handle raw byte tokens */
                unsigned char byte_val;
                if (piece[0] == '<' && piece[1] == '0' && piece[2] == 'x' &&
                    sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
                    printf("%c", byte_val);
                } else {
                    printf("%s", piece);
                }
                fflush(stdout);
            }
        }

        /* Check for EOS */
        if (next == 2) break; /* EOS token */

        token = next;
    }

    double end_time = get_time_ms();

    if (print_output) {
        printf("\n--- End ---\n\n");
    }

    /* Compute stats */
    int tokens_generated = pos - num_prompt_tokens + 1;
    if (tokens_generated < 0) tokens_generated = 0;

    result.total_time_ms = end_time - start_time;
    result.attention_time_ms = g_attention_time_ms;
    result.tokens_generated = pos;
    result.tokens_per_sec = (pos > 1) ? (pos - 1) / (result.total_time_ms / 1000.0) : 0;

    free(prompt_tokens);
    return result;
}

/* ---- Print Usage ---- */

static void print_usage(const char *prog) {
    printf("TinyLlama C Inference Engine\n");
    printf("============================\n\n");
    printf("Usage: %s [options]\n\n", prog);
    printf("Options:\n");
    printf("  -m <path>     Path to model.bin (default: models/model.bin)\n");
    printf("  -t <path>     Path to tokenizer.bin (default: models/tokenizer.bin)\n");
    printf("  -p <prompt>   Input prompt (default: \"Once upon a time\")\n");
    printf("  -n <int>      Number of tokens to generate (default: 32)\n");
    printf("  -a <mode>     Attention mode: serial, openmp, cuda, benchmark, stress\n");
    printf("                (default: benchmark)\n");
    printf("  -T <float>    Temperature (default: 1.0, 0.0 = greedy)\n");
    printf("  -P <float>    Top-p sampling (default: 0.9)\n");
    printf("  -s <int>      Random seed (default: 0 = time-based)\n");
    printf("  -h            Show this help\n");
}

/* ---- Main ---- */

int main(int argc, char *argv[]) {
    /* Default parameters */
    const char *model_path = "models/model.bin";
    const char *tokenizer_path = "models/tokenizer.bin";
    const char *prompt = "Once upon a time";
    int steps = 32;
    float temperature = 1.0f;
    float topp = 0.9f;
    unsigned long long rng_seed = 0;
    char mode_str[32] = "benchmark";
    int i;

    /* Parse command line arguments */
    for (i = 1; i < argc; i += 2) {
        if (i + 1 >= argc && strcmp(argv[i], "-h") != 0) {
            fprintf(stderr, "Error: Missing value for %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }

        if (strcmp(argv[i], "-m") == 0) {
            model_path = argv[i + 1];
        } else if (strcmp(argv[i], "-t") == 0) {
            tokenizer_path = argv[i + 1];
        } else if (strcmp(argv[i], "-p") == 0) {
            prompt = argv[i + 1];
        } else if (strcmp(argv[i], "-n") == 0) {
            steps = atoi(argv[i + 1]);
        } else if (strcmp(argv[i], "-a") == 0) {
            strncpy(mode_str, argv[i + 1], sizeof(mode_str) - 1);
            mode_str[sizeof(mode_str) - 1] = '\0';
        } else if (strcmp(argv[i], "-T") == 0) {
            temperature = (float)atof(argv[i + 1]);
        } else if (strcmp(argv[i], "-P") == 0) {
            topp = (float)atof(argv[i + 1]);
        } else if (strcmp(argv[i], "-s") == 0) {
            rng_seed = (unsigned long long)atoll(argv[i + 1]);
        } else if (strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    /* Seed RNG */
    if (rng_seed == 0) {
        rng_seed = (unsigned long long)get_time_ms();
    }

    /* Print banner */
    printf("============================================\n");
    printf("  TinyLlama Inference Engine (C)\n");
    printf("  Attention Methods: Serial / OpenMP / CUDA\n");
    printf("============================================\n\n");
    printf("Settings:\n");
    printf("  Model:       %s\n", model_path);
    printf("  Tokenizer:   %s\n", tokenizer_path);
    printf("  Prompt:      \"%s\"\n", prompt);
    printf("  Max tokens:  %d\n", steps);
    printf("  Temperature: %.2f\n", temperature);
    printf("  Top-p:       %.2f\n", topp);
    printf("  Mode:        %s\n", mode_str);
    printf("  RNG seed:    %llu\n\n", rng_seed);

    /* Load model */
    printf("Loading model...\n");
    Transformer transformer;
    load_checkpoint(model_path, &transformer);

    /* Load tokenizer */
    printf("Loading tokenizer...\n");
    Tokenizer tokenizer;
    build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);
    printf("Tokenizer loaded (%d tokens).\n\n", tokenizer.vocab_size);

    /* Determine mode */
    if (strcmp(mode_str, "stress") == 0) {
        run_attention_stress_test(&transformer);
        free_tokenizer(&tokenizer);
        free_transformer(&transformer);
        return 0;
    }

    int is_benchmark = (strcmp(mode_str, "benchmark") == 0);

    if (is_benchmark) {
        /*
         * ============ BENCHMARK MODE ============
         * Run inference with each available method and compare
         */
        printf("=== BENCHMARK MODE ===\n");
        printf("Running inference with each attention method...\n");
        printf("Prompt: \"%s\"\n", prompt);
        printf("Tokens to generate: %d\n\n", steps);

        BenchmarkResult results[10];
        char method_names[10][64];
        int num_methods = 0;

#ifdef USE_CUDA
        attention_cuda_init(&transformer.config);
#endif

        /* Run Serial */
        printf("--- [%d] Running Serial Attention ---\n", num_methods + 1);
        snprintf(method_names[num_methods], 64, "Serial");
        results[num_methods] = run_inference(&transformer, &tokenizer, prompt, steps,
                                   temperature, topp, rng_seed,
                                   ATTENTION_SERIAL, 1);
        printf("Serial: %.2f ms (%.2f tok/s)\n\n",
               results[num_methods].total_time_ms, results[num_methods].tokens_per_sec);
        num_methods++;

#ifdef USE_OPENMP
        int thread_counts[] = {1, 2, 4, 8, 12};
        int num_thread_counts = sizeof(thread_counts) / sizeof(thread_counts[0]);
        for (int t = 0; t < num_thread_counts; t++) {
            int tc = thread_counts[t];
            printf("--- [%d] Running OpenMP Attention (%d threads) ---\n", num_methods + 1, tc);
#ifdef _OPENMP
            attention_openmp_set_threads(tc);
#endif
            snprintf(method_names[num_methods], 64, "OpenMP (%dT)", tc);
            results[num_methods] = run_inference(&transformer, &tokenizer, prompt, steps,
                                       temperature, topp, rng_seed,
                                       ATTENTION_OPENMP, 1);
            printf("OpenMP (%dT): %.2f ms (%.2f tok/s)\n\n", tc,
                   results[num_methods].total_time_ms, results[num_methods].tokens_per_sec);
            num_methods++;
        }
#endif

#ifdef USE_CUDA
        /* Run CUDA */
        printf("--- [%d] Running CUDA Attention ---\n", num_methods + 1);
        snprintf(method_names[num_methods], 64, "CUDA");
        results[num_methods] = run_inference(&transformer, &tokenizer, prompt, steps,
                                   temperature, topp, rng_seed,
                                   ATTENTION_CUDA, 1);
        printf("CUDA: %.2f ms (%.2f tok/s)\n\n",
               results[num_methods].total_time_ms, results[num_methods].tokens_per_sec);
        num_methods++;
#endif

        /* Print comparison table */
        printf("╔═══════════════════════════════════════════════════════════════════════╗\n");
        printf("║                  BENCHMARK RESULTS COMPARISON                         ║\n");
        printf("╠════════════════╦══════════════╦══════════════╦════════════╦═══════════╣\n");
        printf("║ Method         ║ Total Time   ║ Attn Time    ║ Tokens/sec ║ Speedup   ║\n");
        printf("╠════════════════╬══════════════╬══════════════╬════════════╬═══════════╣\n");

        double baseline = results[0].total_time_ms;
        for (i = 0; i < num_methods; i++) {
            double speedup = baseline / results[i].total_time_ms;
            printf("║ %-14s ║ %8.2f ms  ║ %8.2f ms  ║ %8.2f   ║ %7.2fx  ║\n",
                   method_names[i],
                   results[i].total_time_ms,
                   results[i].attention_time_ms,
                   results[i].tokens_per_sec,
                   speedup);
        }
        printf("╚════════════════╩══════════════╩══════════════╩════════════╩═══════════╝\n\n");

        printf("Tokens generated per run: %d\n", results[0].tokens_generated);

#ifdef USE_CUDA
        attention_cuda_free();
#endif

    } else {
        /*
         * ============ SINGLE MODE ============
         * Run inference with one specific method
         */
        AttentionMode mode;
        if (strcmp(mode_str, "serial") == 0) {
            mode = ATTENTION_SERIAL;
        } else if (strcmp(mode_str, "openmp") == 0) {
#ifdef USE_OPENMP
            mode = ATTENTION_OPENMP;
#else
            fprintf(stderr, "Error: OpenMP not compiled. Build with 'make openmp' or 'make benchmark'\n");
            free_tokenizer(&tokenizer);
            free_transformer(&transformer);
            return 1;
#endif
        } else if (strcmp(mode_str, "cuda") == 0) {
#ifdef USE_CUDA
            mode = ATTENTION_CUDA;
            attention_cuda_init(&transformer.config);
#else
            fprintf(stderr, "Error: CUDA not compiled. Build with 'make cuda' or 'make benchmark'\n");
            free_tokenizer(&tokenizer);
            free_transformer(&transformer);
            return 1;
#endif
        } else {
            fprintf(stderr, "Error: Unknown mode '%s'. Use: serial, openmp, cuda, benchmark\n",
                    mode_str);
            free_tokenizer(&tokenizer);
            free_transformer(&transformer);
            return 1;
        }

        printf("Running inference with %s attention...\n", mode_str);

        BenchmarkResult result = run_inference(&transformer, &tokenizer, prompt, steps,
                                                temperature, topp, rng_seed,
                                                mode, 1);

        printf("\n=== Results ===\n");
        printf("Method:          %s\n", mode_str);
        printf("Tokens:          %d\n", result.tokens_generated);
        printf("Total time:      %.2f ms\n", result.total_time_ms);
        printf("Attention time:  %.2f ms\n", result.attention_time_ms);
        printf("Throughput:      %.2f tokens/sec\n", result.tokens_per_sec);

#ifdef USE_CUDA
        if (mode == ATTENTION_CUDA) {
            attention_cuda_free();
        }
#endif
    }

    /* Cleanup */
    free_tokenizer(&tokenizer);
    free_transformer(&transformer);

    printf("\nDone.\n");
    return 0;
}
