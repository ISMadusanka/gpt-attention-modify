/*
 * model.c - Model checkpoint loading
 *
 * Loads the binary checkpoint file (model.bin) produced by export_model.py.
 * Uses memory mapping on Linux/macOS, or file reading on Windows.
 * Points weight pointers into the loaded data for zero-copy access.
 */

#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#endif

/* ---- Run State Memory Management ---- */

void alloc_run_state(RunState *s, const Config *p) {
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

    s->x      = (float *)calloc(p->dim, sizeof(float));
    s->xb     = (float *)calloc(p->dim, sizeof(float));
    s->xb2    = (float *)calloc(p->dim, sizeof(float));
    s->hb     = (float *)calloc(p->hidden_dim, sizeof(float));
    s->hb2    = (float *)calloc(p->hidden_dim, sizeof(float));
    s->q      = (float *)calloc(p->dim, sizeof(float));
    s->k      = (float *)calloc(kv_dim, sizeof(float));
    s->v      = (float *)calloc(kv_dim, sizeof(float));
    s->att    = (float *)calloc(p->n_heads * p->max_seq_len, sizeof(float));
    s->logits = (float *)calloc(p->vocab_size, sizeof(float));
    s->key_cache   = (float *)calloc(p->n_layers * p->max_seq_len * kv_dim, sizeof(float));
    s->value_cache = (float *)calloc(p->n_layers * p->max_seq_len * kv_dim, sizeof(float));

    /* Verify all allocations succeeded */
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q ||
        !s->k || !s->v || !s->att || !s->logits ||
        !s->key_cache || !s->value_cache) {
        fprintf(stderr, "Error: Failed to allocate run state memory\n");
        exit(EXIT_FAILURE);
    }
}

void free_run_state(RunState *s) {
    free(s->x);
    free(s->xb);
    free(s->xb2);
    free(s->hb);
    free(s->hb2);
    free(s->q);
    free(s->k);
    free(s->v);
    free(s->att);
    free(s->logits);
    free(s->key_cache);
    free(s->value_cache);
}

/* ---- Map weight pointers into loaded data ---- */
static void checkpoint_init_weights(TransformerWeights *w, const Config *p, float *ptr, int shared_weights) {
    int head_dim = p->dim / p->n_heads;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

    w->token_embedding_table = ptr;
    ptr += p->vocab_size * p->dim;

    w->rms_att_weight = ptr;
    ptr += p->n_layers * p->dim;

    w->wq = ptr;
    ptr += p->n_layers * p->dim * (p->n_heads * head_dim);

    w->wk = ptr;
    ptr += p->n_layers * p->dim * (p->n_kv_heads * head_dim);

    w->wv = ptr;
    ptr += p->n_layers * p->dim * (p->n_kv_heads * head_dim);

    w->wo = ptr;
    ptr += p->n_layers * (p->n_heads * head_dim) * p->dim;

    w->rms_ffn_weight = ptr;
    ptr += p->n_layers * p->dim;

    w->w1 = ptr;
    ptr += p->n_layers * p->hidden_dim * p->dim;

    w->w2 = ptr;
    ptr += p->n_layers * p->dim * p->hidden_dim;

    w->w3 = ptr;
    ptr += p->n_layers * p->hidden_dim * p->dim;

    w->rms_final_weight = ptr;
    ptr += p->dim;

    w->freq_cis_real = ptr;
    ptr += p->max_seq_len * head_dim / 2;

    w->freq_cis_imag = ptr;
    ptr += p->max_seq_len * head_dim / 2;

    w->wcls = shared_weights ? w->token_embedding_table : ptr;
}

/* ---- Load Checkpoint ---- */

void load_checkpoint(const char *checkpoint_path, Transformer *transformer) {
    Config *config = &transformer->config;
    TransformerWeights *weights = &transformer->weights;

    FILE *file = fopen(checkpoint_path, "rb");
    if (!file) {
        fprintf(stderr, "Error: Cannot open checkpoint file '%s'\n", checkpoint_path);
        exit(EXIT_FAILURE);
    }

    /* Read config header */
    if (fread(config, sizeof(int), 7, file) != 7) {
        fprintf(stderr, "Error: Failed to read config header\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    /* Determine if classifier weights are shared */
    int shared_weights = config->vocab_size > 0 ? 1 : 0;
    config->vocab_size = abs(config->vocab_size);

    printf("Model Config:\n");
    printf("  dim          = %d\n", config->dim);
    printf("  hidden_dim   = %d\n", config->hidden_dim);
    printf("  n_layers     = %d\n", config->n_layers);
    printf("  n_heads      = %d\n", config->n_heads);
    printf("  n_kv_heads   = %d\n", config->n_kv_heads);
    printf("  vocab_size   = %d\n", config->vocab_size);
    printf("  max_seq_len  = %d\n", config->max_seq_len);
    printf("  shared_cls   = %d\n", shared_weights);

    /* Get file size */
    fseek(file, 0, SEEK_END);
    transformer->file_size = ftell(file);
    fclose(file);

    printf("  file_size    = %.1f MB\n", (double)transformer->file_size / 1024.0 / 1024.0);

#ifdef _WIN32
    /* Windows: read entire file into memory */
    {
        HANDLE hFile = CreateFileA(checkpoint_path, GENERIC_READ, FILE_SHARE_READ,
                                   NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
        if (hFile == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "Error: Cannot open file with CreateFile\n");
            exit(EXIT_FAILURE);
        }

        HANDLE hMapping = CreateFileMappingA(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
        if (hMapping == NULL) {
            fprintf(stderr, "Error: Cannot create file mapping\n");
            CloseHandle(hFile);
            exit(EXIT_FAILURE);
        }

        void *mapped = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, 0);
        if (mapped == NULL) {
            fprintf(stderr, "Error: Cannot map view of file\n");
            CloseHandle(hMapping);
            CloseHandle(hFile);
            exit(EXIT_FAILURE);
        }

        transformer->data = (float *)((char *)mapped + sizeof(int) * 7);
        transformer->fd = -1; /* not used on Windows, we store handles differently */

        /* Store Windows handles for cleanup - we'll cast them into the struct */
        /* For simplicity, we won't unmap on Windows since the process cleans up */
    }
#else
    /* Unix: memory map the file */
    {
        transformer->fd = open(checkpoint_path, O_RDONLY);
        if (transformer->fd == -1) {
            fprintf(stderr, "Error: Cannot open file for mmap\n");
            exit(EXIT_FAILURE);
        }

        void *mapped = mmap(NULL, transformer->file_size, PROT_READ, MAP_PRIVATE,
                            transformer->fd, 0);
        if (mapped == MAP_FAILED) {
            fprintf(stderr, "Error: mmap failed\n");
            close(transformer->fd);
            exit(EXIT_FAILURE);
        }

        transformer->data = (float *)((char *)mapped + sizeof(int) * 7);
    }
#endif

    /* Point weight pointers into mapped data */
    checkpoint_init_weights(weights, config, transformer->data, shared_weights);

    /* Allocate run state */
    alloc_run_state(&transformer->state, config);

    printf("Model loaded successfully.\n\n");
}

/* ---- Free Transformer ---- */

void free_transformer(Transformer *transformer) {
    free_run_state(&transformer->state);

#ifndef _WIN32
    if (transformer->fd != -1) {
        /* Calculate the original mmap pointer */
        void *mapped = (char *)transformer->data - sizeof(int) * 7;
        munmap(mapped, transformer->file_size);
        close(transformer->fd);
    }
#endif
    /* On Windows, the OS cleans up memory-mapped files on process exit */
}
