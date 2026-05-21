/*
 * model.h - TinyLlama model data structures
 *
 * Defines the Config, TransformerWeights, RunState, and Transformer structures
 * used throughout the inference engine.
 */

#ifndef MODEL_H
#define MODEL_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Model Configuration ---- */
typedef struct {
    int dim;            /* transformer dimension (2048) */
    int hidden_dim;     /* FFN intermediate dimension (5632) */
    int n_layers;       /* number of transformer layers (22) */
    int n_heads;        /* number of query heads (32) */
    int n_kv_heads;     /* number of key/value heads for GQA (4) */
    int vocab_size;     /* vocabulary size (32000) */
    int max_seq_len;    /* max sequence length (2048) */
} Config;

/* ---- Transformer Weights ---- */
typedef struct {
    /* token embedding table: (vocab_size, dim) */
    float *token_embedding_table;
    /* RMS norm weights for attention: (n_layers, dim) */
    float *rms_att_weight;
    /* attention projection weights: per layer */
    float *wq;   /* (n_layers, dim, n_heads * head_dim) */
    float *wk;   /* (n_layers, dim, n_kv_heads * head_dim) */
    float *wv;   /* (n_layers, dim, n_kv_heads * head_dim) */
    float *wo;   /* (n_layers, n_heads * head_dim, dim) */
    /* RMS norm weights for FFN: (n_layers, dim) */
    float *rms_ffn_weight;
    /* FFN weights: per layer */
    float *w1;   /* (n_layers, hidden_dim, dim) */
    float *w2;   /* (n_layers, dim, hidden_dim) */
    float *w3;   /* (n_layers, hidden_dim, dim) */
    /* final RMS norm weight: (dim,) */
    float *rms_final_weight;
    /* RoPE precomputed frequencies */
    float *freq_cis_real;  /* (max_seq_len, head_dim/2) */
    float *freq_cis_imag;  /* (max_seq_len, head_dim/2) */
    /* classifier weights (may be shared with embedding) */
    float *wcls;
} TransformerWeights;

/* ---- Runtime State ---- */
typedef struct {
    /* activation buffers */
    float *x;       /* current activation: (dim,) */
    float *xb;      /* buffer for after rmsnorm: (dim,) */
    float *xb2;     /* second buffer: (dim,) */
    float *hb;      /* FFN hidden buffer: (hidden_dim,) */
    float *hb2;     /* FFN hidden buffer 2: (hidden_dim,) */
    /* attention QKV */
    float *q;       /* query: (dim,) */
    float *k;       /* key: (kv_dim,) */
    float *v;       /* value: (kv_dim,) */
    /* attention scores */
    float *att;     /* attention scores: (n_heads, max_seq_len) */
    /* output logits */
    float *logits;  /* output logits: (vocab_size,) */
    /* KV cache */
    float *key_cache;   /* (n_layers, max_seq_len, kv_dim) */
    float *value_cache; /* (n_layers, max_seq_len, kv_dim) */
} RunState;

/* ---- Transformer (bundles everything) ---- */
typedef struct {
    Config config;
    TransformerWeights weights;
    RunState state;
    /* memory-mapped file data */
    float *data;
    int fd;
    long file_size;
} Transformer;

/* ---- Functions ---- */

/* Load model checkpoint from binary file */
void load_checkpoint(const char *checkpoint_path, Transformer *transformer);

/* Free all transformer resources */
void free_transformer(Transformer *transformer);

/* Allocate run state buffers */
void alloc_run_state(RunState *s, const Config *p);

/* Free run state buffers */
void free_run_state(RunState *s);

#endif /* MODEL_H */
