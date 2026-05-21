/*
 * attention.h - Attention layer interface
 *
 * Declares three implementations of multi-head attention:
 *   1. Serial   - single-threaded CPU
 *   2. OpenMP   - multi-threaded CPU
 *   3. CUDA     - GPU accelerated
 *
 * All functions have the same signature and can be swapped interchangeably.
 */

#ifndef ATTENTION_H
#define ATTENTION_H

#include "model.h"

/* Attention computation modes */
typedef enum {
    ATTENTION_SERIAL = 0,
    ATTENTION_OPENMP = 1,
    ATTENTION_CUDA   = 2
} AttentionMode;

/*
 * attention_serial - Serial (single-threaded) multi-head attention
 *
 * Performs grouped query attention (GQA) where multiple Q heads
 * share the same K/V heads. Iterates over all heads sequentially.
 *
 * Parameters:
 *   s     - RunState with q, key_cache, value_cache, att, xb buffers
 *   p     - Model config (n_heads, n_kv_heads, dim, max_seq_len)
 *   layer - Current transformer layer index
 *   pos   - Current position in sequence (0-indexed)
 */
void attention_serial(RunState *s, const Config *p, int layer, int pos);

#ifdef USE_OPENMP
/*
 * attention_openmp - OpenMP parallelized multi-head attention
 *
 * Same algorithm as serial, but parallelizes over attention heads
 * using OpenMP pragmas. Each head's computation is independent.
 */
void attention_openmp(RunState *s, const Config *p, int layer, int pos);
void attention_openmp_set_threads(int n);
#endif

#ifdef USE_CUDA
/*
 * attention_cuda - CUDA GPU-accelerated attention
 *
 * Offloads attention computation to GPU using CUDA kernels.
 * Manages data transfer between host and device.
 */
void attention_cuda(RunState *s, const Config *p, int layer, int pos);
#endif

#ifdef USE_CUDA
/* CUDA initialization and cleanup */
void attention_cuda_init(const Config *p);
void attention_cuda_free(void);
#endif

/* Function pointer type for attention method dispatch */
typedef void (*attention_fn)(RunState *s, const Config *p, int layer, int pos);

/* Get attention function pointer by mode */
attention_fn get_attention_fn(AttentionMode mode);

#endif /* ATTENTION_H */
