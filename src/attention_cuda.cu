/*
 * attention_cuda.cu - CUDA GPU-accelerated multi-head attention
 *
 * Offloads attention computation to the GPU using CUDA kernels.
 *
 * Architecture:
 *   - Pre-allocates GPU buffers at initialization
 *   - Kernel 1: Compute attention scores (dot product Q·K / sqrt(d))
 *   - Kernel 2: Softmax normalization
 *   - Kernel 3: Weighted sum of value vectors
 *   - Transfers only necessary data between host and device per call
 *
 * Each thread block handles one attention head.
 * Threads within a block cooperate on positions.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <cuda_runtime.h>

/* Include C headers with extern "C" */
extern "C" {
#include "model.h"
#include "attention.h"
}

/* ---- CUDA Error Checking ---- */
#define CUDA_CHECK(call)                                                    \
    do {                                                                    \
        cudaError_t err = call;                                             \
        if (err != cudaSuccess) {                                           \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,         \
                    __LINE__, cudaGetErrorString(err));                      \
            exit(EXIT_FAILURE);                                             \
        }                                                                   \
    } while (0)

/* ---- Device Buffers (persistent across calls) ---- */
static float *d_q = NULL;           /* query: (dim,) */
static float *d_key_cache = NULL;   /* KV cache keys: (n_layers * max_seq_len * kv_dim) */
static float *d_value_cache = NULL; /* KV cache values: same size */
static float *d_att = NULL;         /* attention scores: (n_heads * max_seq_len) */
static float *d_output = NULL;      /* output: (dim,) */
static int cuda_initialized = 0;
static int stored_dim = 0;
static int stored_kv_dim = 0;
static int stored_n_heads = 0;
static int stored_max_seq_len = 0;
static int stored_n_layers = 0;
static int stored_n_kv_heads = 0;

/* ---- Kernel 1: Compute Attention Scores ---- */
/*
 * Each block handles one head.
 * Threads within the block compute dot products for different positions.
 * score[h][t] = Q_h · K[t] / sqrt(head_dim)
 */
__global__ void attention_scores_kernel(
    const float *q,           /* (n_heads * head_dim) */
    const float *key_cache,   /* (max_seq_len * kv_dim) for this layer */
    float *att,               /* (n_heads * max_seq_len) */
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int kv_dim,
    int max_seq_len,
    int pos
) {
    int h = blockIdx.x;  /* head index */
    int kv_mul = n_heads / n_kv_heads;
    int kv_head = h / kv_mul;
    float scale = 1.0f / sqrtf((float)head_dim);

    /* Each thread handles one or more positions */
    for (int t = threadIdx.x; t <= pos; t += blockDim.x) {
        const float *q_head = q + h * head_dim;
        const float *k_pos = key_cache + t * kv_dim + kv_head * head_dim;

        float score = 0.0f;
        for (int i = 0; i < head_dim; i++) {
            score += q_head[i] * k_pos[i];
        }
        att[h * max_seq_len + t] = score * scale;
    }
}

/* ---- Kernel 2: Softmax ---- */
/*
 * Each block handles one head's attention scores.
 * Uses parallel reduction for max and sum.
 */
__global__ void softmax_kernel(
    float *att,          /* (n_heads * max_seq_len) */
    int max_seq_len,
    int pos
) {
    int h = blockIdx.x;
    float *head_att = att + h * max_seq_len;
    int len = pos + 1;

    /* Shared memory for reduction */
    extern __shared__ float shared[];

    /* Step 1: Find max (parallel reduction) */
    float local_max = -1e30f;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        if (head_att[t] > local_max) {
            local_max = head_att[t];
        }
    }
    shared[threadIdx.x] = local_max;
    __syncthreads();

    /* Reduce to find global max within block */
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            if (shared[threadIdx.x + stride] > shared[threadIdx.x]) {
                shared[threadIdx.x] = shared[threadIdx.x + stride];
            }
        }
        __syncthreads();
    }
    float max_val = shared[0];
    __syncthreads();

    /* Step 2: Compute exp and local sum */
    float local_sum = 0.0f;
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        head_att[t] = expf(head_att[t] - max_val);
        local_sum += head_att[t];
    }
    shared[threadIdx.x] = local_sum;
    __syncthreads();

    /* Reduce to find total sum */
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            shared[threadIdx.x] += shared[threadIdx.x + stride];
        }
        __syncthreads();
    }
    float sum_val = shared[0];
    __syncthreads();

    /* Step 3: Normalize */
    for (int t = threadIdx.x; t < len; t += blockDim.x) {
        head_att[t] /= sum_val;
    }
}

/* ---- Kernel 3: Weighted Value Sum ---- */
/*
 * Each block handles one head.
 * output[h][i] = Σ_t att[h][t] * V[t][kv_head][i]
 */
__global__ void weighted_sum_kernel(
    const float *att,          /* (n_heads * max_seq_len) */
    const float *value_cache,  /* (max_seq_len * kv_dim) for this layer */
    float *output,             /* (n_heads * head_dim) */
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int kv_dim,
    int max_seq_len,
    int pos
) {
    int h = blockIdx.x;
    int kv_mul = n_heads / n_kv_heads;
    int kv_head = h / kv_mul;

    /* Each thread handles one or more dimensions of head_dim */
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float sum = 0.0f;
        for (int t = 0; t <= pos; t++) {
            float a = att[h * max_seq_len + t];
            float v = value_cache[t * kv_dim + kv_head * head_dim + i];
            sum += a * v;
        }
        output[h * head_dim + i] = sum;
    }
}

/* ---- Public Interface ---- */

extern "C" void attention_cuda_init(const Config *p) {
    if (cuda_initialized) return;

    int head_dim = p->dim / p->n_heads;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;

    stored_dim = p->dim;
    stored_kv_dim = kv_dim;
    stored_n_heads = p->n_heads;
    stored_n_kv_heads = p->n_kv_heads;
    stored_max_seq_len = p->max_seq_len;
    stored_n_layers = p->n_layers;

    size_t cache_size = (size_t)p->n_layers * p->max_seq_len * kv_dim * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_q, p->dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key_cache, cache_size));
    CUDA_CHECK(cudaMalloc(&d_value_cache, cache_size));
    CUDA_CHECK(cudaMalloc(&d_att, p->n_heads * p->max_seq_len * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_output, p->dim * sizeof(float)));

    /* Initialize caches to zero */
    CUDA_CHECK(cudaMemset(d_key_cache, 0, cache_size));
    CUDA_CHECK(cudaMemset(d_value_cache, 0, cache_size));

    cuda_initialized = 1;
    printf("CUDA attention initialized.\n");

    /* Print GPU info */
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("  GPU: %s\n", prop.name);
    printf("  Compute capability: %d.%d\n", prop.major, prop.minor);
    printf("  Global memory: %.1f GB\n\n", prop.totalGlobalMem / 1073741824.0);
}

extern "C" void attention_cuda_free(void) {
    if (!cuda_initialized) return;

    cudaFree(d_q);
    cudaFree(d_key_cache);
    cudaFree(d_value_cache);
    cudaFree(d_att);
    cudaFree(d_output);

    d_q = NULL;
    d_key_cache = NULL;
    d_value_cache = NULL;
    d_att = NULL;
    d_output = NULL;
    cuda_initialized = 0;
}

extern "C" void attention_cuda(RunState *s, const Config *p, int layer, int pos) {
    int head_dim = p->dim / p->n_heads;
    int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
    long loff = (long)layer * p->max_seq_len * kv_dim;

    /* Copy query to device */
    CUDA_CHECK(cudaMemcpy(d_q, s->q, p->dim * sizeof(float),
                          cudaMemcpyHostToDevice));

    /* Update KV cache on device for current position */
    size_t cache_offset = (loff + pos * kv_dim) * sizeof(float);
    CUDA_CHECK(cudaMemcpy(d_key_cache + loff + pos * kv_dim,
                          s->key_cache + loff + pos * kv_dim,
                          kv_dim * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_value_cache + loff + pos * kv_dim,
                          s->value_cache + loff + pos * kv_dim,
                          kv_dim * sizeof(float),
                          cudaMemcpyHostToDevice));

    /* Compute layer offset for device cache */
    float *d_layer_key_cache = d_key_cache + loff;
    float *d_layer_value_cache = d_value_cache + loff;

    /* Choose block size */
    int threads_per_block = 256;
    if (pos + 1 < threads_per_block) {
        threads_per_block = ((pos + 1 + 31) / 32) * 32; /* round up to warp size */
        if (threads_per_block < 32) threads_per_block = 32;
    }

    /* Kernel 1: Compute attention scores */
    attention_scores_kernel<<<p->n_heads, threads_per_block>>>(
        d_q, d_layer_key_cache, d_att,
        p->n_heads, p->n_kv_heads, head_dim, kv_dim,
        p->max_seq_len, pos
    );

    /* Kernel 2: Softmax */
    int shared_mem_size = threads_per_block * sizeof(float);
    softmax_kernel<<<p->n_heads, threads_per_block, shared_mem_size>>>(
        d_att, p->max_seq_len, pos
    );

    /* Kernel 3: Weighted value sum */
    int ws_threads = (head_dim < 256) ? head_dim : 256;
    weighted_sum_kernel<<<p->n_heads, ws_threads>>>(
        d_att, d_layer_value_cache, d_output,
        p->n_heads, p->n_kv_heads, head_dim, kv_dim,
        p->max_seq_len, pos
    );

    /* Copy result back to host */
    CUDA_CHECK(cudaMemcpy(s->xb, d_output, p->dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}
