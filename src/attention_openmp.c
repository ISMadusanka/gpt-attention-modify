/*
 * attention_openmp.c - OpenMP parallelized multi-head attention
 *
 * Same algorithm as serial attention, but parallelizes across attention heads
 * using OpenMP. Since each head's computation is independent (different Q, K, V
 * slices and output buffers), this is embarrassingly parallel.
 *
 * Parallelization strategy:
 *   - Outer loop over heads: #pragma omp parallel for
 *   - Each thread computes attention for one or more heads independently
 *   - No synchronization needed between heads
 *
 * IMPORTANT: Thread count is controlled via attention_openmp_set_threads()
 * and the num_threads() clause, so it does NOT affect matmul or other
 * OpenMP regions (which continue to use all available threads).
 */

#include "attention.h"
#include "utils.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

/* Thread count for attention only. 0 = use all available. */
static int g_omp_attention_threads = 0;

void attention_openmp_set_threads(int n) {
    g_omp_attention_threads = n;
}

void attention_openmp(RunState *s, const Config *p, int layer, int pos) {
    int dim = p->dim;
    int head_dim = dim / p->n_heads;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads;
    long loff = (long)layer * p->max_seq_len * kv_dim;
    int h;

    /* Determine thread count: use explicit setting or fall back to max */
#ifdef _OPENMP
    int nt = (g_omp_attention_threads > 0) ? g_omp_attention_threads : omp_get_max_threads();
#else
    int nt = 1;
#endif

    /*
     * Parallelize over attention heads with EXPLICIT num_threads().
     * This ensures only this loop is affected, not matmul or FFN.
     */
    #pragma omp parallel for schedule(dynamic) private(h) num_threads(nt)
    for (h = 0; h < p->n_heads; h++) {
        int t, i;

        /* Get the query vector for this head */
        float *q = s->q + h * head_dim;

        /* Attention scores buffer for this head */
        float *att = s->att + h * p->max_seq_len;

        /* Determine which KV head this query head maps to (GQA) */
        int kv_head = h / kv_mul;

        /* Step 1: Compute attention scores */
        for (t = 0; t <= pos; t++) {
            float *k = s->key_cache + loff + t * kv_dim + kv_head * head_dim;
            float score = 0.0f;
            for (i = 0; i < head_dim; i++) {
                score += q[i] * k[i];
            }
            score /= sqrtf((float)head_dim);
            att[t] = score;
        }

        /* Step 2: Softmax */
        {
            float max_val = att[0];
            for (t = 1; t <= pos; t++) {
                if (att[t] > max_val) max_val = att[t];
            }
            float sum = 0.0f;
            for (t = 0; t <= pos; t++) {
                att[t] = expf(att[t] - max_val);
                sum += att[t];
            }
            for (t = 0; t <= pos; t++) {
                att[t] /= sum;
            }
        }

        /* Step 3: Weighted sum of values */
        float *xb = s->xb + h * head_dim;
        memset(xb, 0, head_dim * sizeof(float));

        for (t = 0; t <= pos; t++) {
            float *v = s->value_cache + loff + t * kv_dim + kv_head * head_dim;
            float a = att[t];
            for (i = 0; i < head_dim; i++) {
                xb[i] += a * v[i];
            }
        }
    }
}

