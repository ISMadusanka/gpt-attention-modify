/*
 * attention_serial.c - Serial (single-threaded) multi-head attention
 *
 * Implements Grouped Query Attention (GQA) where multiple query heads
 * share the same key/value heads. All heads are processed sequentially.
 *
 * Algorithm per head h:
 *   1. Compute attention scores: score[t] = Q_h · K_cache[t] / sqrt(head_dim)
 *   2. Apply softmax over positions 0..pos
 *   3. Weighted sum: output[h] = Σ score[t] * V_cache[t]
 */

#include "attention.h"
#include "utils.h"
#include <math.h>
#include <string.h>

void attention_serial(RunState *s, const Config *p, int layer, int pos) {
    int dim = p->dim;
    int head_dim = dim / p->n_heads;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int kv_mul = p->n_heads / p->n_kv_heads; /* how many Q heads per KV head */
    long loff = (long)layer * p->max_seq_len * kv_dim;
    int h, t, i;

    /* Iterate over each attention head sequentially */
    for (h = 0; h < p->n_heads; h++) {
        /* Get the query vector for this head */
        float *q = s->q + h * head_dim;

        /* Attention scores buffer for this head */
        float *att = s->att + h * p->max_seq_len;

        /* Determine which KV head this query head maps to (GQA) */
        int kv_head = h / kv_mul;

        /* Step 1: Compute attention scores for all positions up to current */
        for (t = 0; t <= pos; t++) {
            /* Get the key vector for position t from cache */
            float *k = s->key_cache + loff + t * kv_dim + kv_head * head_dim;

            /* Dot product: Q · K */
            float score = 0.0f;
            for (i = 0; i < head_dim; i++) {
                score += q[i] * k[i];
            }
            /* Scale by 1/sqrt(head_dim) */
            score /= sqrtf((float)head_dim);
            att[t] = score;
        }

        /* Step 2: Softmax over attention scores */
        softmax(att, pos + 1);

        /* Step 3: Weighted sum of value vectors */
        /* Zero out the output buffer for this head */
        float *xb = s->xb + h * head_dim;
        memset(xb, 0, head_dim * sizeof(float));

        for (t = 0; t <= pos; t++) {
            /* Get the value vector for position t from cache */
            float *v = s->value_cache + loff + t * kv_dim + kv_head * head_dim;
            float a = att[t]; /* attention weight */

            for (i = 0; i < head_dim; i++) {
                xb[i] += a * v[i];
            }
        }
    }
}
