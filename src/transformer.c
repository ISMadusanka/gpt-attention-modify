/*
 * transformer.c - Transformer forward pass
 *
 * Implements the full forward pass for one token through all layers:
 *   1. Token embedding lookup
 *   2. Per-layer: RMSNorm → QKV projection → RoPE → Attention → Residual → FFN → Residual
 *   3. Final RMSNorm → Classifier
 */

#include "transformer.h"
#include "utils.h"
#include <string.h>
#include <math.h>

double g_attention_time_ms = 0.0;

float *transformer_forward(Transformer *transformer, int token, int pos,
                           attention_fn attn_fn) {
    Config *p = &transformer->config;
    TransformerWeights *w = &transformer->weights;
    RunState *s = &transformer->state;

    int dim = p->dim;
    int hidden_dim = p->hidden_dim;
    int head_dim = dim / p->n_heads;
    int kv_dim = (dim * p->n_kv_heads) / p->n_heads;
    int l;

    /* 1. Token embedding lookup */
    float *content_row = w->token_embedding_table + token * dim;
    memcpy(s->x, content_row, dim * sizeof(float));

    /* 2. Forward through all layers */
    for (l = 0; l < p->n_layers; l++) {

        /* ---- Attention Block ---- */

        /* RMSNorm before attention */
        rmsnorm(s->xb, s->x, w->rms_att_weight + l * dim, dim);

        /* Compute Q, K, V projections */
        matmul(s->q, s->xb, w->wq + l * dim * dim, dim, dim);
        matmul(s->k, s->xb, w->wk + l * dim * kv_dim, dim, kv_dim);
        matmul(s->v, s->xb, w->wv + l * dim * kv_dim, dim, kv_dim);

        /* Apply RoPE rotary positional encoding to Q and K */
        {
            int i;
            for (i = 0; i < dim; i += 2) {
                int head_dim_idx = i % head_dim;
                float freq_real = w->freq_cis_real[pos * (head_dim / 2) + head_dim_idx / 2];
                float freq_imag = w->freq_cis_imag[pos * (head_dim / 2) + head_dim_idx / 2];
                /* Rotate Q */
                float q0 = s->q[i];
                float q1 = s->q[i + 1];
                s->q[i]     = q0 * freq_real - q1 * freq_imag;
                s->q[i + 1] = q0 * freq_imag + q1 * freq_real;
                /* Rotate K (only for kv_dim elements) */
                if (i < kv_dim) {
                    float k0 = s->k[i];
                    float k1 = s->k[i + 1];
                    s->k[i]     = k0 * freq_real - k1 * freq_imag;
                    s->k[i + 1] = k0 * freq_imag + k1 * freq_real;
                }
            }
        }

        /* Store K and V into the KV cache at current position */
        {
            long loff = (long)l * p->max_seq_len * kv_dim;
            float *key_cache_row = s->key_cache + loff + pos * kv_dim;
            float *val_cache_row = s->value_cache + loff + pos * kv_dim;
            memcpy(key_cache_row, s->k, kv_dim * sizeof(float));
            memcpy(val_cache_row, s->v, kv_dim * sizeof(float));
        }

        /* ---- Multi-Head Attention (delegated to selected method) ---- */
        double t0 = get_time_ms();
        attn_fn(s, p, l, pos);
        g_attention_time_ms += (get_time_ms() - t0);

        /* Output projection: xb2 = Wo @ xb */
        matmul(s->xb2, s->xb, w->wo + l * dim * dim, dim, dim);

        /* Residual connection */
        {
            int i;
            for (i = 0; i < dim; i++) {
                s->x[i] += s->xb2[i];
            }
        }

        /* ---- FFN Block ---- */

        /* RMSNorm before FFN */
        rmsnorm(s->xb, s->x, w->rms_ffn_weight + l * dim, dim);

        /* FFN: SwiGLU
         *   w1 = gate_proj(xb)  -> hb
         *   w3 = up_proj(xb)    -> hb2
         *   hb = SiLU(hb) * hb2
         *   w2 = down_proj(hb)  -> xb
         */
        matmul(s->hb, s->xb, w->w1 + l * hidden_dim * dim, dim, hidden_dim);
        matmul(s->hb2, s->xb, w->w3 + l * hidden_dim * dim, dim, hidden_dim);

        /* SiLU activation on hb, then element-wise multiply with hb2 */
        {
            int i;
            for (i = 0; i < hidden_dim; i++) {
                float val = s->hb[i];
                /* SiLU(x) = x * sigmoid(x) */
                val *= (1.0f / (1.0f + expf(-val)));
                s->hb[i] = val * s->hb2[i];
            }
        }

        /* Down projection */
        matmul(s->xb, s->hb, w->w2 + l * dim * hidden_dim, hidden_dim, dim);

        /* Residual connection */
        {
            int i;
            for (i = 0; i < dim; i++) {
                s->x[i] += s->xb[i];
            }
        }
    }

    /* 3. Final RMSNorm */
    rmsnorm(s->x, s->x, w->rms_final_weight, dim);

    /* 4. Classifier: logits = wcls @ x */
    matmul(s->logits, s->x, w->wcls, dim, p->vocab_size);

    return s->logits;
}
