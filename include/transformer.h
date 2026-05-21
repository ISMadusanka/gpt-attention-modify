/*
 * transformer.h - Transformer forward pass
 *
 * Runs the full transformer forward pass for a single token,
 * delegating the attention computation to the selected method.
 */

#ifndef TRANSFORMER_H
#define TRANSFORMER_H

#include "model.h"
#include "attention.h"

/*
 * transformer_forward - Run one step of the transformer
 *
 * Given a token and position, runs the full forward pass through
 * all transformer layers and produces logits.
 *
 * Parameters:
 *   transformer - The loaded transformer model
 *   token       - Input token ID
 *   pos         - Current position in the sequence
 *   attn_fn     - Attention function to use (serial/openmp/cuda)
 *
 * Returns:
 *   Pointer to logits array (vocab_size floats), owned by RunState
 */
float *transformer_forward(Transformer *transformer, int token, int pos,
                           attention_fn attn_fn);

/* Global to track time spent specifically in the attention function */
extern double g_attention_time_ms;

#endif /* TRANSFORMER_H */
