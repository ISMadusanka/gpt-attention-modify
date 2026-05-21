/*
 * tokenizer.h - BPE Tokenizer for TinyLlama
 *
 * Reads a binary tokenizer file and provides encode/decode functionality.
 */

#ifndef TOKENIZER_H
#define TOKENIZER_H

/* ---- Tokenizer Structure ---- */
typedef struct {
    char **vocab;           /* vocabulary strings */
    float *vocab_scores;    /* merge scores */
    int vocab_size;         /* total vocabulary size */
    int max_token_length;   /* max length of any token in bytes */
    /* sorted vocabulary for BPE encoding */
    char **sorted_vocab;
    int *sorted_indices;
    int sorted;             /* flag: has sorted_vocab been built? */
} Tokenizer;

/* ---- Functions ---- */

/* Build tokenizer from binary file */
void build_tokenizer(Tokenizer *t, const char *tokenizer_path, int vocab_size);

/* Free tokenizer resources */
void free_tokenizer(Tokenizer *t);

/* Decode a single token ID to string */
const char *decode(const Tokenizer *t, int prev_token, int token);

/* Encode a text string into token IDs */
void encode(const Tokenizer *t, const char *text, int bos, int eos,
            int *tokens, int *n_tokens);

#endif /* TOKENIZER_H */
