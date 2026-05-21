/*
 * tokenizer.c - BPE Tokenizer implementation
 *
 * Reads the binary tokenizer file and provides:
 *   - decode: token ID -> string
 *   - encode: string -> token IDs (BPE merge algorithm)
 */

#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Build Tokenizer ---- */

void build_tokenizer(Tokenizer *t, const char *tokenizer_path, int vocab_size) {
    int i;
    t->vocab_size = vocab_size;
    t->vocab = (char **)malloc(vocab_size * sizeof(char *));
    t->vocab_scores = (float *)malloc(vocab_size * sizeof(float));
    t->sorted = 0;
    t->sorted_vocab = NULL;
    t->sorted_indices = NULL;

    if (!t->vocab || !t->vocab_scores) {
        fprintf(stderr, "Error: Failed to allocate tokenizer memory\n");
        exit(EXIT_FAILURE);
    }

    /* Initialize with empty strings */
    for (i = 0; i < vocab_size; i++) {
        t->vocab[i] = NULL;
        t->vocab_scores[i] = 0.0f;
    }

    FILE *file = fopen(tokenizer_path, "rb");
    if (!file) {
        fprintf(stderr, "Error: Cannot open tokenizer file '%s'\n", tokenizer_path);
        exit(EXIT_FAILURE);
    }

    /* Read max token length */
    if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
        fprintf(stderr, "Error: Failed to read max_token_length\n");
        fclose(file);
        exit(EXIT_FAILURE);
    }

    /* Read each token */
    int len;
    for (i = 0; i < vocab_size; i++) {
        if (fread(&t->vocab_scores[i], sizeof(float), 1, file) != 1) break;
        if (fread(&len, sizeof(int), 1, file) != 1) break;
        t->vocab[i] = (char *)malloc(len + 1);
        if (!t->vocab[i]) {
            fprintf(stderr, "Error: Failed to allocate token string\n");
            fclose(file);
            exit(EXIT_FAILURE);
        }
        if (len > 0) {
            if ((int)fread(t->vocab[i], 1, len, file) != len) break;
        }
        t->vocab[i][len] = '\0';
    }

    fclose(file);
}

/* ---- Free Tokenizer ---- */

void free_tokenizer(Tokenizer *t) {
    int i;
    if (t->vocab) {
        for (i = 0; i < t->vocab_size; i++) {
            free(t->vocab[i]);
        }
        free(t->vocab);
    }
    free(t->vocab_scores);
    free(t->sorted_vocab);
    free(t->sorted_indices);
}

/* ---- Decode ---- */

const char *decode(const Tokenizer *t, int prev_token, int token) {
    const char *piece = t->vocab[token];
    /* Following BOS token, sentencepiece decoder strips leading space */
    if (prev_token == 1 && piece[0] == ' ') {
        piece++;
    }
    return piece;
}

/* ---- Encode (BPE) ---- */

/* Helper: compare strings for sorting */
static int str_compare(const void *a, const void *b) {
    const char *sa = *(const char **)a;
    const char *sb = *(const char **)b;
    return strcmp(sa, sb);
}

/* Lookup a token string in the vocabulary, return its index or -1 */
static int str_lookup(const char *str, const Tokenizer *t) {
    /* Linear scan - could be optimized with binary search on sorted vocab */
    int i;
    for (i = 0; i < t->vocab_size; i++) {
        if (t->vocab[i] && strcmp(t->vocab[i], str) == 0) {
            return i;
        }
    }
    return -1;
}

void encode(const Tokenizer *t, const char *text, int bos, int eos,
            int *tokens, int *n_tokens) {
    /*
     * BPE encoding:
     * 1. Encode each byte of the input as its own token
     * 2. Repeatedly merge the highest-scoring adjacent pair
     */
    int i;
    *n_tokens = 0;

    if (text == NULL) {
        fprintf(stderr, "Error: cannot encode NULL text\n");
        exit(EXIT_FAILURE);
    }

    /* Add BOS token if requested */
    if (bos) {
        tokens[(*n_tokens)++] = 1; /* BOS token ID = 1 */
    }

    /* Handle empty string */
    if (text[0] == '\0') {
        if (eos) {
            tokens[(*n_tokens)++] = 2; /* EOS token ID = 2 */
        }
        return;
    }

    /* Add a dummy prefix space, as sentencepiece does */
    /* First encode the leading space + first char if possible */
    {
        char tmp[8];
        snprintf(tmp, sizeof(tmp), " %c", text[0]);
        int id = str_lookup(tmp, t);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            /* Fall back: encode space and first char separately */
            int space_id = str_lookup(" ", t);
            if (space_id != -1) {
                tokens[(*n_tokens)++] = space_id;
            }
            /* Encode first character as byte fallback */
            unsigned char byte = (unsigned char)text[0];
            char byte_str[16];
            snprintf(byte_str, sizeof(byte_str), "<0x%02X>", byte);
            int byte_id = str_lookup(byte_str, t);
            if (byte_id != -1) {
                tokens[(*n_tokens)++] = byte_id;
            } else {
                /* Last resort: try single char */
                char ch[2] = {text[0], '\0'};
                int ch_id = str_lookup(ch, t);
                if (ch_id != -1) {
                    tokens[(*n_tokens)++] = ch_id;
                }
            }
        }
    }

    /* Encode remaining characters */
    for (i = 1; text[i] != '\0'; i++) {
        unsigned char byte = (unsigned char)text[i];
        /* Try single character token */
        char ch[2] = {text[i], '\0'};
        int id = str_lookup(ch, t);
        if (id != -1) {
            tokens[(*n_tokens)++] = id;
        } else {
            /* Byte fallback */
            char byte_str[16];
            snprintf(byte_str, sizeof(byte_str), "<0x%02X>", byte);
            id = str_lookup(byte_str, t);
            if (id != -1) {
                tokens[(*n_tokens)++] = id;
            }
        }
    }

    /* BPE merge loop: repeatedly merge highest-scoring adjacent pair */
    char *str_buffer = (char *)malloc(t->max_token_length * 2 + 4);
    if (!str_buffer) {
        fprintf(stderr, "Error: Failed to allocate merge buffer\n");
        exit(EXIT_FAILURE);
    }

    while (1) {
        float best_score = -1e10f;
        int best_id = -1;
        int best_idx = -1;

        /* Find best adjacent pair to merge */
        for (i = 0; i < *n_tokens - 1; i++) {
            /* Build merged string */
            snprintf(str_buffer, t->max_token_length * 2 + 3, "%s%s",
                     t->vocab[tokens[i]], t->vocab[tokens[i + 1]]);
            int id = str_lookup(str_buffer, t);
            if (id != -1 && t->vocab_scores[id] > best_score) {
                best_score = t->vocab_scores[id];
                best_id = id;
                best_idx = i;
            }
        }

        if (best_idx == -1) {
            break; /* No more merges possible */
        }

        /* Merge: replace tokens[best_idx] with merged token, remove tokens[best_idx+1] */
        tokens[best_idx] = best_id;
        for (i = best_idx + 1; i < *n_tokens - 1; i++) {
            tokens[i] = tokens[i + 1];
        }
        (*n_tokens)--;
    }

    free(str_buffer);

    /* Add EOS token if requested */
    if (eos) {
        tokens[(*n_tokens)++] = 2; /* EOS token ID = 2 */
    }
}
