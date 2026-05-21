/*
 * utils.c - Utility functions implementation
 *
 * Provides timing, math operations, and sampling functions.
 */

#include "utils.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* ---- Platform-specific timing ---- */
#ifdef _WIN32
#include <windows.h>
double get_time_ms(void) {
    LARGE_INTEGER freq, counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (double)counter.QuadPart / (double)freq.QuadPart * 1000.0;
}
#else
#include <sys/time.h>
double get_time_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}
#endif

/* ---- Math Operations ---- */

void rmsnorm(float *o, const float *x, const float *weight, int size) {
    /* Calculate sum of squares */
    float ss = 0.0f;
    int j;
    for (j = 0; j < size; j++) {
        ss += x[j] * x[j];
    }
    ss /= size;
    ss += 1e-5f;
    ss = 1.0f / sqrtf(ss);
    /* Normalize and scale */
    for (j = 0; j < size; j++) {
        o[j] = weight[j] * (ss * x[j]);
    }
}

void softmax(float *x, int size) {
    /* Find max for numerical stability */
    float max_val = x[0];
    int i;
    for (i = 1; i < size; i++) {
        if (x[i] > max_val) max_val = x[i];
    }
    /* Exp and sum */
    float sum = 0.0f;
    for (i = 0; i < size; i++) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    /* Normalize */
    for (i = 0; i < size; i++) {
        x[i] /= sum;
    }
}

void matmul(float *xout, const float *x, const float *w, int n, int d) {
    /*
     * W (d, n) @ x (n,) = xout (d,)
     * W is stored row-major, each row is n elements
     */
    int i;
    #ifdef _OPENMP
    #pragma omp parallel for private(i)
    #endif
    for (i = 0; i < d; i++) {
        float val = 0.0f;
        int j;
        for (j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

/* ---- Sampling Functions ---- */

int argmax(const float *v, int n) {
    int max_i = 0;
    float max_val = v[0];
    int i;
    for (i = 1; i < n; i++) {
        if (v[i] > max_val) {
            max_val = v[i];
            max_i = i;
        }
    }
    return max_i;
}

unsigned int random_u32(unsigned long long *state) {
    /* xorshift64s */
    *state ^= *state >> 12;
    *state ^= *state << 25;
    *state ^= *state >> 27;
    return (unsigned int)((*state * 0x2545F4914F6CDD1Dull) >> 32);
}

float random_f32(unsigned long long *state) {
    return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(const float *probabilities, int n) {
    /* Sample index from probabilities (they must sum to 1) */
    unsigned long long rng = 42;
    float r = random_f32(&rng);
    float cdf = 0.0f;
    int i;
    for (i = 0; i < n; i++) {
        cdf += probabilities[i];
        if (r < cdf) return i;
    }
    return n - 1;
}

/* Comparison function for top-p sampling */
typedef struct {
    float prob;
    int index;
} ProbIndex;

static int compare_prob_index(const void *a, const void *b) {
    const ProbIndex *pa = (const ProbIndex *)a;
    const ProbIndex *pb = (const ProbIndex *)b;
    if (pa->prob > pb->prob) return -1;
    if (pa->prob < pb->prob) return 1;
    return 0;
}

int sample_topp(const float *probabilities, int n, float topp, unsigned long long *rng_state) {
    /*
     * Top-p (nucleus) sampling:
     * Sort probabilities descending, keep smallest set with cumulative prob >= topp
     */
    int n0 = 0;
    float cutoff = (1.0f - topp) / (n - 1);
    int i;

    /* Count candidates above cutoff */
    ProbIndex *probindex = (ProbIndex *)malloc(n * sizeof(ProbIndex));
    for (i = 0; i < n; i++) {
        if (probabilities[i] >= cutoff) {
            probindex[n0].index = i;
            probindex[n0].prob = probabilities[i];
            n0++;
        }
    }

    /* Sort by probability descending */
    qsort(probindex, n0, sizeof(ProbIndex), compare_prob_index);

    /* Truncate to top-p cumulative probability */
    float cumulative_prob = 0.0f;
    int last_idx = n0 - 1;
    for (i = 0; i < n0; i++) {
        cumulative_prob += probindex[i].prob;
        if (cumulative_prob > topp) {
            last_idx = i;
            break;
        }
    }

    /* Sample from truncated distribution */
    float r = random_f32(rng_state) * cumulative_prob;
    float cdf = 0.0f;
    for (i = 0; i <= last_idx; i++) {
        cdf += probindex[i].prob;
        if (r < cdf) {
            int result = probindex[i].index;
            free(probindex);
            return result;
        }
    }

    int result = probindex[last_idx].index;
    free(probindex);
    return result;
}
