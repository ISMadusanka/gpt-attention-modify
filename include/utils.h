/*
 * utils.h - Utility functions for the inference engine
 *
 * Provides timing, math operations (rmsnorm, softmax, matmul),
 * and sampling functions.
 */

#ifndef UTILS_H
#define UTILS_H

#include <math.h>

/* ---- Timing ---- */

/* Returns current time in milliseconds (high resolution) */
double get_time_ms(void);

/* ---- Math Operations ---- */

/* RMS Normalization: o = x * weight / rms(x) */
void rmsnorm(float *o, const float *x, const float *weight, int size);

/* Softmax in-place over x[0..size-1] */
void softmax(float *x, int size);

/* Matrix-vector multiply: xout = W @ x, where W is (d, n) row-major */
void matmul(float *xout, const float *x, const float *w, int n, int d);

/* ---- Sampling ---- */

/* Return index of max value in array */
int argmax(const float *v, int n);

/* Sample from probability distribution with temperature */
int sample(const float *probabilities, int n);

/* Sample with top-p (nucleus) sampling */
int sample_topp(const float *probabilities, int n, float topp, unsigned long long *rng_state);

/* Simple random number generator */
unsigned int random_u32(unsigned long long *state);
float random_f32(unsigned long long *state);

#endif /* UTILS_H */
