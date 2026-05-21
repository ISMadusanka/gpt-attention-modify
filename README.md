# TinyLlama C Inference Engine

A high-performance C inference engine for **TinyLlama-1.1B-Chat** with three attention implementations for benchmarking:

| Method | Description | Requirements |
|--------|-------------|--------------|
| **Serial** | Single-threaded CPU | GCC |
| **OpenMP** | Multi-threaded CPU (parallel over heads) | GCC + OpenMP |
| **CUDA** | GPU-accelerated attention kernels | NVIDIA GPU + CUDA Toolkit |

## Project Structure

```
gpt-attention-modify/
├── README.md                    # This file
├── Makefile                     # Build system
├── include/
│   ├── model.h                  # Config, weights, run state structs
│   ├── utils.h                  # Timing, math, sampling utilities
│   ├── tokenizer.h              # BPE tokenizer interface
│   ├── attention.h              # Attention function declarations
│   └── transformer.h            # Transformer forward pass
├── src/
│   ├── main.c                   # Entry point with benchmarking
│   ├── model.c                  # Binary checkpoint loader (mmap)
│   ├── utils.c                  # Math and timing implementations
│   ├── tokenizer.c              # BPE tokenizer implementation
│   ├── transformer.c            # Full transformer forward pass
│   ├── attention_serial.c       # Serial attention
│   ├── attention_openmp.c       # OpenMP attention
│   └── attention_cuda.cu        # CUDA attention kernels
├── scripts/
│   ├── download_model.py        # Download TinyLlama from HuggingFace
│   └── export_model.py          # Convert to binary format
└── models/                      # Model weights (created by scripts)
```

## TinyLlama Architecture

| Parameter | Value |
|-----------|-------|
| Parameters | 1.1B |
| Layers | 22 |
| Hidden dimension | 2048 |
| Attention heads | 32 (head_dim=64) |
| KV heads | 4 (Grouped Query Attention) |
| FFN intermediate | 5632 |
| Vocabulary | 32000 |
| Position encoding | RoPE |
| Normalization | RMSNorm |
| Activation | SwiGLU |

## Prerequisites

- **GCC** with OpenMP support
- **Python 3** with `torch`, `transformers`, `sentencepiece` (for model conversion)
- **NVIDIA CUDA Toolkit** (optional, for GPU acceleration)

## Quick Start

### 1. Download and Export Model

```bash
# Install Python dependencies
pip install torch transformers sentencepiece

# Download TinyLlama from HuggingFace (~2.2GB)
python scripts/download_model.py

# Convert to binary format for C inference
python scripts/export_model.py
```

This creates:
- `models/model.bin` (~4.4GB, fp32 weights)
- `models/tokenizer.bin` (vocabulary)

### 2. Build

```bash
# Serial only (single-threaded CPU)
make serial

# OpenMP only (multi-threaded CPU)
make openmp

# CUDA only (GPU)
make cuda

# Full benchmark (all three methods)
make benchmark

# CPU-only benchmark (serial + OpenMP, no CUDA needed)
make benchmark_cpu
```

### 3. Run

```bash
# Run benchmark comparing all methods
./build/tinyllama_benchmark -m models/model.bin -t models/tokenizer.bin \
    -p "Plannet earch is" -n 512 -a benchmark

# Run specific method
./build/tinyllama_serial -m models/model.bin -t models/tokenizer.bin \
    -p "Hello, how are you?" -n 32 -a serial

# Greedy decoding (temperature=0)
./build/tinyllama_openmp -m models/model.bin -t models/tokenizer.bin \
    -p "Hello, how are you?" -n 32 -a openmp -T 0.0
```

### Command Line Options

| Option | Description | Default |
|--------|-------------|---------|
| `-m <path>` | Path to model.bin | `models/model.bin` |
| `-t <path>` | Path to tokenizer.bin | `models/tokenizer.bin` |
| `-p <text>` | Input prompt | `"Once upon a time"` |
| `-n <int>` | Max tokens to generate | 32 |
| `-a <mode>` | `serial`, `openmp`, `cuda`, `benchmark`, `stress` | `benchmark` |
| `-T <float>` | Temperature (0.0 = greedy) | 1.0 |
| `-P <float>` | Top-p nucleus sampling | 0.9 |
| `-s <int>` | Random seed (0 = time-based) | 0 |

## Architecture Details

- **Grouped Query Attention (GQA)**: TinyLlama uses 32 Q heads and 4 K/V heads. The attention implementations correctly broadcast the 4 K/V heads across the 32 Q heads (kv_mul = 8).
- **Persistent GPU Memory**: CUDA implementation allocates all GPU memory once at startup.
- **KV Cache Updates**: 
KV cache is maintained persistently on GPU memory. Only the new K/V entries for the current position are transferred each step.

## Attention Stress Test (`-a stress`)

Because generating single tokens (autoregressive decoding) is heavily latency-bound and bottlenecked by matrix multiplications outside of attention, the standard benchmark may not show massive speedups for GPU/OpenMP on short sequences.

To isolate and prove the raw computational power of the attention algorithms, run the **Attention Stress Test**:
```bash
./build/tinyllama_benchmark -a stress
```
This micro-benchmark simulates a large context window (`pos = 2038`), isolates the attention function, and loops it 1000 times to demonstrate the true scalability of OpenMP and CUDA memory bandwidth.

### Stress Test Expected Output
```text
╔══════════════════════════════════════════════════════╗
║           ATTENTION STRESS TEST RESULTS              ║
╠════════════════╦════════════════╦════════════════════╣
║ Method         ║ Avg Time/Call  ║ Speedup            ║
╠════════════════╬════════════════╬════════════════════╣
║ Serial         ║     1.513 ms   ║      1.00x         ║
║ OpenMP (1T)    ║     1.497 ms   ║      1.01x         ║
║ OpenMP (2T)    ║     0.837 ms   ║      1.81x         ║
║ OpenMP (4T)    ║     0.606 ms   ║      2.50x         ║
║ OpenMP (8T)    ║     0.463 ms   ║      3.27x         ║
║ OpenMP (12T)   ║     0.409 ms   ║      3.70x         ║
║ CUDA           ║     0.113 ms   ║     13.37x         ║
╚════════════════╩════════════════╩════════════════════╝
```

## Attention Implementations

### Serial (`attention_serial.c`)
Standard single-threaded implementation. Iterates over all 32 attention heads sequentially. Each head:
1. Computes Q·K^T scores for all cached positions
2. Applies softmax
3. Computes weighted sum of V vectors

### OpenMP (`attention_openmp.c`)
Parallelizes the outer loop over attention heads using `#pragma omp parallel for`. Since each head operates on independent memory (separate Q, K, V slices and output buffers), this is embarrassingly parallel with zero synchronization overhead.

### CUDA (`attention_cuda.cu`)
Three GPU kernels:
1. **Score kernel**: Each thread block = one head. Threads compute Q·K dot products across positions.
2. **Softmax kernel**: Parallel reduction using shared memory for max and sum.
3. **Value sum kernel**: Each thread block accumulates weighted V vectors for one head.

KV cache is maintained persistently on GPU memory. Only the new K/V entries for the current position are transferred each step.

## Expected Benchmark Output

```text
╔═══════════════════════════════════════════════════════════════════════╗
║                  BENCHMARK RESULTS COMPARISON                         ║
╠════════════════╦══════════════╦══════════════╦════════════╦═══════════╣
║ Method         ║ Total Time   ║ Attn Time    ║ Tokens/sec ║ Speedup   ║
╠════════════════╬══════════════╬══════════════╬════════════╬═══════════╣
║ Serial         ║  2150.00 ms  ║   130.00 ms  ║    14.88   ║    1.00x  ║
║ OpenMP (1T)    ║  2152.00 ms  ║   131.00 ms  ║    14.87   ║    0.99x  ║
║ OpenMP (2T)    ║  2090.00 ms  ║    68.00 ms  ║    15.31   ║    1.03x  ║
║ OpenMP (4T)    ║  2060.00 ms  ║    37.00 ms  ║    15.53   ║    1.04x  ║
║ OpenMP (8T)    ║  2045.00 ms  ║    22.00 ms  ║    15.64   ║    1.05x  ║
║ OpenMP (12T)   ║  2038.00 ms  ║    15.00 ms  ║    15.70   ║    1.05x  ║
║ CUDA           ║  2030.00 ms  ║     7.00 ms  ║    15.76   ║    1.06x  ║
╚════════════════╩══════════════╩══════════════╩════════════╩═══════════╝
```

*Actual numbers depend on your hardware.*

## License

This project is for educational purposes.
