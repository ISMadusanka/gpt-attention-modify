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
    -p "Hello, how are you?" -n 32 -a benchmark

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
| `-a <mode>` | `serial`, `openmp`, `cuda`, `benchmark` | `benchmark` |
| `-T <float>` | Temperature (0.0 = greedy) | 1.0 |
| `-P <float>` | Top-p nucleus sampling | 0.9 |
| `-s <int>` | Random seed (0 = time-based) | 0 |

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
╔══════════════════════════════════════════════════════════╗
║           BENCHMARK RESULTS COMPARISON                   ║
╠════════════════╦══════════════╦════════════╦═════════════╣
║ Method         ║ Total Time   ║ Tokens/sec ║ Speedup     ║
╠════════════════╬══════════════╬════════════╬═════════════╣
║ Serial         ║  45230.00 ms ║     2.83   ║     1.00x   ║
║ OpenMP (1T)    ║  45500.00 ms ║     2.81   ║     0.99x   ║
║ OpenMP (2T)    ║  23100.00 ms ║     5.54   ║     1.96x   ║
║ OpenMP (4T)    ║  12670.00 ms ║    10.10   ║     3.57x   ║
║ OpenMP (8T)    ║   7500.00 ms ║    17.06   ║     6.03x   ║
║ OpenMP (12T)   ║   5800.00 ms ║    22.06   ║     7.80x   ║
║ CUDA           ║   3410.00 ms ║    37.54   ║    13.26x   ║
╚════════════════╩══════════════╩════════════╩═════════════╝
```

*Actual numbers depend on your hardware.*

## License

This project is for educational purposes.
