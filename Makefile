# ============================================================================
# Makefile - TinyLlama Inference Engine
#
# Build targets:
#   make serial     - Serial-only CPU build
#   make openmp     - OpenMP parallel CPU build
#   make cuda       - CUDA GPU build (serial + CUDA)
#   make benchmark  - Full benchmark build (serial + OpenMP + CUDA)
#   make clean      - Remove build artifacts
# ============================================================================

# Compiler settings
CC       = gcc
NVCC     = nvcc
CFLAGS   = -O3 -Wall -Wextra -I./include
LDFLAGS  = -lm

# Source files
COMMON_SRC = src/utils.c src/model.c src/tokenizer.c src/transformer.c src/main.c
SERIAL_SRC = src/attention_serial.c
OPENMP_SRC = src/attention_openmp.c
CUDA_SRC   = src/attention_cuda.cu

# Output directory
BUILD_DIR = build

# ============================================================================
# Target: serial (CPU single-threaded)
# ============================================================================
serial: $(BUILD_DIR)
	$(CC) $(CFLAGS) -o $(BUILD_DIR)/tinyllama_serial \
		$(COMMON_SRC) $(SERIAL_SRC) \
		$(LDFLAGS)
	@echo ""
	@echo "Built: $(BUILD_DIR)/tinyllama_serial"
	@echo "Usage: $(BUILD_DIR)/tinyllama_serial -m models/model.bin -t models/tokenizer.bin -p \"Hello\" -a serial"

# ============================================================================
# Target: openmp (CPU multi-threaded)
# ============================================================================
openmp: $(BUILD_DIR)
	$(CC) $(CFLAGS) -fopenmp -DUSE_OPENMP -o $(BUILD_DIR)/tinyllama_openmp \
		$(COMMON_SRC) $(SERIAL_SRC) $(OPENMP_SRC) \
		$(LDFLAGS)
	@echo ""
	@echo "Built: $(BUILD_DIR)/tinyllama_openmp"
	@echo "Usage: $(BUILD_DIR)/tinyllama_openmp -m models/model.bin -t models/tokenizer.bin -p \"Hello\" -a openmp"

# ============================================================================
# Target: cuda (GPU accelerated)
# ============================================================================
cuda: $(BUILD_DIR)
	$(NVCC) -O3 -I./include -DUSE_CUDA -o $(BUILD_DIR)/tinyllama_cuda \
		$(COMMON_SRC) $(SERIAL_SRC) $(CUDA_SRC) \
		-Xcompiler "-Wall -O3" $(LDFLAGS)
	@echo ""
	@echo "Built: $(BUILD_DIR)/tinyllama_cuda"
	@echo "Usage: $(BUILD_DIR)/tinyllama_cuda -m models/model.bin -t models/tokenizer.bin -p \"Hello\" -a cuda"

# ============================================================================
# Target: benchmark (all methods in one binary)
# ============================================================================
benchmark: $(BUILD_DIR)
	$(NVCC) -O3 -I./include -DUSE_CUDA -DUSE_OPENMP -Xcompiler "-fopenmp -Wall -O3" \
		-o $(BUILD_DIR)/tinyllama_benchmark \
		$(COMMON_SRC) $(SERIAL_SRC) $(OPENMP_SRC) $(CUDA_SRC) \
		$(LDFLAGS) -lgomp
	@echo ""
	@echo "Built: $(BUILD_DIR)/tinyllama_benchmark"
	@echo "Usage: $(BUILD_DIR)/tinyllama_benchmark -m models/model.bin -t models/tokenizer.bin -p \"Once upon a time\" -a benchmark"

# ============================================================================
# Target: benchmark_cpu (serial + openmp only, no CUDA required)
# ============================================================================
benchmark_cpu: $(BUILD_DIR)
	$(CC) $(CFLAGS) -fopenmp -DUSE_OPENMP -o $(BUILD_DIR)/tinyllama_benchmark_cpu \
		$(COMMON_SRC) $(SERIAL_SRC) $(OPENMP_SRC) \
		$(LDFLAGS)
	@echo ""
	@echo "Built: $(BUILD_DIR)/tinyllama_benchmark_cpu"
	@echo "Usage: $(BUILD_DIR)/tinyllama_benchmark_cpu -m models/model.bin -t models/tokenizer.bin -p \"Once upon a time\" -a benchmark"

# ============================================================================
# Build directory
# ============================================================================
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# ============================================================================
# Clean
# ============================================================================
clean:
	rm -rf $(BUILD_DIR)
	@echo "Cleaned build directory."

# ============================================================================
# Help
# ============================================================================
help:
	@echo "TinyLlama Inference Engine - Build Targets"
	@echo "==========================================="
	@echo ""
	@echo "  make serial         Build serial (single-thread CPU) version"
	@echo "  make openmp         Build OpenMP (multi-thread CPU) version"
	@echo "  make cuda           Build CUDA (GPU) version"
	@echo "  make benchmark      Build full benchmark (serial + OpenMP + CUDA)"
	@echo "  make benchmark_cpu  Build CPU-only benchmark (serial + OpenMP)"
	@echo "  make clean          Remove build artifacts"
	@echo "  make help           Show this help"
	@echo ""
	@echo "Prerequisites:"
	@echo "  - GCC with OpenMP support"
	@echo "  - NVIDIA CUDA toolkit (for cuda/benchmark targets)"
	@echo "  - Model files in models/ directory"
	@echo "    Run: python scripts/download_model.py"
	@echo "    Then: python scripts/export_model.py"

.PHONY: serial openmp cuda benchmark benchmark_cpu clean help
