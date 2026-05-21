#!/usr/bin/env python3
"""
Download TinyLlama-1.1B-Chat model from HuggingFace.

Usage:
    python scripts/download_model.py

Requirements:
    pip install torch transformers sentencepiece
"""

import os
import sys

def main():
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("Error: Please install required packages:")
        print("  pip install torch transformers sentencepiece")
        sys.exit(1)

    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    save_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "hf_model")

    os.makedirs(save_dir, exist_ok=True)

    print(f"Downloading {model_name}...")
    print(f"Saving to {save_dir}")
    print("This may take a while (~2.2GB)...")

    # Download tokenizer
    print("\n[1/2] Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(save_dir)
    print("Tokenizer saved.")

    # Download model
    print("\n[2/2] Downloading model weights...")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="float32")
    model.save_pretrained(save_dir)
    print("Model saved.")

    print(f"\nDone! Model saved to: {save_dir}")
    print(f"Next step: python scripts/export_model.py")

if __name__ == "__main__":
    main()
