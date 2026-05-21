#!/usr/bin/env python3
"""
Export TinyLlama model from HuggingFace format to flat binary format for C inference.

Produces:
    models/model.bin     - Model weights in flat binary format
    models/tokenizer.bin - Tokenizer vocabulary

Binary format (model.bin):
    Header: 7 x int32 (dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, max_seq_len)
    Followed by weights in fp32, in order:
        token_embedding_table  (vocab_size * dim)
        rms_att_weight         (n_layers * dim)
        wq                     (n_layers * dim * n_heads * head_dim)
        wk                     (n_layers * dim * n_kv_heads * head_dim)
        wv                     (n_layers * dim * n_kv_heads * head_dim)
        wo                     (n_layers * n_heads * head_dim * dim)
        rms_ffn_weight         (n_layers * dim)
        w1                     (n_layers * hidden_dim * dim)
        w2                     (n_layers * dim * hidden_dim)
        w3                     (n_layers * hidden_dim * dim)
        rms_final_weight       (dim)
        freq_cis_real          (max_seq_len * head_dim / 2)
        freq_cis_imag          (max_seq_len * head_dim / 2)
        wcls                   (vocab_size * dim) [if not tied with embedding]

Binary format (tokenizer.bin):
    max_token_length: int32
    For each token in vocab:
        score: float32
        len:   int32
        bytes: char[len]

Usage:
    python scripts/export_model.py
"""

import os
import sys
import struct
import numpy as np

def main():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        print("Error: Please install required packages:")
        print("  pip install torch transformers sentencepiece")
        sys.exit(1)

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    hf_dir = os.path.join(base_dir, "models", "hf_model")
    out_dir = os.path.join(base_dir, "models")

    if not os.path.exists(hf_dir):
        print(f"Error: HuggingFace model not found at {hf_dir}")
        print("Run 'python scripts/download_model.py' first.")
        sys.exit(1)

    os.makedirs(out_dir, exist_ok=True)

    # Load model
    print("Loading HuggingFace model...")
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.float32)
    config = model.config

    # Extract config
    dim = config.hidden_size
    hidden_dim = config.intermediate_size
    n_layers = config.num_hidden_layers
    n_heads = config.num_attention_heads
    n_kv_heads = getattr(config, 'num_key_value_heads', n_heads)
    vocab_size = config.vocab_size
    max_seq_len = getattr(config, 'max_position_embeddings', 2048)
    head_dim = dim // n_heads

    print(f"Model config:")
    print(f"  dim          = {dim}")
    print(f"  hidden_dim   = {hidden_dim}")
    print(f"  n_layers     = {n_layers}")
    print(f"  n_heads      = {n_heads}")
    print(f"  n_kv_heads   = {n_kv_heads}")
    print(f"  head_dim     = {head_dim}")
    print(f"  vocab_size   = {vocab_size}")
    print(f"  max_seq_len  = {max_seq_len}")

    # Check if lm_head weights are tied with embeddings
    sd = model.state_dict()
    shared_classifier = torch.equal(
        sd.get("model.embed_tokens.weight", torch.tensor([])),
        sd.get("lm_head.weight", torch.tensor([0]))
    ) if "lm_head.weight" in sd else True

    print(f"  shared_cls   = {shared_classifier}")

    # ----- Export model.bin -----
    model_path = os.path.join(out_dir, "model.bin")
    print(f"\nExporting model weights to {model_path}...")

    with open(model_path, "wb") as f:
        # Write header
        # If shared classifier, write vocab_size as positive; otherwise negative
        header_vocab = vocab_size if shared_classifier else -vocab_size
        header = struct.pack("iiiiiii", dim, hidden_dim, n_layers, n_heads, n_kv_heads, header_vocab, max_seq_len)
        f.write(header)

        # Helper to write a tensor
        def write_tensor(tensor, name=""):
            data = tensor.detach().cpu().numpy().astype(np.float32)
            print(f"  Writing {name}: shape={data.shape}, size={data.nbytes / 1024 / 1024:.1f}MB")
            f.write(data.tobytes())

        # 1. Token embedding table
        write_tensor(sd["model.embed_tokens.weight"], "token_embedding_table")

        # 2. RMS attention weights (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.input_layernorm.weight"], f"rms_att_weight[{i}]")

        # 3. Wq (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.self_attn.q_proj.weight"], f"wq[{i}]")

        # 4. Wk (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.self_attn.k_proj.weight"], f"wk[{i}]")

        # 5. Wv (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.self_attn.v_proj.weight"], f"wv[{i}]")

        # 6. Wo (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.self_attn.o_proj.weight"], f"wo[{i}]")

        # 7. RMS FFN weights (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.post_attention_layernorm.weight"], f"rms_ffn_weight[{i}]")

        # 8. W1 / gate_proj (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.mlp.gate_proj.weight"], f"w1[{i}]")

        # 9. W2 / down_proj (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.mlp.down_proj.weight"], f"w2[{i}]")

        # 10. W3 / up_proj (per layer)
        for i in range(n_layers):
            write_tensor(sd[f"model.layers.{i}.mlp.up_proj.weight"], f"w3[{i}]")

        # 11. Final RMS norm weight
        write_tensor(sd["model.norm.weight"], "rms_final_weight")

        # 12. Precompute RoPE freq_cis
        # freq_cis = e^(i * theta) where theta = 1 / (10000^(2k/head_dim))
        rope_theta = getattr(config, 'rope_theta', 10000.0)
        freqs = 1.0 / (rope_theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        t = np.arange(max_seq_len, dtype=np.float32)
        freqs_outer = np.outer(t, freqs)  # (max_seq_len, head_dim/2)

        freq_cis_real = np.cos(freqs_outer).astype(np.float32)
        freq_cis_imag = np.sin(freqs_outer).astype(np.float32)

        write_tensor(torch.from_numpy(freq_cis_real), "freq_cis_real")
        write_tensor(torch.from_numpy(freq_cis_imag), "freq_cis_imag")

        # 13. Classifier weights (if not shared)
        if not shared_classifier:
            write_tensor(sd["lm_head.weight"], "wcls")

    file_size = os.path.getsize(model_path)
    print(f"\nModel exported: {model_path} ({file_size / 1024 / 1024:.1f} MB)")

    # ----- Export tokenizer.bin -----
    tokenizer_path = os.path.join(out_dir, "tokenizer.bin")
    print(f"\nExporting tokenizer to {tokenizer_path}...")

    tokenizer = AutoTokenizer.from_pretrained(hf_dir)

    with open(tokenizer_path, "wb") as f:
        # Find max token length
        tokens = []
        for i in range(vocab_size):
            if i < len(tokenizer):
                try:
                    t = tokenizer.convert_ids_to_tokens(i)
                    if t is None:
                        t = ""
                    # Handle sentencepiece encoding: replace ▁ with space
                    t = t.replace("▁", " ")
                    # Encode to bytes
                    t_bytes = t.encode("utf-8")
                except Exception:
                    t_bytes = b""
            else:
                t_bytes = b""
            # Score: use index as fallback score (lower = more common)
            tokens.append((float(-i), t_bytes))

        max_token_len = max(len(t[1]) for t in tokens) if tokens else 0
        f.write(struct.pack("i", max_token_len))

        for score, t_bytes in tokens:
            f.write(struct.pack("f", score))
            f.write(struct.pack("i", len(t_bytes)))
            f.write(t_bytes)

    print(f"Tokenizer exported: {tokenizer_path}")
    print(f"\nAll done! You can now build and run the C inference engine.")

if __name__ == "__main__":
    main()
