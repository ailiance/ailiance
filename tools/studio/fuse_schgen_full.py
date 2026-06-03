#!/usr/bin/env python3
"""Fuse SchGen LoRA (attention r=8 + experts r=256) into MLX fp16 base.

Inputs:
  --base  : path to MLX fp16 base (e.g. gpt-oss-20b-MLX-fp16)
  --adapter : path to HF PEFT adapter dir (microsoft-SchGen)
  --out   : output path for fused model

LoRA math: W_eff = W + (B @ A) * (alpha / r)
  - attention modules q/k/v/o: r=8, alpha=16 -> scale=2.0
  - experts down_proj: r=256, alpha=16 -> scale=16/256=0.0625
  - experts gate_up_proj: split B by interleaving B[::2] (gate) and B[1::2] (up).
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

# Target layers for experts (per adapter_config)
EXPERT_LAYERS = [7, 15, 23]

# Default scales
ATTN_R, ATTN_ALPHA = 8, 16   # scale = 2.0
EXP_R, EXP_ALPHA = 256, 16   # scale = 0.0625


def load_adapter(adapter_path: Path) -> dict:
    """Load adapter safetensors into dict of torch fp32 tensors."""
    p = adapter_path / "adapter_model.safetensors"
    out = {}
    with safe_open(str(p), framework="pt") as f:
        for k in f.keys():
            out[k] = f.get_tensor(k).to(torch.float32)
    return out


def build_attn_deltas(adapter: dict) -> dict:
    """key 'model.layers.L.self_attn.{q,k,v,o}_proj.weight' -> delta(out,in) fp32"""
    scale = ATTN_ALPHA / ATTN_R
    deltas = {}
    for k, v in adapter.items():
        if "self_attn" not in k or "lora_A" not in k:
            continue
        b_key = k.replace("lora_A", "lora_B")
        if b_key not in adapter:
            continue
        A = v                # (r, in)
        B = adapter[b_key]   # (out, r)
        dW = (B @ A) * scale  # (out, in)
        # Strip 'base_model.model.' prefix and '.lora_A.weight' suffix; add '.weight'
        clean = k.replace("base_model.model.", "")
        clean = clean.replace(".lora_A.weight", ".weight")
        deltas[clean] = dW
    return deltas


def build_expert_deltas(adapter: dict) -> dict:
    """
    Returns dict mapping:
      'model.layers.L.mlp.experts.gate_proj.weight' -> dW_gate (2880, 2880)
      'model.layers.L.mlp.experts.up_proj.weight'   -> dW_up   (2880, 2880)
      'model.layers.L.mlp.experts.down_proj.weight' -> dW_down (2880, 2880)
    Each delta is to be ADDED to every expert slice (broadcast across E).
    """
    scale = EXP_ALPHA / EXP_R
    out = {}
    for L in EXPERT_LAYERS:
        prefix = f"base_model.model.model.layers.{L}.mlp.experts"
        # gate_up_proj (via base_layer keys)
        A_gu = adapter[f"{prefix}.base_layer.lora_A.weight"]  # (256, 2880)
        B_gu = adapter[f"{prefix}.base_layer.lora_B.weight"]  # (5760, 256)
        dW_gu = (B_gu @ A_gu) * scale  # (5760, 2880)
        # interleaved split: rows ::2 -> gate, rows 1::2 -> up
        dW_gate = dW_gu[::2, :].contiguous()
        dW_up = dW_gu[1::2, :].contiguous()
        # down_proj
        A_d = adapter[f"{prefix}.lora_A.weight"]  # (256, 2880)
        B_d = adapter[f"{prefix}.lora_B.weight"]  # (2880, 256)
        dW_down = (B_d @ A_d) * scale  # (2880, 2880)
        out[f"model.layers.{L}.mlp.experts.gate_proj.weight"] = dW_gate
        out[f"model.layers.{L}.mlp.experts.up_proj.weight"] = dW_up
        out[f"model.layers.{L}.mlp.experts.down_proj.weight"] = dW_down
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = Path(args.base)
    adp = Path(args.adapter)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"refuse: {out} exists")

    print(f"[INFO] loading adapter {adp}")
    adapter = load_adapter(adp)
    print(f"[INFO]   {len(adapter)} adapter tensors")
    attn_deltas = build_attn_deltas(adapter)
    exp_deltas = build_expert_deltas(adapter)
    print(f"[INFO]   {len(attn_deltas)} attention deltas, {len(exp_deltas)} expert deltas")

    print(f"[INFO] loading base index {base}")
    with open(base / "model.safetensors.index.json") as f:
        index = json.load(f)
    weight_map = index["weight_map"]

    # Group tensors by source file
    by_file = {}
    for tk, fn in weight_map.items():
        by_file.setdefault(fn, []).append(tk)

    out.mkdir(parents=True)
    print(f"[INFO] writing to {out}")

    n_fused_attn = 0
    n_fused_exp = 0

    for fn, tks in sorted(by_file.items()):
        src = base / fn
        dst = out / fn
        print(f"[INFO]   shard {fn}  ({len(tks)} tensors)")
        tensors = {}
        with safe_open(str(src), framework="pt") as f:
            for tk in tks:
                t = f.get_tensor(tk)
                # Attention fuse
                if tk in attn_deltas:
                    dW = attn_deltas[tk].to(t.dtype)
                    t = t + dW
                    n_fused_attn += 1
                # Expert fuse: broadcast across E
                elif tk in exp_deltas:
                    dW = exp_deltas[tk].to(t.dtype)  # (out, in)
                    # t shape (E, out, in); add dW to each expert
                    t = t + dW.unsqueeze(0)  # broadcast
                    n_fused_exp += 1
                tensors[tk] = t.contiguous()
        save_file(tensors, str(dst), metadata={"format": "pt"})

    print(f"[INFO] fused {n_fused_attn} attention tensors, {n_fused_exp} expert tensors")

    # Copy non-weight files
    for fname in [
        "model.safetensors.index.json",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "README.md",
        "special_tokens_map.json",
    ]:
        p = base / fname
        if p.exists():
            shutil.copy(p, out / fname)
    print("[INFO] done")


if __name__ == "__main__":
    main()
