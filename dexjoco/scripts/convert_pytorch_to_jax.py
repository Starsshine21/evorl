#!/usr/bin/env python3
"""
Convert PyTorch checkpoint (from lerobot-train) to OpenPI JAX checkpoint format.
This is the reverse of openpi/examples/convert_jax_model_to_pytorch.py
"""

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file


def convert_pytorch_to_jax(pytorch_state_dict, output_path):
    """Convert PyTorch state dict to JAX nested dict format."""
    
    jax_state = {}
    
    for pytorch_key, tensor in pytorch_state_dict.items():
        # Remove 'model.' prefix
        key = pytorch_key.replace('model.', '', 1)
        
        # Convert torch tensor to numpy
        if isinstance(tensor, torch.Tensor):
            tensor = tensor.cpu().numpy()
        
        # Split key into nested dict parts
        parts = key.split('.')
        
        # Navigate/create nested dict structure
        current = jax_state
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        
        # Set the leaf value
        current[parts[-1]] = tensor
    
    return jax_state


def transpose_for_jax(key, tensor):
    """Apply necessary transpositions when converting from PyTorch to JAX format."""
    
    # Vision patch embedding: PyTorch [out, in, h, w] → JAX [h, w, in, out]
    if 'vision_tower.vision_model.embeddings.patch_embedding.weight' in key:
        return tensor.transpose(2, 3, 1, 0)
    
    # Vision positional embeddings: PyTorch [1, seq, dim] → JAX [seq, dim]
    if 'vision_tower.vision_model.embeddings.position_embedding.weight' in key:
        return tensor.reshape(-1, tensor.shape[-1])
    
    # Vision encoder layers
    if 'vision_tower.vision_model.encoder.layers' in key:
        # LayerNorm: PyTorch [dim] → JAX [dim] (no transpose needed)
        if 'layer_norm' in key:
            return tensor
        
        # MLP: PyTorch [out, in] → JAX [in, out]
        if 'mlp' in key and 'weight' in key:
            return tensor.T
        
        # Attention: PyTorch [num_heads, head_dim, dim] → JAX [num_heads, dim, head_dim]
        if 'self_attn' in key and 'weight' in key:
            if 'out_proj' in key:
                return tensor.reshape(tensor.shape[0], -1, tensor.shape[-1]).transpose(0, 2, 1)
            else:
                return tensor.reshape(-1, tensor.shape[-1]).T
    
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pytorch_ckpt', required=True, help='Path to PyTorch checkpoint directory')
    parser.add_argument('--output_path', required=True, help='Path to save JAX checkpoint')
    args = parser.parse_args()
    
    # Load PyTorch checkpoint
    pytorch_ckpt_path = Path(args.pytorch_ckpt) / 'model.safetensors'
    print(f"Loading PyTorch checkpoint from {pytorch_ckpt_path}")
    pytorch_state_dict = load_file(str(pytorch_ckpt_path))
    print(f"Loaded {len(pytorch_state_dict)} parameters")
    
    # Convert to JAX format
    print("Converting to JAX format...")
    jax_state = {}
    
    for pytorch_key, tensor in pytorch_state_dict.items():
        # Remove 'model.' prefix
        key = pytorch_key.replace('model.', '', 1)
        
        # Convert torch tensor to numpy
        if isinstance(tensor, torch.Tensor):
            tensor = tensor.cpu().numpy()
        
        # Apply transpositions
        tensor = transpose_for_jax(key, tensor)
        
        # Split key into nested dict parts
        parts = key.split('.')
        
        # Navigate/create nested dict structure
        current = jax_state
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        
        # Set the leaf value
        current[parts[-1]] = tensor
    
    # Save as safetensors (intermediate format)
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Flatten the nested dict for safetensors saving
    flat_state = {}
    def flatten(d, prefix=''):
        for k, v in d.items():
            new_key = f"{prefix}/{k}" if prefix else k
            if isinstance(v, dict):
                flatten(v, new_key)
            else:
                flat_state[new_key] = v
    
    flatten(jax_state)
    
    # Save as safetensors
    save_file(flat_state, str(output_path / 'model.safetensors'))
    print(f"Saved JAX checkpoint to {output_path}")
    print(f"Total parameters: {len(flat_state)}")


if __name__ == '__main__':
    main()