#!/usr/bin/env python3
"""
Convert OpenPI JAX checkpoint to PyTorch checkpoint for lerobot.
Uses CPU to avoid GPU OOM.
"""

import argparse
import os
import sys
from pathlib import Path

# Force CPU before importing JAX
os.environ["JAX_PLATFORM_NAME"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import numpy as np
import torch
from safetensors.torch import save_file


def load_jax_checkpoint_cpu(checkpoint_dir):
    """Load JAX checkpoint using orbax on CPU."""
    import orbax.checkpoint as ocp
    
    checkpoint_dir = Path(checkpoint_dir)
    
    # Check if this is a final checkpoint (has params/ directory directly)
    if (checkpoint_dir / 'params').exists():
        print(f"Loading final checkpoint from {checkpoint_dir}")
        checkpointer = ocp.Checkpointer(ocp.PyTreeCheckpointHandler())
        state = checkpointer.restore(str(checkpoint_dir))
    else:
        # Find the step directory (e.g., 9999)
        step_dir = None
        for d in checkpoint_dir.iterdir():
            if d.is_dir() and d.name.isdigit():
                step_dir = d
                break
        
        if step_dir is None:
            raise FileNotFoundError(f"No step directory found in {checkpoint_dir}")
        
        print(f"Loading checkpoint from {step_dir}")
        checkpointer = ocp.Checkpointer(ocp.PyTreeCheckpointHandler())
        state = checkpointer.restore(str(step_dir))
    
    return state


def convert_jax_to_pytorch_state(jax_state, config_name="click_mouse"):
    """Convert JAX state dict to PyTorch state dict with proper key mapping."""
    
    pytorch_state = {}
    
    def process_dict(jax_dict, pytorch_prefix=""):
        for key, value in jax_dict.items():
            new_key = f"{pytorch_prefix}/{key}" if pytorch_prefix else key
            
            if isinstance(value, dict):
                process_dict(value, new_key)
            elif isinstance(value, np.ndarray):
                # Convert numpy array to torch tensor
                tensor = torch.from_numpy(value.copy())
                
                # Apply transpositions based on key name
                tensor = apply_transpositions(new_key, tensor)
                
                # Convert key format: "a/b/c" -> "a.b.c"
                pytorch_key = new_key.replace("/", ".")
                
                pytorch_state[pytorch_key] = tensor
    
    process_dict(jax_state)
    return pytorch_state


def apply_transpositions(key, tensor):
    """Apply necessary transpositions when converting from JAX to PyTorch format."""
    
    # Vision patch embedding: JAX [H, W, In, Out] → PyTorch [Out, In, H, W]
    if 'vision_tower' in key and 'patch_embedding' in key and 'weight' in key:
        if tensor.ndim == 4:
            return tensor.permute(3, 2, 0, 1)
    
    # Vision positional embeddings: JAX [seq, dim] → PyTorch [1, seq, dim]
    if 'vision_tower' in key and 'position_embedding' in key and 'weight' in key:
        if tensor.ndim == 2:
            return tensor.unsqueeze(0)
    
    # Vision encoder layers
    if 'vision_tower' in key and 'encoder' in key:
        # LayerNorm weights: no transpose needed
        if 'layer_norm' in key:
            return tensor
        
        # MLP weights: JAX [In, Out] → PyTorch [Out, In]
        if 'mlp' in key and 'weight' in key:
            return tensor.T
        
        # Attention weights
        if 'self_attn' in key and 'weight' in key:
            if 'out_proj' in key:
                # JAX [num_heads, dim, head_dim] → PyTorch [num_heads, head_dim, dim]
                if tensor.ndim == 3:
                    return tensor.transpose(1, 2)
            else:
                # JAX [num_heads, dim, head_dim] → PyTorch [num_heads, head_dim, dim]
                if tensor.ndim == 3:
                    return tensor.transpose(1, 2)
    
    # Gemma expert layers
    if 'gemma_expert' in key:
        # LayerNorm: no transpose
        if 'layernorm' in key.lower() or 'layer_norm' in key.lower():
            return tensor
        
        # MLP: JAX [In, Out] → PyTorch [Out, In]
        if 'mlp' in key and 'weight' in key:
            return tensor.T
        
        # Attention
        if 'self_attn' in key and 'weight' in key:
            if 'out_proj' in key:
                if tensor.ndim == 3:
                    return tensor.transpose(1, 2)
            else:
                if tensor.ndim == 3:
                    return tensor.transpose(1, 2)
    
    # PaliGemma language model
    if 'paligemma' in key and 'language_model' in key:
        if 'layernorm' in key.lower() or 'layer_norm' in key.lower():
            return tensor
        if 'mlp' in key and 'weight' in key:
            return tensor.T
        if 'self_attn' in key and 'weight' in key:
            if 'out_proj' in key:
                if tensor.ndim == 3:
                    return tensor.transpose(1, 2)
            else:
                if tensor.ndim == 3:
                    return tensor.transpose(1, 2)
    
    return tensor


def main():
    parser = argparse.ArgumentParser(description="Convert OpenPI JAX checkpoint to PyTorch")
    parser.add_argument('--checkpoint_dir', required=True, help='Path to JAX checkpoint directory')
    parser.add_argument('--output_path', required=True, help='Path to save PyTorch checkpoint')
    parser.add_argument('--config_name', default='click_mouse', help='Config name')
    args = parser.parse_args()
    
    print(f"Loading JAX checkpoint from {args.checkpoint_dir}")
    print("Using CPU to avoid GPU OOM...")
    
    # Load JAX checkpoint on CPU
    jax_state = load_jax_checkpoint_cpu(args.checkpoint_dir)
    print(f"Loaded JAX state with {len(jax_state)} top-level keys")
    
    # Convert to PyTorch
    print("Converting to PyTorch format...")
    pytorch_state = convert_jax_to_pytorch_state(jax_state)
    print(f"Converted to {len(pytorch_state)} PyTorch parameters")
    
    # Add "model." prefix to all keys
    final_state = {}
    for key, value in pytorch_state.items():
        if not key.startswith("model."):
            final_state[f"model.{key}"] = value
        else:
            final_state[key] = value
    
    print(f"Final state has {len(final_state)} parameters")
    
    # Save as safetensors
    output_path = Path(args.output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    
    save_file(final_state, str(output_path / "model.safetensors"))
    print(f"Saved PyTorch checkpoint to {output_path / 'model.safetensors'}")
    
    # Copy config files
    import shutil
    config_src = Path(args.checkpoint_dir).parent / "assets" / args.config_name / "local_repo" / "norm_stats.json"
    if config_src.exists():
        shutil.copy2(config_src, output_path / "norm_stats.json")
        print(f"Copied norm_stats.json")
    
    print("Done!")


if __name__ == '__main__':
    main()