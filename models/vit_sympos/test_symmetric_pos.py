"""
Test and visualization script for Symmetric Positional Encoding.

This script demonstrates:
1. How to instantiate the VisionTransformerSymPos model
2. Verification of symmetry constraints
3. Parameter count comparison with standard ViT
4. Visualization of positional embeddings
"""

import torch
import numpy as np
import sys
from pathlib import Path

# Add parent directories to path to enable imports
current_dir = Path(__file__).parent
models_dir = current_dir.parent
sys.path.insert(0, str(models_dir))

# Import directly from the module files to avoid __init__.py relative import issues
import importlib.util

# Load VisionTransformerSymPos directly from the .py file
sympos_spec = importlib.util.spec_from_file_location(
    "vit_sympos_module",
    current_dir / "vit_sympos.py"
)
sympos_module = importlib.util.module_from_spec(sympos_spec)
sympos_spec.loader.exec_module(sympos_module)
VisionTransformerSymPos = sympos_module.VisionTransformerSymPos

# Import the standard VisionTransformer directly
vit_spec = importlib.util.spec_from_file_location(
    "vit_module",
    models_dir / "vit" / "vit.py"
)
vit_module = importlib.util.module_from_spec(vit_spec)
vit_spec.loader.exec_module(vit_module)
VisionTransformer = vit_module.VisionTransformer


def test_symmetry(model):
    """
    Test that positional embeddings are actually symmetric.
    """
    print("\n" + "="*60)
    print("SYMMETRY VERIFICATION")
    print("="*60)

    # Get positional embeddings
    pos_embed = model.symmetric_pos_encoding()  # [1, num_patches, embed_dim]
    pos_embed = pos_embed.squeeze(0)  # [num_patches, embed_dim]

    h = model.patch_grid_h
    w = model.patch_grid_w

    # Reshape to grid
    pos_embed_grid = pos_embed.view(h, w, -1)

    # Check symmetry
    max_diff = 0
    for row in range(h):
        for col in range(w):
            mirror_col = w - 1 - col
            diff = torch.abs(pos_embed_grid[row, col] - pos_embed_grid[row, mirror_col])
            max_diff = max(max_diff, diff.max().item())

    print(f"Maximum difference between mirrored patches: {max_diff:.2e}")
    if max_diff < 1e-6:
        print("✓ Symmetry constraint is satisfied!")
    else:
        print("✗ WARNING: Symmetry constraint violated!")

    # Show some examples
    print("\nExample: Comparing patch (row=0, col=0) with (row=0, col={})".format(w-1))
    print(f"Left patch embedding (first 5 dims): {pos_embed_grid[0, 0, :5]}")
    print(f"Right patch embedding (first 5 dims): {pos_embed_grid[0, w-1, :5]}")
    print(f"Difference: {torch.abs(pos_embed_grid[0, 0, :5] - pos_embed_grid[0, w-1, :5])}")


def compare_parameters(model_sym, model_std):
    """
    Compare parameter counts between symmetric and standard models.
    """
    print("\n" + "="*60)
    print("PARAMETER COMPARISON")
    print("="*60)

    # Count positional encoding parameters
    sym_pos_params = model_sym.symmetric_pos_encoding.pos_embed_base.numel()
    std_pos_params = model_std.pos_embed.numel()

    # Count total parameters
    sym_total = sum(p.numel() for p in model_sym.parameters())
    std_total = sum(p.numel() for p in model_std.parameters())

    print(f"Positional Encoding Parameters:")
    print(f"  Standard ViT: {std_pos_params:,}")
    print(f"  Symmetric ViT: {sym_pos_params:,}")
    print(f"  Reduction: {std_pos_params - sym_pos_params:,} ({100*(1-sym_pos_params/std_pos_params):.1f}%)")

    print(f"\nTotal Model Parameters:")
    print(f"  Standard ViT: {std_total:,}")
    print(f"  Symmetric ViT: {sym_total:,}")
    print(f"  Reduction: {std_total - sym_total:,} ({100*(1-sym_total/std_total):.2f}%)")


def test_forward_pass(model):
    """
    Test forward pass with dummy data.
    """
    print("\n" + "="*60)
    print("FORWARD PASS TEST")
    print("="*60)

    batch_size = 2
    img_size = 112
    in_channels = 3

    x = torch.randn(batch_size, in_channels, img_size, img_size)

    print(f"Input shape: {x.shape}")

    with torch.no_grad():
        output = model(x)

    print(f"Output shape: {output.shape}")
    print("✓ Forward pass successful!")


def visualize_symmetry_mapping():
    """
    Visualize how patches map to unique embeddings.
    """
    print("\n" + "="*60)
    print("SYMMETRY MAPPING VISUALIZATION")
    print("="*60)

    # Example with small grid
    h, w = 3, 7  # 3 rows, 7 columns
    num_patches = h * w

    print(f"Example: {h}x{w} patch grid")
    print("\nPatch indices:")
    for row in range(h):
        row_str = "  "
        for col in range(w):
            patch_idx = row * w + col
            row_str += f"{patch_idx:3d} "
        print(row_str)

    print("\nMapping to unique embeddings (mirrored patches share same embedding):")
    num_unique = h * (w // 2 + 1)
    mapping = np.zeros((h, w), dtype=int)

    for row in range(h):
        for col in range(w):
            if col >= (w + 1) // 2:
                mirror_col = w - 1 - col
            else:
                mirror_col = col

            cols_per_row = (w + 1) // 2
            unique_idx = row * cols_per_row + mirror_col
            mapping[row, col] = unique_idx

    for row in range(h):
        row_str = "  "
        for col in range(w):
            row_str += f"{mapping[row, col]:3d} "
        print(row_str)

    print(f"\nTotal patches: {num_patches}")
    print(f"Unique embeddings: {num_unique}")
    print(f"Parameter reduction: {100*(1-num_unique/num_patches):.1f}%")


def main():
    print("="*60)
    print("VISION TRANSFORMER WITH SYMMETRIC POSITIONAL ENCODING")
    print("="*60)

    # Model parameters
    img_size = 112
    patch_size = 16
    embed_dim = 384
    depth = 12
    num_heads = 6
    num_classes = 512

    print(f"\nModel Configuration:")
    print(f"  Image size: {img_size}x{img_size}")
    print(f"  Patch size: {patch_size}x{patch_size}")
    print(f"  Patch grid: {img_size//patch_size}x{img_size//patch_size}")
    print(f"  Embedding dim: {embed_dim}")
    print(f"  Depth: {depth}")
    print(f"  Heads: {num_heads}")

    # Create models
    print("\nCreating models...")
    model_sym = VisionTransformerSymPos(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        num_classes=num_classes,
        mask_ratio=0.0
    )

    model_std = VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        num_classes=num_classes,
        mask_ratio=0.0
    )

    # Print symmetry info
    model_sym.print_symmetry_info()

    # Run tests
    visualize_symmetry_mapping()
    test_symmetry(model_sym)
    compare_parameters(model_sym, model_std)
    test_forward_pass(model_sym)

    print("\n" + "="*60)
    print("ALL TESTS COMPLETED!")
    print("="*60)


if __name__ == "__main__":
    main()
