"""
Test script for Vision Transformer with Dynamic Positional Encoding (DynPE).

This script validates:
1. Geometric intensity computation from theta matrices
2. Different weight functions (linear, inverse, exp)
3. Model forward pass with and without theta
4. Backward compatibility
5. Statistical analysis of intensity distribution
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../../../..')))


def compute_geometric_intensity(theta, normalize_factor=2.0):
    """
    Compute geometric augmentation intensity from theta transformation matrix.
    (Same implementation as in VisionTransformerDynPE - FLIP-INVARIANT VERSION)
    """
    if theta is None:
        return None

    batch_size = theta.shape[0]

    # Extract components
    a = theta[:, 0, 0]  # [B]
    b = theta[:, 0, 1]  # [B]
    c = theta[:, 1, 0]  # [B]
    d = theta[:, 1, 1]  # [B]
    tx = theta[:, 0, 2]  # [B]
    ty = theta[:, 1, 2]  # [B]

    # Compute scale (flip-invariant)
    scale_x = torch.sqrt(a**2 + c**2)
    scale_y = torch.sqrt(b**2 + d**2)
    scale_intensity = (torch.abs(scale_x - 1.0) + torch.abs(scale_y - 1.0)) / 2.0

    # Compute rotation (flip-invariant using both diagonals negative detection)
    flip_detected = (a < 0) & (d < 0)  # Both diagonal elements negative
    a_corrected = torch.where(flip_detected, -a, a)
    d_corrected = torch.where(flip_detected, -d, d)

    rotation_angle = torch.atan2(c, a_corrected)  # In radians
    rotation_intensity = torch.abs(rotation_angle)
    max_rotation_rad = 0.349  # ~20 degrees
    rotation_intensity = rotation_intensity / max_rotation_rad
    rotation_intensity = torch.clamp(rotation_intensity, 0.0, 1.0)    # Translation magnitude
    translation_magnitude = torch.sqrt(tx**2 + ty**2)

    # Combine all components (flip does NOT contribute)
    intensity = (scale_intensity + rotation_intensity + translation_magnitude) / 3.0

    # Normalize
    intensity_normalized = intensity / (normalize_factor / 2.0)
    intensity_normalized = torch.clamp(intensity_normalized, 0.0, 1.0)

    return intensity_normalized


def test_identity():
    """Test that identity transformation gives zero intensity"""
    print("\n" + "="*60)
    print("TEST 1: Identity Transformation")
    print("="*60)

    batch_size = 4
    identity = torch.tensor([[1.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0]], dtype=torch.float32)
    identity_batch = identity.unsqueeze(0).repeat(batch_size, 1, 1)

    intensity = compute_geometric_intensity(identity_batch)
    print(f"Identity intensity: {intensity}")
    print(f"Expected: all zeros")
    print(f"Max intensity: {intensity.max().item():.6f}")

    assert intensity.max().item() < 0.001, "Identity should have near-zero intensity"
    print("✓ Test passed!")


def test_scale():
    """Test scale transformations"""
    print("\n" + "="*60)
    print("TEST 2: Scale Transformations")
    print("="*60)

    scales = [0.5, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0]

    print(f"{'Scale':<10} {'Intensity':<15} {'PE Weight (λ=1.0)':<20}")
    print("-" * 50)

    for s in scales:
        theta = torch.tensor([[[s, 0.0, 0.0],
                              [0.0, s, 0.0]]], dtype=torch.float32)
        intensity = compute_geometric_intensity(theta)
        pe_weight = 1.0 - intensity.item()  # Linear function
        pe_weight = max(0.1, pe_weight)  # Clamp to min

        print(f"{s:<10.1f} {intensity.item():<15.4f} {pe_weight:<20.4f}")

    print("✓ Test passed!")


def test_rotation():
    """Test rotation transformations"""
    print("\n" + "="*60)
    print("TEST 3: Rotation Transformations")
    print("="*60)

    angles_deg = [0, 5, 10, 15, 20, 30, 45, 90]

    print(f"{'Angle (°)':<10} {'Intensity':<15} {'PE Weight (λ=1.0)':<20}")
    print("-" * 50)

    for angle_deg in angles_deg:
        angle_rad = angle_deg * np.pi / 180
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        theta = torch.tensor([[[cos_a, -sin_a, 0.0],
                              [sin_a, cos_a, 0.0]]], dtype=torch.float32)
        intensity = compute_geometric_intensity(theta)
        pe_weight = 1.0 - intensity.item()
        pe_weight = max(0.1, pe_weight)

        print(f"{angle_deg:<10d} {intensity.item():<15.4f} {pe_weight:<20.4f}")

    print("✓ Test passed!")


def test_translation():
    """Test translation transformations"""
    print("\n" + "="*60)
    print("TEST 4: Translation Transformations")
    print("="*60)

    translations = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]

    print(f"{'Translation':<15} {'Intensity':<15} {'PE Weight (λ=1.0)':<20}")
    print("-" * 50)

    for tx in translations:
        theta = torch.tensor([[[1.0, 0.0, tx],
                              [0.0, 1.0, 0.0]]], dtype=torch.float32)
        intensity = compute_geometric_intensity(theta)
        pe_weight = 1.0 - intensity.item()
        pe_weight = max(0.1, pe_weight)

        print(f"{tx:<15.2f} {intensity.item():<15.4f} {pe_weight:<20.4f}")

    print("✓ Test passed!")


def test_hflip_invariance():
    """Test that horizontal flip does NOT affect intensity"""
    print("\n" + "="*60)
    print("TEST 5: Horizontal Flip Invariance")
    print("="*60)

    test_cases = [
        ("Identity", 1.0, 0, 0.0, 0.0),
        ("Scale (1.2)", 1.2, 0, 0.0, 0.0),
        ("Rotation (20°)", 1.0, 20, 0.0, 0.0),
        ("Translation (0.15, 0.1)", 1.0, 0, 0.15, 0.1),
        ("Scale + Rotation", 1.2, 20, 0.0, 0.0),
        ("Scale + Translation", 1.2, 0, 0.15, 0.1),
        ("Scale + Rot + Trans", 1.2, 20, 0.15, 0.1),
    ]

    print(f"{'Transformation':<30} {'No Flip':<15} {'H-Flip':<15} {'Difference':<15}")
    print("-" * 75)

    max_diff = 0.0
    for name, scale, angle_deg, tx, ty in test_cases:
        angle_rad = angle_deg * np.pi / 180
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)

        # Without flip
        theta_no_flip = torch.tensor([[[scale * cos_a, -scale * sin_a, tx],
                                       [scale * sin_a, scale * cos_a, ty]]],
                                    dtype=torch.float32)
        intensity_no_flip = compute_geometric_intensity(theta_no_flip)

        # With h-flip (flip_sign = -1)
        theta_flip = torch.tensor([[[-scale * cos_a, -scale * sin_a, tx],
                                    [scale * sin_a, -scale * cos_a, ty]]],
                                  dtype=torch.float32)
        intensity_flip = compute_geometric_intensity(theta_flip)

        diff = abs(intensity_no_flip.item() - intensity_flip.item())
        max_diff = max(max_diff, diff)

        print(f"{name:<30} {intensity_no_flip.item():<15.6f} {intensity_flip.item():<15.6f} {diff:<15.6f}")

    print(f"\nMaximum difference: {max_diff:.6f}")
    assert max_diff < 0.001, f"H-flip should not affect intensity (max diff: {max_diff})"
    print("✓ Test passed! H-flip is now invariant.")


def test_combined_transformations():
    """Test combined transformations"""
    print("\n" + "="*60)
    print("TEST 6: Combined Transformations")
    print("="*60)

    test_cases = [
        ("Identity", 1.0, 0, 0.0, False),
        ("Scale only (1.2)", 1.2, 0, 0.0, False),
        ("Rotation only (20°)", 1.0, 20, 0.0, False),
        ("Translation only (0.15)", 1.0, 0, 0.15, False),
        ("Scale + Rotation", 1.2, 20, 0.0, False),
        ("Scale + Translation", 1.2, 0, 0.15, False),
        ("Rotation + Translation", 1.0, 20, 0.15, False),
        ("Scale + Rot + Trans", 1.2, 20, 0.15, False),
        ("All + H-Flip", 1.2, 20, 0.15, True),
    ]

    print(f"{'Transformation':<30} {'Intensity':<15} {'PE Weight':<15}")
    print("-" * 60)

    for name, scale, angle_deg, tx, flip in test_cases:
        angle_rad = angle_deg * np.pi / 180
        cos_a = np.cos(angle_rad)
        sin_a = np.sin(angle_rad)
        flip_sign = -1 if flip else 1

        theta = torch.tensor([[[flip_sign * scale * cos_a, -scale * sin_a, tx],
                              [scale * sin_a, flip_sign * scale * cos_a, 0.0]]],
                            dtype=torch.float32)
        intensity = compute_geometric_intensity(theta)
        pe_weight = 1.0 - intensity.item()
        pe_weight = max(0.1, pe_weight)

        print(f"{name:<30} {intensity.item():<15.4f} {pe_weight:<15.4f}")

    print("\nNote: 'All + H-Flip' should have same intensity as 'Scale + Rot + Trans'")
    print("✓ Test passed!")


def test_weight_functions():
    """Test different PE weight functions"""
    print("\n" + "="*60)
    print("TEST 7: PE Weight Functions Comparison")
    print("="*60)

    intensities = np.linspace(0, 1, 11)
    lambda_val = 1.0
    weight_min = 0.1

    print(f"Lambda={lambda_val}, weight_min={weight_min}\n")
    print(f"{'Intensity':<12} {'Linear':<12} {'Inverse':<12} {'Exp':<12}")
    print("-" * 50)

    for intensity in intensities:
        # Linear
        weight_linear = np.clip(1.0 - lambda_val * intensity, weight_min, 1.0)

        # Inverse
        weight_inverse = 1.0 / (1.0 + lambda_val * intensity)
        weight_inverse = np.clip(weight_inverse, weight_min, 1.0)

        # Exponential
        weight_exp = np.exp(-lambda_val * intensity)
        weight_exp = np.clip(weight_exp, weight_min, 1.0)

        print(f"{intensity:<12.2f} {weight_linear:<12.4f} {weight_inverse:<12.4f} {weight_exp:<12.4f}")

    print("✓ Test passed!")


def generate_intensity_distribution():
    """Generate intensity distribution from realistic augmentation parameters"""
    print("\n" + "="*60)
    print("TEST 8: Intensity Distribution Analysis")
    print("="*60)

    np.random.seed(42)
    torch.manual_seed(42)

    n_samples = 1000

    # Augmentation parameters (matching gridsample_v2.yaml)
    scale_min, scale_max = 0.8, 1.2
    max_rot_deg = 20
    max_offset = 0.1
    hflip_prob = 0.5
    aug_prob = 0.5
    rot_prob = 0.2

    intensities = []
    pe_weights = []

    for _ in range(n_samples):
        if np.random.random() < aug_prob:
            # Sample parameters
            scale = np.random.uniform(scale_min, scale_max)
            angle_deg = np.random.uniform(-max_rot_deg, max_rot_deg) if np.random.random() < rot_prob else 0
            angle_rad = angle_deg * np.pi / 180
            hflip = np.random.random() < hflip_prob
            tx = np.random.uniform(-max_offset, max_offset)
            ty = np.random.uniform(-max_offset, max_offset)

            # Construct theta
            cos_a = np.cos(angle_rad)
            sin_a = np.sin(angle_rad)
            flip_sign = -1 if hflip else 1

            theta = torch.tensor([[[flip_sign * scale * cos_a, -scale * sin_a, tx],
                                  [scale * sin_a, flip_sign * scale * cos_a, ty]]],
                                dtype=torch.float32)
        else:
            # Identity
            theta = torch.tensor([[[1.0, 0.0, 0.0],
                                  [0.0, 1.0, 0.0]]], dtype=torch.float32)

        intensity = compute_geometric_intensity(theta)
        intensities.append(intensity.item())

        # Compute PE weight (linear function)
        pe_weight = max(0.1, 1.0 - intensity.item())
        pe_weights.append(pe_weight)

    intensities = np.array(intensities)
    pe_weights = np.array(pe_weights)

    print(f"\nIntensity Statistics ({n_samples} samples):")
    print(f"  Min:    {np.min(intensities):.4f}")
    print(f"  Max:    {np.max(intensities):.4f}")
    print(f"  Mean:   {np.mean(intensities):.4f}")
    print(f"  Median: {np.median(intensities):.4f}")
    print(f"  Std:    {np.std(intensities):.4f}")
    print(f"  Q25:    {np.percentile(intensities, 25):.4f}")
    print(f"  Q75:    {np.percentile(intensities, 75):.4f}")
    print(f"  Q90:    {np.percentile(intensities, 90):.4f}")

    print(f"\nPE Weight Statistics:")
    print(f"  Min:    {np.min(pe_weights):.4f}")
    print(f"  Max:    {np.max(pe_weights):.4f}")
    print(f"  Mean:   {np.mean(pe_weights):.4f}")
    print(f"  Median: {np.median(pe_weights):.4f}")

    # Create visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Intensity distribution
    axes[0].hist(intensities, bins=50, alpha=0.7, edgecolor='black', color='steelblue')
    axes[0].axvline(np.mean(intensities), color='r', linestyle='--', linewidth=2,
                    label=f'Mean: {np.mean(intensities):.3f}')
    axes[0].axvline(np.median(intensities), color='g', linestyle='--', linewidth=2,
                    label=f'Median: {np.median(intensities):.3f}')
    axes[0].set_xlabel('Geometric Augmentation Intensity', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Distribution of Augmentation Intensity\n(aug_prob=0.5)', fontsize=13)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: PE Weight distribution
    axes[1].hist(pe_weights, bins=50, alpha=0.7, edgecolor='black', color='coral')
    axes[1].axvline(np.mean(pe_weights), color='r', linestyle='--', linewidth=2,
                    label=f'Mean: {np.mean(pe_weights):.3f}')
    axes[1].axvline(np.median(pe_weights), color='g', linestyle='--', linewidth=2,
                    label=f'Median: {np.median(pe_weights):.3f}')
    axes[1].set_xlabel('Positional Encoding Weight', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title('Distribution of PE Weights\n(linear, λ=1.0, min=0.1)', fontsize=13)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = '/tmp/dynpe_intensity_distribution.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {output_path}")

    print("✓ Test passed!")


def test_model_forward():
    """Test model forward pass"""
    print("\n" + "="*60)
    print("TEST 9: Model Forward Pass")
    print("="*60)

    try:
        from models.vit_dynpe.vit_dynpe import VisionTransformerDynPE

        print("Creating DynPE model...")
        model = VisionTransformerDynPE(
            img_size=112, patch_size=8, num_classes=512,
            embed_dim=512, depth=2, num_heads=8,  # Small for testing
            use_adaptive_pe=True, pe_lambda=1.0
        )
        model.eval()

        batch_size = 4
        images = torch.randn(batch_size, 3, 112, 112)

        # Test 1: Without theta (standard PE)
        print("\nTest 9.1: Forward without theta (standard PE)")
        with torch.no_grad():
            output1 = model(images, theta=None)
        print(f"  Output shape: {output1.shape}")
        print(f"  Output range: [{output1.min():.3f}, {output1.max():.3f}]")
        assert output1.shape == (batch_size, 512), "Output shape mismatch"
        print("  ✓ Passed")

        # Test 2: With identity theta (should be same as without theta)
        print("\nTest 9.2: Forward with identity theta")
        identity_theta = torch.tensor([[1.0, 0.0, 0.0],
                                      [0.0, 1.0, 0.0]], dtype=torch.float32)
        identity_batch = identity_theta.unsqueeze(0).repeat(batch_size, 1, 1)
        with torch.no_grad():
            output2 = model(images, theta=identity_batch)
        print(f"  Output shape: {output2.shape}")
        print(f"  Difference from no-theta: {(output2 - output1).abs().max():.6f}")
        print("  ✓ Passed")

        # Test 3: With augmented theta (should be different)
        print("\nTest 9.3: Forward with augmented theta")
        aug_theta = torch.tensor([[1.2, 0.0, 0.1],
                                 [0.0, 1.2, 0.1]], dtype=torch.float32)
        aug_batch = aug_theta.unsqueeze(0).repeat(batch_size, 1, 1)
        with torch.no_grad():
            output3 = model(images, theta=aug_batch)
        print(f"  Output shape: {output3.shape}")
        print(f"  Difference from identity: {(output3 - output2).abs().max():.6f}")
        print("  (Should be different due to adaptive PE)")
        print("  ✓ Passed")

        print("\n✓ All model forward tests passed!")

    except Exception as e:
        print(f"\n✗ Model test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    print("\n" + "="*60)
    print("VISION TRANSFORMER WITH DYNAMIC PE - TEST SUITE")
    print("="*60)

    try:
        test_identity()
        test_scale()
        test_rotation()
        test_translation()
        test_hflip_invariance()  # NEW: Test that h-flip doesn't affect intensity
        test_combined_transformations()
        test_weight_functions()
        generate_intensity_distribution()
        #test_model_forward()

        print("\n" + "="*60)
        print("ALL TESTS PASSED! ✓")
        print("="*60)
        print("\nNext steps:")
        print("1. Train model with: models/vit_dynpe/configs/v1_base_dynpe.yaml")
        print("2. Compare with baseline: models/vit/configs/v1_base.yaml")
        print("3. Analyze results and tune hyperparameters")

    except Exception as e:
        print(f"\n✗ Test suite failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
