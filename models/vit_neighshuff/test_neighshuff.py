import torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import sys
import os
# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vit_neighshuff import VisionTransformer, PatchEmbed

def visualize_neighbor_shuffle_with_embeddings():
    """Test neighbor_patch_shuffle by visualizing patch embeddings before/after"""

    img_size = 112
    patch_size = 16
    embed_dim = 768
    patches_per_side = img_size // patch_size  # 7x7

    # Create a test image with distinct colored patches
    test_img = torch.zeros(1, 3, img_size, img_size)

    # Create colorful pattern for each patch
    for i in range(patches_per_side):
        for j in range(patches_per_side):
            patch_num = i * patches_per_side + j

            # Assign RGB values based on position
            r = i / (patches_per_side - 1)
            g = j / (patches_per_side - 1)
            b = (i + j) / (2 * (patches_per_side - 1))

            test_img[0, 0, i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size] = r
            test_img[0, 1, i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size] = g
            test_img[0, 2, i*patch_size:(i+1)*patch_size, j*patch_size:(j+1)*patch_size] = b

    # Create model
    model = VisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=1,
        num_heads=8,
        neighbor_shuffle_prob=0.5  # Always shuffle for testing
    )
    model.eval()

    # Get patch embeddings
    with torch.no_grad():
        patches_before = model.patch_embed(test_img)  # [1, 49, 768]

    print(f"Patches shape: {patches_before.shape}")
    print(f"Patches per side: {patches_per_side}")


    patches_after = model.neighbor_patch_shuffle(patches_before.clone())

    # Reconstruct images from embeddings by using inverse conv
    # We'll use the mean of embedding dims as a simple visualization
    def patches_to_image_grid(patches, patches_per_side, method='mean'):
        """Convert patch embeddings to visualization grid"""
        B, L, D = patches.shape

        if method == 'mean':
            # Take mean across embedding dimension
            patch_values = patches.mean(dim=-1)  # [B, L]
        elif method == 'pca':
            # Use first 3 PCA components as RGB
            patch_flat = patches[0].cpu().numpy()  # [L, D]
            from sklearn.decomposition import PCA
            pca = PCA(n_components=3)
            rgb = pca.fit_transform(patch_flat)  # [L, 3]
            # Normalize to [0, 1]
            rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min())
            patch_values = torch.from_numpy(rgb).unsqueeze(0)  # [1, L, 3]

        # Reshape to grid
        if method == 'mean':
            grid = patch_values.view(patches_per_side, patches_per_side)
        else:
            grid = patch_values.view(patches_per_side, patches_per_side, 3)

        return grid

    # Method 1: Reconstruct using projection weights (approximate inverse)
    def reconstruct_from_patches(patches, patch_embed_module):
        """Approximate reconstruction using conv transpose"""
        B, L, D = patches.shape
        H = W = int(np.sqrt(L))

        # Reshape patches to spatial grid
        # [B, L, D] -> [B, D, H, W]
        patches_spatial = patches.transpose(1, 2).view(B, D, H, W)

        # Use ConvTranspose2d to upsample (learnable, but we'll use random for viz)
        upsample = torch.nn.ConvTranspose2d(
            D, 3,
            kernel_size=patch_embed_module.patch_size[0],
            stride=patch_embed_module.patch_size[0]
        )

        with torch.no_grad():
            reconstructed = upsample(patches_spatial)
            # Normalize to [0, 1]
            reconstructed = (reconstructed - reconstructed.min()) / (reconstructed.max() - reconstructed.min() + 1e-8)

        return reconstructed

    reconstructed_before = reconstruct_from_patches(patches_before, model.patch_embed)
    reconstructed_after = reconstruct_from_patches(patches_after, model.patch_embed)

    # Create visualization
    fig = plt.figure(figsize=(20, 12))

    # Row 1: Original image and reconstructions
    ax1 = plt.subplot(3, 4, 1)
    ax1.imshow(test_img[0].permute(1, 2, 0).cpu().numpy())
    ax1.set_title('Original Input Image', fontsize=12, fontweight='bold')
    ax1.axis('off')

    # Add grid and patch numbers
    for i in range(patches_per_side + 1):
        ax1.axhline(y=i*patch_size-0.5, color='white', linewidth=1, alpha=0.5)
        ax1.axvline(x=i*patch_size-0.5, color='white', linewidth=1, alpha=0.5)
    for i in range(patches_per_side):
        for j in range(patches_per_side):
            patch_num = i * patches_per_side + j
            ax1.text(j*patch_size + patch_size/2, i*patch_size + patch_size/2,
                    str(patch_num), ha='center', va='center',
                    color='white', fontsize=8, weight='bold',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

    ax2 = plt.subplot(3, 4, 2)
    ax2.imshow(reconstructed_before[0].permute(1, 2, 0).cpu().numpy())
    ax2.set_title('Reconstruction (Before Shuffle)', fontsize=12)
    ax2.axis('off')

    ax3 = plt.subplot(3, 4, 3)
    ax3.imshow(reconstructed_after[0].permute(1, 2, 0).cpu().numpy())
    ax3.set_title('Reconstruction (After Shuffle)', fontsize=12)
    ax3.axis('off')

    ax4 = plt.subplot(3, 4, 4)
    diff = torch.abs(reconstructed_before - reconstructed_after).sum(dim=1)[0]
    im = ax4.imshow(diff.cpu().numpy(), cmap='hot')
    ax4.set_title('Difference Map', fontsize=12)
    ax4.axis('off')
    plt.colorbar(im, ax=ax4, fraction=0.046)

    # Row 2: Embedding mean visualization
    grid_before_mean = patches_to_image_grid(patches_before, patches_per_side, 'mean')
    grid_after_mean = patches_to_image_grid(patches_after, patches_per_side, 'mean')

    ax5 = plt.subplot(3, 4, 5)
    im5 = ax5.imshow(grid_before_mean.cpu().numpy(), cmap='viridis')
    ax5.set_title('Embedding Mean (Before)', fontsize=12)
    ax5.axis('off')
    plt.colorbar(im5, ax=ax5, fraction=0.046)

    ax6 = plt.subplot(3, 4, 6)
    im6 = ax6.imshow(grid_after_mean.cpu().numpy(), cmap='viridis')
    ax6.set_title('Embedding Mean (After)', fontsize=12)
    ax6.axis('off')
    plt.colorbar(im6, ax=ax6, fraction=0.046)

    # Row 3: PCA visualization
    try:
        grid_before_pca = patches_to_image_grid(patches_before, patches_per_side, 'pca')
        grid_after_pca = patches_to_image_grid(patches_after, patches_per_side, 'pca')

        ax7 = plt.subplot(3, 4, 9)
        ax7.imshow(grid_before_pca.cpu().numpy())
        ax7.set_title('PCA RGB (Before)', fontsize=12)
        ax7.axis('off')

        ax8 = plt.subplot(3, 4, 10)
        ax8.imshow(grid_after_pca.cpu().numpy())
        ax8.set_title('PCA RGB (After)', fontsize=12)
        ax8.axis('off')
    except:
        print("PCA visualization skipped (sklearn not available)")

    # Text analysis - use subplot2grid to span multiple cells
    ax_text = plt.subplot2grid((3, 4), (1, 2), colspan=2, rowspan=2)
    ax_text.axis('off')

    # Detect swaps
    swap_info = []
    for i in range(patches_per_side):
        for j in range(patches_per_side):
            idx = i * patches_per_side + j
            before_vec = patches_before[0, idx]
            after_vec = patches_after[0, idx]

            if not torch.allclose(before_vec, after_vec, atol=1e-6):
                # Find where this patch went
                for i2 in range(patches_per_side):
                    for j2 in range(patches_per_side):
                        idx2 = i2 * patches_per_side + j2
                        if torch.allclose(before_vec, patches_after[0, idx2], atol=1e-6):
                            swap_info.append(f"Patch [{i},{j}] (#{idx}) ↔ Patch [{i2},{j2}] (#{idx2})")
                            break

    text_content = "=== Neighbor Shuffle Analysis ===\n\n"
    text_content += f"Image size: {img_size}x{img_size}\n"
    text_content += f"Patch size: {patch_size}x{patch_size}\n"
    text_content += f"Grid: {patches_per_side}x{patches_per_side} = {patches_per_side**2} patches\n"
    text_content += f"Embedding dim: {embed_dim}\n\n"
    text_content += f"Detected Swaps ({len(swap_info)//2}):\n"
    text_content += "-" * 40 + "\n"

    # Remove duplicates (A↔B and B↔A)
    unique_swaps = []
    for swap in swap_info:
        reverse = swap.split(' ↔ ')
        reverse_swap = f"{reverse[1]} ↔ {reverse[0]}"
        if reverse_swap not in unique_swaps:
            unique_swaps.append(swap)

    for swap in unique_swaps[:15]:  # Show first 15
        text_content += swap + "\n"

    if len(unique_swaps) > 15:
        text_content += f"\n... and {len(unique_swaps) - 15} more"

    ax_text.text(0.05, 0.95, text_content, transform=ax_text.transAxes,
                fontsize=10, verticalalignment='top', fontfamily='monospace',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig('neighbor_shuffle_test.png', dpi=200, bbox_inches='tight')
    print("\nVisualization saved to 'neighbor_shuffle_test.png'")
    print(f"Total unique swaps detected: {len(unique_swaps)}")
    plt.show()

if __name__ == "__main__":
    visualize_neighbor_shuffle_with_embeddings()
