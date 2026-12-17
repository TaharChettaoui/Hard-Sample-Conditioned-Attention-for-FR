import torch
import torch.nn as nn
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from typing import Optional, Callable
import numpy as np


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.ReLU6, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class VITBatchNorm(nn.Module):
    def __init__(self, num_features):
        super().__init__()
        self.num_features = num_features
        self.bn = nn.BatchNorm1d(num_features=num_features)

    def forward(self, x):
        return self.bn(x)


class Attention(nn.Module):
    def __init__(self,
                 dim: int,
                 num_heads: int = 8,
                 qkv_bias: bool = False,
                 qk_scale: Optional[None] = None,
                 attn_drop: float = 0.,
                 proj_drop: float = 0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):

        batch_size, num_token, embed_dim = x.shape
        #qkv is [3,batch_size,num_heads,num_token, embed_dim//num_heads]
        qkv = self.qkv(x).reshape(
            batch_size, num_token, 3, self.num_heads, embed_dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(batch_size, num_token, embed_dim)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):

    def __init__(self,
                 dim: int,
                 num_heads: int,
                 num_patches: int,
                 mlp_ratio: float = 4.,
                 qkv_bias: bool = False,
                 qk_scale: Optional[None] = None,
                 drop: float = 0.,
                 attn_drop: float = 0.,
                 drop_path: float = 0.,
                 act_layer: Callable = nn.ReLU6,
                 norm_layer: str = "ln",
                 patch_n: int = 144):
        super().__init__()

        if norm_layer == "bn":
            self.norm1 = VITBatchNorm(num_features=num_patches)
            self.norm2 = VITBatchNorm(num_features=num_patches)
        elif norm_layer == "ln":
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.extra_gflops = (num_heads * patch_n * (dim//num_heads)*patch_n * 2) / (1000**3)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=108, patch_size=9, in_channels=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        batch_size, channels, height, width = x.shape
        assert height == self.img_size[0] and width == self.img_size[1], \
            f"Input image size ({height}*{width}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x



class SymmetricPositionalEncoding(nn.Module):
    """
    Symmetric Positional Encoding for Face Recognition.

    This module enforces horizontal (y-axis) symmetry in positional encodings
    by learning embeddings only for the left half (+ middle if odd width) of patches
    and mirroring them to the right half.

    Args:
        num_patches: Total number of patches (e.g., 49 for 7x7 grid)
        embed_dim: Embedding dimension
        patch_grid_h: Height of patch grid (e.g., 7 for 112/16)
        patch_grid_w: Width of patch grid (e.g., 7 for 112/16)
    """
    def __init__(self, num_patches: int, embed_dim: int, patch_grid_h: int, patch_grid_w: int):
        super().__init__()
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.patch_grid_h = patch_grid_h
        self.patch_grid_w = patch_grid_w

        # Compute number of unique patches (left half + middle column if odd)
        # For horizontal symmetry: we mirror along vertical axis (y-axis)
        # So patches with same row and mirrored column share embeddings
        self.num_unique_patches = self._compute_num_unique_patches()

        # Only learn embeddings for unique patches
        self.pos_embed_base = nn.Parameter(torch.zeros(1, self.num_unique_patches, embed_dim))

        # Create mapping from patch index to unique patch index
        self.register_buffer('patch_to_unique_map', self._create_patch_mapping())

        # Initialize
        trunc_normal_(self.pos_embed_base, std=.02)

    def _compute_num_unique_patches(self):
        """
        Compute number of unique patches needed.
        For a grid of h x w patches, with horizontal symmetry:
        - If w is even: num_unique = h * (w // 2)
        - If w is odd: num_unique = h * (w // 2 + 1)  # include middle column
        """
        if self.patch_grid_w % 2 == 0:
            num_unique = self.patch_grid_h * (self.patch_grid_w // 2)
        else:
            num_unique = self.patch_grid_h * (self.patch_grid_w // 2 + 1)
        return num_unique

    def _create_patch_mapping(self):
        """
        Create mapping from each patch to its corresponding unique patch.

        For horizontal face symmetry, we want patches to mirror around the vertical center axis.

        Example for 3x5 grid (h=3, w=5):
        Patch indices:     Mirror relationship:
        [ 0  1  2  3  4]   [4 mirrors 0]
        [ 5  6  7  8  9]   [9 mirrors 5]
        [10 11 12 13 14]   [14 mirrors 10]

        Unique patch indices (left half + middle):
        [ 0  1  2  1  0]   # 0,1,2 are unique; 2 is middle column
        [ 3  4  5  4  3]
        [ 6  7  8  7  6]

        Total unique: 9 (for h=3, w//2+1=3, so 3*3=9)
        """
        patch_to_unique = torch.zeros(self.num_patches, dtype=torch.long)

        for patch_idx in range(self.num_patches):
            # Convert 1D patch index to 2D grid coordinates
            row = patch_idx // self.patch_grid_w
            col = patch_idx % self.patch_grid_w

            # For horizontal symmetry, mirror column index around center
            # Map right half columns to their left half counterparts
            if col >= (self.patch_grid_w + 1) // 2:
                # Right half: mirror to left
                mirror_col = self.patch_grid_w - 1 - col
            else:
                # Left half or middle: keep as is
                mirror_col = col

            # Compute unique patch index
            # Unique patches are stored row-wise for the left half (+ middle)
            cols_per_row = (self.patch_grid_w + 1) // 2
            unique_idx = row * cols_per_row + mirror_col

            patch_to_unique[patch_idx] = unique_idx

        return patch_to_unique

    def forward(self):
        """
        Returns the full positional embedding with symmetry applied.

        Returns:
            pos_embed: [1, num_patches, embed_dim]
        """
        # Map base embeddings to all patches using the mapping
        # pos_embed_base: [1, num_unique_patches, embed_dim]
        # patch_to_unique_map: [num_patches]
        pos_embed = self.pos_embed_base[:, self.patch_to_unique_map, :]  # [1, num_patches, embed_dim]
        return pos_embed

    def get_symmetry_stats(self):
        """
        Utility function to verify symmetry. Returns statistics about mirrored pairs.
        Useful for debugging and visualization.
        """
        stats = {
            'total_patches': self.num_patches,
            'unique_patches': self.num_unique_patches,
            'parameter_reduction': f"{100 * (1 - self.num_unique_patches / self.num_patches):.1f}%",
            'patch_grid': f"{self.patch_grid_h} x {self.patch_grid_w}",
        }
        return stats


class VisionTransformerSymPos(nn.Module):
    """
    Vision Transformer with Symmetric Positional Encoding for Face Recognition.

    This variant uses symmetric positional encodings that respect the biological
    symmetry of human faces. Positional embeddings are learned only for the left
    half of the face and mirrored to the right half.
    """
    def __init__(self,
                 img_size: int = 112,
                 patch_size: int = 16,
                 in_channels: int = 3,
                 num_classes: int = 1000,
                 embed_dim: int = 768,
                 depth: int = 12,
                 num_heads: int = 12,
                 mlp_ratio: float = 4.,
                 qkv_bias: bool = False,
                 qk_scale: Optional[None] = None,
                 drop_rate: float = 0.,
                 attn_drop_rate: float = 0.,
                 drop_path_rate: float = 0.,
                 num_patches: Optional[int] = None,
                 norm_layer: str = "ln",
                 mask_ratio = 0.1,
                 using_checkpoint = False,
                 ):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim

        if num_patches is not None:
            self.patch_embed = nn.Identity()
            # Need to compute patch grid dimensions from num_patches
            # Assume square grid for now
            patch_grid_size = int(np.sqrt(num_patches))
            assert patch_grid_size * patch_grid_size == num_patches, \
                "For custom num_patches, must be perfect square"
            self.patch_grid_h = patch_grid_size
            self.patch_grid_w = patch_grid_size
        else:
            self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                         in_channels=in_channels, embed_dim=embed_dim)
            num_patches = self.patch_embed.num_patches
            # Compute patch grid dimensions
            self.patch_grid_h = img_size // patch_size
            self.patch_grid_w = img_size // patch_size

        self.mask_ratio = mask_ratio
        self.using_checkpoint = using_checkpoint
        self.num_patches = num_patches

        # Use symmetric positional encoding instead of regular parameter
        self.symmetric_pos_encoding = SymmetricPositionalEncoding(
            num_patches=num_patches,
            embed_dim=embed_dim,
            patch_grid_h=self.patch_grid_h,
            patch_grid_w=self.patch_grid_w
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        # stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        patch_n = (img_size//patch_size)**2
        self.blocks = nn.ModuleList(
            [
                Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                      drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer,
                      num_patches=num_patches, patch_n=patch_n)
                for i in range(depth)]
        )
        self.extra_gflops = 0.0
        for _block in self.blocks:
            self.extra_gflops += _block.extra_gflops

        if norm_layer == "ln":
            self.norm = nn.LayerNorm(embed_dim)
        elif norm_layer == "bn":
            self.norm = VITBatchNorm(self.num_patches)

        # features head
        self.feature = nn.Sequential(
            nn.Linear(in_features=embed_dim * num_patches, out_features=embed_dim, bias=False),
            nn.BatchNorm1d(num_features=embed_dim, eps=2e-5),
            nn.Linear(in_features=embed_dim, out_features=num_classes, bias=False),
            nn.BatchNorm1d(num_features=num_classes, eps=2e-5)
        )

        if self.mask_ratio == 0:
            pass
        else:
            self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            torch.nn.init.normal_(self.mask_token, std=.02)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'symmetric_pos_encoding.pos_embed_base'}

    def get_classifier(self):
        return self.head

    def random_masking(self, x, mask_ratio=0.1):
        N, L, D = x.size()  # batch, length, dim
        len_keep = int(L * (1 - mask_ratio))

        noise = torch.rand(N, L, device=x.device)  # noise in [0, 1]

        # sort noise for each sample
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        # keep the first subset
        ids_keep = ids_shuffle[:, :len_keep]
        index = ids_keep.unsqueeze(-1).repeat(1, 1, D)
        x_masked = torch.gather(x, dim=1, index=index)

        return x_masked, index, ids_restore

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        # Get symmetric positional encoding
        pos_embed = self.symmetric_pos_encoding()
        x = x + pos_embed
        x = self.pos_drop(x)

        if self.training and self.mask_ratio > 0:
            x, _, ids_restore = self.random_masking(x)

        for func in self.blocks:
            if self.using_checkpoint and self.training:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(func, x)
            else:
                x = func(x)
        x = self.norm(x.float())

        if self.training and self.mask_ratio > 0:
            mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
            x_ = torch.cat([x[:, :, :], mask_tokens], dim=1)
            x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
            x = x_
        return torch.reshape(x, (B, self.num_patches * self.embed_dim))

    def forward(self, x):
        x = self.forward_features(x)
        x = self.feature(x)
        return x

    def print_symmetry_info(self):
        """Utility to print information about the symmetric positional encoding."""
        stats = self.symmetric_pos_encoding.get_symmetry_stats()
        print("=" * 60)
        print("Symmetric Positional Encoding Information")
        print("=" * 60)
        for key, value in stats.items():
            print(f"{key.replace('_', ' ').title()}: {value}")
        print("=" * 60)
