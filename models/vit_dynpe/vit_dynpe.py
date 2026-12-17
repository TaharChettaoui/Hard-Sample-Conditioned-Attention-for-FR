"""
Vision Transformer with Dynamic Positional Encoding (DynPE)

The model automatically computes augmentation intensity from the theta transformation
matrix and uses it to adaptively weight the positional encoding contribution.

Key idea: When data is heavily augmented (geometric transformations), positional
encoding becomes less meaningful, so we reduce its contribution inversely proportional
to augmentation intensity.

Usage:
    This model is a drop-in replacement for the standard ViT. It accepts an optional
    `theta` parameter in the forward pass. If theta is provided (from the dataset),
    it automatically computes augmentation intensity and adapts the positional encoding.

    If theta is None (e.g., during inference on clean data), it behaves exactly like
    standard ViT with full positional encoding.
"""

import torch
import torch.nn as nn
from models.vit.vit import VisionTransformer


class VisionTransformerDynPE(VisionTransformer):
    """
    Vision Transformer with Dynamic Positional Encoding.

    This model extends the base VisionTransformer to support adaptive positional
    encoding based on geometric augmentation intensity computed from theta matrix.

    Args:
        All VisionTransformer args, plus:
        use_adaptive_pe (bool): Whether to use adaptive PE. Default: True
        pe_lambda (float): Sensitivity parameter for PE weighting. Default: 1.0
        pe_weight_min (float): Minimum PE weight (prevents complete removal). Default: 0.1
        pe_weight_function (str): Weighting function ('linear', 'inverse', 'exp'). Default: 'linear'
        intensity_normalize_factor (float): Factor to normalize intensity. Default: 2.0

    Example:
        >>> model = VisionTransformerDynPE(
        ...     img_size=112, patch_size=8, num_classes=512,
        ...     use_adaptive_pe=True, pe_lambda=1.0
        ... )
        >>> images = torch.randn(32, 3, 112, 112)
        >>> theta = torch.randn(32, 2, 3)  # Affine transformation matrices
        >>> output = model(images, theta=theta)  # Uses adaptive PE
        >>> output = model(images)  # Falls back to standard PE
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
                 qk_scale = None,
                 drop_rate: float = 0.,
                 attn_drop_rate: float = 0.,
                 drop_path_rate: float = 0.,
                 num_patches = None,
                 norm_layer: str = "ln",
                 mask_ratio = 0.1,
                 using_checkpoint = False,
                 # DynPE specific parameters
                 use_adaptive_pe: bool = True,
                 pe_lambda: float = 1.0,
                 pe_weight_min: float = 0.1,
                 pe_weight_function: str = 'linear',
                 intensity_normalize_factor: float = 2.0,
                 ):

        # Initialize parent class
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            num_patches=num_patches,
            norm_layer=norm_layer,
            mask_ratio=mask_ratio,
            using_checkpoint=using_checkpoint,
        )

        # DynPE configuration
        self.use_adaptive_pe = use_adaptive_pe
        self.pe_lambda = pe_lambda
        self.pe_weight_min = pe_weight_min
        self.pe_weight_function = pe_weight_function
        self.intensity_normalize_factor = intensity_normalize_factor

        print(f"VisionTransformerDynPE initialized:")
        print(f"  use_adaptive_pe: {use_adaptive_pe}")
        print(f"  pe_lambda: {pe_lambda}")
        print(f"  pe_weight_min: {pe_weight_min}")
        print(f"  pe_weight_function: {pe_weight_function}")
        print(f"  intensity_normalize_factor: {intensity_normalize_factor}")

    def compute_geometric_intensity(self, theta=None, quality_score=None):
        """
        Compute geometric augmentation intensity from theta transformation matrix
        or quality score (for inference on imperfect data).

        The intensity is computed as:
        1. If theta is provided: Frobenius norm distance from identity (training)
        2. If quality_score is provided: 1 - quality_score (inference)
        3. If neither: None (use standard PE)

        Args:
            theta: [B, 2, 3] affine transformation matrix or None
                  [[a, b, tx],
                   [c, d, ty]]
                  where [a,b; c,d] encodes rotation/scale/flip
                  and [tx, ty] encodes translation
            quality_score: [B] or scalar, face quality/alignment score in [0, 1]
                          1.0 = perfect alignment
                          0.0 = poor alignment/quality
                          Can be faceness score, alignment confidence, etc.

        Returns:
            intensity: [B] tensor with values in [0, 1]
                      0 = perfect (no augmentation / high quality)
                      1 = maximum distortion (heavy augmentation / low quality)
                      or None if both theta and quality_score are None
        """
        # Priority 1: Use theta if provided (training with augmentation)
        if theta is not None:
            batch_size = theta.shape[0]
            device = theta.device
            dtype = theta.dtype

            # Decompose theta into rotation/scale and translation components
            # theta = [[a, b, tx],
            #          [c, d, ty]]
            # where [a,b; c,d] encodes rotation/scale/flip and [tx, ty] is translation

            # Extract components
            a = theta[:, 0, 0]  # [B]
            b = theta[:, 0, 1]  # [B]
            c = theta[:, 1, 0]  # [B]
            d = theta[:, 1, 1]  # [B]
            tx = theta[:, 0, 2]  # [B]
            ty = theta[:, 1, 2]  # [B]

            # Compute determinant: det = ad - bc
            # Positive det = no flip, Negative det = horizontal flip
            determinant = a * d - b * c

            # For flip-invariant intensity, we want to measure spatial distortion
            # independent of whether the image is flipped or not.
            # We use the absolute determinant to make flip not contribute to intensity.

            # Method: Decompose into scale, rotation, and translation
            # Scale factor: sqrt(|det|) for uniform scaling, or use matrix norm
            # For non-uniform scaling: use singular values

            # Compute scale as the average of the two singular values
            # For 2D rotation/scale matrix: singular values = scale factors
            scale_x = torch.sqrt(a**2 + c**2)  # Scale in x-direction
            scale_y = torch.sqrt(b**2 + d**2)  # Scale in y-direction

            # Deviation from identity scale (1.0)
            scale_intensity = (torch.abs(scale_x - 1.0) + torch.abs(scale_y - 1.0)) / 2.0

            # Rotation: Need to handle flip correctly
            # Key insight: H-flip manifests as BOTH a and d being negative
            # when there's no rotation (identity case: a=d=-1)
            # This looks like 180° rotation but it's actually just a flip
            #
            # Detection strategy:
            # - If a < 0 and d < 0 (both negative), likely h-flip → negate both
            # - This makes [[−s, 0], [0, −s]] → [[s, 0], [0, s]] before computing angle

            flip_detected = (a < 0) & (d < 0)  # Both diagonal elements negative
            a_corrected = torch.where(flip_detected, -a, a)
            d_corrected = torch.where(flip_detected, -d, d)

            # Now compute rotation angle from corrected values
            rotation_angle = torch.atan2(c, a_corrected)  # In radians
            rotation_intensity = torch.abs(rotation_angle)  # Absolute angle

            # Normalize rotation by maximum expected rotation (e.g., 20° = 0.349 rad)
            max_rotation_rad = 0.349  # ~20 degrees
            rotation_intensity = rotation_intensity / max_rotation_rad
            rotation_intensity = torch.clamp(rotation_intensity, 0.0, 1.0)            # Translation magnitude
            translation_magnitude = torch.sqrt(tx**2 + ty**2)

            # Combine all components (flip does NOT contribute)
            # Weight each component roughly equally
            intensity = (
                scale_intensity +           # Scale deviation
                rotation_intensity +        # Rotation magnitude
                translation_magnitude       # Translation magnitude
            ) / 3.0

            # Normalize based on expected augmentation ranges
            intensity_normalized = intensity / (self.intensity_normalize_factor / 2.0)

            # Clamp to [0, 1]
            intensity_normalized = torch.clamp(intensity_normalized, 0.0, 1.0)

            return intensity_normalized

        # Priority 2: Use quality_score if provided (inference with quality info)
        elif quality_score is not None:
            # Convert quality score to intensity
            # High quality (1.0) → low intensity (0.0) → full PE
            # Low quality (0.0) → high intensity (1.0) → reduced PE
            if isinstance(quality_score, (int, float)):
                # Scalar: same for all samples in batch
                # This shouldn't happen in batch processing, but handle it
                quality_score = torch.tensor([quality_score], dtype=torch.float32)

            if not isinstance(quality_score, torch.Tensor):
                quality_score = torch.tensor(quality_score, dtype=torch.float32)

            # Ensure on same device as model
            if hasattr(self, 'pos_embed'):
                quality_score = quality_score.to(self.pos_embed.device)

            # Intensity = 1 - quality (inverse relationship)
            intensity = 1.0 - quality_score

            # Clamp to [0, 1]
            intensity = torch.clamp(intensity, 0.0, 1.0)

            return intensity

        # Priority 3: No information available, assume perfect data
        else:
            return None

    def compute_pe_weight(self, aug_intensity):
        """
        Compute positional encoding weight based on augmentation intensity.

        The weight determines how much of the positional encoding to add.
        When augmentation is high (intensity → 1), weight → pe_weight_min.
        When augmentation is low (intensity → 0), weight → 1.0.

        Args:
            aug_intensity: [B] tensor with intensity values in [0, 1]

        Returns:
            weight: [B] tensor with PE weights in [pe_weight_min, 1.0]
                   or None if aug_intensity is None or adaptive PE is disabled
        """
        if aug_intensity is None or not self.use_adaptive_pe:
            # Return None to indicate standard PE should be used
            return None

        if self.pe_weight_function == 'linear':
            # Linear decay: w = 1 - lambda * intensity
            # Most interpretable, direct relationship
            weight = 1.0 - self.pe_lambda * aug_intensity
        elif self.pe_weight_function == 'inverse':
            # Inverse: w = 1 / (1 + lambda * intensity)
            # Slower decay, more gradual reduction
            weight = 1.0 / (1.0 + self.pe_lambda * aug_intensity)
        elif self.pe_weight_function == 'exp':
            # Exponential decay: w = exp(-lambda * intensity)
            # Fastest decay, aggressive reduction
            weight = torch.exp(-self.pe_lambda * aug_intensity)
        else:
            raise ValueError(f"Unknown pe_weight_function: {self.pe_weight_function}")

        # Clamp to [pe_weight_min, 1.0]
        # Never completely remove PE, always keep at least pe_weight_min
        weight = torch.clamp(weight, min=self.pe_weight_min, max=1.0)

        return weight

    def forward_features(self, x, theta=None, quality_score=None):
        """
        Forward pass through feature extraction with dynamic PE.

        Args:
            x: [B, C, H, W] input images
            theta: [B, 2, 3] affine transformation matrix (optional)
                  If provided, will compute augmentation intensity and adapt PE
                  Used during training with augmentation
            quality_score: [B] face quality/alignment score in [0, 1] (optional)
                  If provided, will use as proxy for alignment quality
                  Used during inference on imperfect data
                  1.0 = perfect quality/alignment → full PE
                  0.0 = poor quality/alignment → reduced PE

        Returns:
            features: [B, num_patches * embed_dim] flattened features
        """
        B = x.shape[0]
        x = self.patch_embed(x)

        # Compute augmentation intensity from theta or quality_score
        aug_intensity = self.compute_geometric_intensity(theta=theta, quality_score=quality_score)        # Compute PE weight based on intensity
        pe_weight = self.compute_pe_weight(aug_intensity)

        # Apply weighted positional encoding
        if pe_weight is not None:
            # Adaptive PE: weight the positional encoding
            # Expand weight dimensions: [B] -> [B, 1, 1]
            pe_weight_expanded = pe_weight.view(B, 1, 1)
            x = x + pe_weight_expanded * self.pos_embed
        else:
            # Standard PE: add full positional encoding
            x = x + self.pos_embed

        x = self.pos_drop(x)

        # Apply masking if needed (for masked autoencoder training)
        if self.training and self.mask_ratio > 0:
            x, _, ids_restore = self.random_masking(x)

        # Transformer blocks
        for func in self.blocks:
            if self.using_checkpoint and self.training:
                from torch.utils.checkpoint import checkpoint
                x = checkpoint(func, x)
            else:
                x = func(x)

        x = self.norm(x.float())

        # Restore masked patches if needed
        if self.training and self.mask_ratio > 0:
            mask_tokens = self.mask_token.repeat(x.shape[0], ids_restore.shape[1] - x.shape[1], 1)
            x_ = torch.cat([x[:, :, :], mask_tokens], dim=1)
            x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, x.shape[2]))
            x = x_

        return torch.reshape(x, (B, self.num_patches * self.embed_dim))

    def forward(self, x, theta=None, quality_score=None):
        """
        Full forward pass with dynamic PE support.

        Args:
            x: [B, C, H, W] input images
            theta: [B, 2, 3] affine transformation matrix (optional)
                  If provided from dataset, intensity will be computed automatically
                  and PE will be adapted based on augmentation strength.
                  Used during training.
            quality_score: [B] or scalar, face quality/alignment score (optional)
                  If provided, will be used to adapt PE during inference.
                  1.0 = perfect alignment → full PE
                  0.0 = poor alignment → reduced PE
                  Common sources: faceness score, alignment confidence, face quality score

        Returns:
            output: [B, num_classes] classification output

        Usage Examples:
            # Training with augmentation (theta from dataset)
            >>> output = model(images, theta=batch_theta)

            # Inference on perfect data
            >>> output = model(images)  # Uses full PE

            # Inference with quality scores
            >>> output = model(images, quality_score=face_quality_scores)

            # Example with faceness scores [0.9, 0.3, 0.7, 0.95]
            # High score (0.9, 0.95) → low intensity → high PE weight
            # Low score (0.3) → high intensity → low PE weight
        """
        x = self.forward_features(x, theta=theta, quality_score=quality_score)
        x = self.feature(x)
        return x
