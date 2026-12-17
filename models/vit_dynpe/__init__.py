from ..base import BaseModel
from .vit_dynpe import VisionTransformerDynPE
from torchvision import transforms


class ViTDynPEModel(BaseModel):
    """
    Vision Transformer with Dynamic Positional Encoding (DynPE).

    This model automatically adapts the positional encoding based on the geometric
    augmentation intensity computed from the theta transformation matrix.

    The key innovation: When data is heavily augmented, positional encoding becomes
    less meaningful (since patch positions are disrupted). DynPE reduces PE contribution
    inversely proportional to augmentation intensity.

    Usage:
        - Works as drop-in replacement for standard ViT
        - Accepts theta from dataset (already in pipeline!)
        - No changes needed to dataset/pipeline
        - Falls back to standard PE when theta is None

    Configuration:
        use_adaptive_pe: Enable/disable adaptive PE (default: True)
        pe_lambda: Sensitivity parameter (default: 1.0)
        pe_weight_min: Minimum PE weight (default: 0.1)
        pe_weight_function: 'linear', 'inverse', or 'exp' (default: 'linear')
        intensity_normalize_factor: Normalization factor (default: 2.0)
    """

    def __init__(self, net, config):
        super(ViTDynPEModel, self).__init__(config)
        self.net = net

    @classmethod
    def from_config(cls, config):
        # Get DynPE-specific parameters with defaults
        use_adaptive_pe = getattr(config, 'use_adaptive_pe', True)
        pe_lambda = getattr(config, 'pe_lambda', 1.0)
        pe_weight_min = getattr(config, 'pe_weight_min', 0.1)
        pe_weight_function = getattr(config, 'pe_weight_function', 'linear')
        intensity_normalize_factor = getattr(config, 'intensity_normalize_factor', 2.0)
        mask_ratio = getattr(config, 'mask_ratio', 0.0)

        if config.name == 'small_dynpe':
            net = VisionTransformerDynPE(
                img_size=112, patch_size=8, num_classes=config.output_dim,
                embed_dim=512, depth=12, mlp_ratio=5, num_heads=8,
                drop_path_rate=0.1, norm_layer="ln",
                mask_ratio=mask_ratio,
                use_adaptive_pe=use_adaptive_pe,
                pe_lambda=pe_lambda,
                pe_weight_min=pe_weight_min,
                pe_weight_function=pe_weight_function,
                intensity_normalize_factor=intensity_normalize_factor,
            )
        elif config.name == 'base_dynpe':
            net = VisionTransformerDynPE(
                img_size=112, patch_size=8, num_classes=config.output_dim,
                embed_dim=512, depth=24, mlp_ratio=3, num_heads=16,
                drop_path_rate=0.1, norm_layer="ln",
                mask_ratio=mask_ratio,
                use_adaptive_pe=use_adaptive_pe,
                pe_lambda=pe_lambda,
                pe_weight_min=pe_weight_min,
                pe_weight_function=pe_weight_function,
                intensity_normalize_factor=intensity_normalize_factor,
            )
        else:
            raise NotImplementedError(f"Config name '{config.name}' not supported for DynPE")

        model = cls(net, config)
        model.eval()
        return model

    def forward(self, x, theta=None, quality_score=None):
        """
        Forward pass with optional theta or quality_score parameter.

        Args:
            x: [B, C, H, W] input images
            theta: [B, 2, 3] affine transformation matrix (optional)
                  Passed automatically from dataset if using GridSampleAugmenterV2
                  Used during training with augmentation
            quality_score: [B] or scalar, face quality/alignment score (optional)
                  Used during inference on imperfect data
                  1.0 = perfect quality → full PE
                  0.0 = poor quality → reduced PE
                  Examples: faceness score, alignment confidence, etc.

        Returns:
            output: [B, num_classes] classification output
        """
        if self.input_color_flip:
            x = x.flip(1)
        return self.net(x, theta=theta, quality_score=quality_score)

    def make_train_transform(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        return transform

    def make_test_transform(self):
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        return transform


def load_model(model_config):
    """Load ViT-DynPE model from configuration."""
    model = ViTDynPEModel.from_config(model_config)
    return model
