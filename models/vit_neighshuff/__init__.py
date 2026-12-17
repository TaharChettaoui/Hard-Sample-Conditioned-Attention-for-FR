from ..base import BaseModel
from .vit_neighshuff import VisionTransformer
from torchvision import transforms


class ViTNeighShuffModel(BaseModel):

    """
    A class representing a Vision Transformer (ViT) model with Neighbor Shuffle augmentation.

    This model extends the standard ViT by applying a neighbor shuffle operation to patches during training,
    which randomly swaps neighboring patches to improve robustness and generalization.
    """

    def __init__(self, net, config):
        super(ViTNeighShuffModel, self).__init__(config)
        self.net = net


    @classmethod
    def from_config(cls, config):

        neighbor_shuffle_prob = getattr(config, 'neighbor_shuffle_prob', 0.5)
        use_pos_embed = getattr(config, 'use_pos_embed', True)

        if config.name == 'small':
            net = VisionTransformer(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=12,
                                    mlp_ratio=5, num_heads=8, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio, neighbor_shuffle_prob=neighbor_shuffle_prob,
                                    use_pos_embed=use_pos_embed)
        elif config.name == 'base':
            net = VisionTransformer(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=24,
                                    mlp_ratio=3, num_heads=16, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio, neighbor_shuffle_prob=neighbor_shuffle_prob,
                                    use_pos_embed=use_pos_embed)
        else:
            raise NotImplementedError

        model = cls(net, config)
        model.eval()
        return model

    def forward(self, x):
        if self.input_color_flip:
            x = x.flip(1)
        return self.net(x)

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
    model = ViTNeighShuffModel.from_config(model_config)
    return model
