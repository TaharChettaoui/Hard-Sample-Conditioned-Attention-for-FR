from ..base import BaseModel
from .vit_wepe import VisionTransformerWePE
from torchvision import transforms


class ViTWePEModel(BaseModel):

    """
    A class representing a Vision Transformer with Weighted Positional Encoding (WePE) model
    that inherits from the BaseModel class.

    This model extends the Vision Transformer architecture by weighting positional encodings
    with the magnitude (L2 norm) of their associated patches. The intuition is that patches
    with higher magnitude correspond to higher quality regions (particularly relevant for
    AdaFace loss), and should receive stronger positional encoding signals.

    The weighted positional encoding is computed as:
        weighted_pos_embed = pos_embed * normalize(||patch||_2)

    This provides a dynamic, input-dependent positional encoding while maintaining the
    learnable parameters of standard positional encoding.
    """

    def __init__(self, net, config):
        super(ViTWePEModel, self).__init__(config)
        self.net = net


    @classmethod
    def from_config(cls, config):

        if config.name == 'small':
            net = VisionTransformerWePE(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=12,
                                    mlp_ratio=5, num_heads=8, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio)
        elif config.name == 'base':
            net = VisionTransformerWePE(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=24,
                                    mlp_ratio=3, num_heads=16, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio)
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
    model = ViTWePEModel.from_config(model_config)
    return model
