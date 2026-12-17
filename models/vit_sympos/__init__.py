from ..base import BaseModel
from .vit_sympos import VisionTransformerSymPos
from torchvision import transforms

class ViTSymPosModel(BaseModel):

    """
    A class representing a Vision Transformer with Symmetric Positional Encoding model
    that inherits from the BaseModel class.

    This model extends the Vision Transformer architecture with symmetric positional encodings
    specifically designed for face recognition. It leverages the biological symmetry of human faces
    by learning positional embeddings only for the left half of the face and mirroring them to the
    right half, resulting in perfect horizontal symmetry and ~43% parameter reduction in positional
    encodings.

    The symmetry constraint enforces that pos_embed[row, col] = pos_embed[row, W-1-col] through
    parameter sharing, not regularization.
    """

    def __init__(self, net, config):
        super(ViTSymPosModel, self).__init__(config)
        self.net = net


    @classmethod
    def from_config(cls, config):

        if config.name == 'small_sympos':
            net = VisionTransformerSymPos(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=12,
                                    mlp_ratio=5, num_heads=8, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio)
        elif config.name == 'base_sympos':
            net = VisionTransformerSymPos(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=24,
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
    model = ViTSymPosModel.from_config(model_config)
    return model
