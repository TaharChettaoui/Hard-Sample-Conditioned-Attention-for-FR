from ..base import BaseModel
from .vit_patchnorm import VisionTransformerPaNo
from torchvision import transforms


class ViTModelPaNo(BaseModel):

    """
    A Vision Transformer (ViT) model with Patch Norm weighted positional encoding.

    This variant weighs the positional embeddings based on the L2 norm of patch embeddings,
    allowing stronger patch features to receive more positional information. This creates
    an adaptive positional encoding mechanism where the contribution of position information
    is modulated by the content strength of each patch.

    Key modification:
    - Computes L2 norm of patch embeddings
    - Normalizes the norms to create weights
    - Applies weighted positional embeddings: pos_embed * patch_norm_weight

    Base architecture from:
    ```
    @article{dosovitskiy2020image,
      title={An image is worth 16x16 words: Transformers for image recognition at scale},
      author={Dosovitskiy, Alexey and Beyer, Lucas and Kolesnikov, Alexander and Weissenborn, Dirk and Zhai, Xiaohua and Unterthiner, Thomas and Dehghani, Mostafa and Minderer, Matthias and Heigold, Georg and Gelly, Sylvain and others},
      journal={arXiv preprint arXiv:2010.11929},
      year={2020}
    }
    ```
    """

    def __init__(self, net, config):
        super(ViTModelPaNo, self).__init__(config)
        self.net = net


    @classmethod
    def from_config(cls, config):

        if config.name == 'small':
            net = VisionTransformerPaNo(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=12,
                                    mlp_ratio=5, num_heads=8, drop_path_rate=0.1, norm_layer="ln",
                                    mask_ratio=config.mask_ratio)
        elif config.name == 'base':
            net = VisionTransformerPaNo(img_size=112, patch_size=8, num_classes=config.output_dim, embed_dim=512, depth=24,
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
    model = ViTModelPaNo.from_config(model_config)
    return model
